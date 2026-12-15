"""Training loop for Q1 that survives Colab disconnects.

After every epoch the full state goes to ``<run_dir>/last.pt``. Starting again with the same
run directory continues after the last finished epoch, and gives the same result as a run
without the interruption: shuffling and augmentation depend only on the seed, the stage,
the epoch and the image, not on how the process got there.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from wingman import q1
from wingman.models.tinynet import TinyNet, q1_loss
from wingman.pack import PackedSplit
from wingman.q1_config import Augment, Q1Config, learning_rate

LAST, BEST = "last.pt", "best.pt"


def stage_weights_name(stage: str) -> str:
    return f"stage_{stage}.pt"


class PackDataset(Dataset):
    """Images and targets of one split. The pack is opened lazily in each worker."""

    def __init__(
        self,
        pack_dir: Path,
        split: str,
        augment: Augment | None = None,
        seed_key: tuple[int, ...] = (),
    ) -> None:
        self._source = (Path(pack_dir), split)
        self._length = len(PackedSplit(pack_dir, split))
        self._augment = augment
        self._seed_key = seed_key
        self._pack: PackedSplit | None = None

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self._pack is None:
            self._pack = PackedSplit(*self._source)
        image, frame = np.array(self._pack.images[i]), self._pack.frame(i).annotation
        if self._augment is not None:
            rng = np.random.default_rng([*self._seed_key, i])
            image, frame = q1.augment(image, frame, self._augment, rng)
        targets = q1.encode(frame)
        return (
            torch.from_numpy(q1.prepare_input(image[None])[0]),
            torch.from_numpy(targets.confidence),
            torch.from_numpy(targets.regression),
            torch.from_numpy(targets.mask),
        )


def save_atomic(state: Any, path: Path) -> None:
    """A disconnect while saving must not leave a broken file under the final name."""
    partial = path.with_name(path.name + ".partial")
    torch.save(state, partial)
    partial.replace(path)


def load_state(path: Path, device: str | torch.device = "cpu") -> Any:
    return torch.load(path, map_location=device, weights_only=True)


def _run_epoch(
    model: TinyNet,
    loader: DataLoader,
    config: Q1Config,
    device: torch.device,
    on_step: Callable[[], None] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    """One pass over the data; trains when an optimizer is given. Returns mean losses."""
    model.train(optimizer is not None)
    sums: dict[str, float] = {}
    n_images = 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            image, confidence, regression, mask = (t.to(device, non_blocking=True) for t in batch)
            losses = q1_loss(*model(image), confidence, regression, mask, config.loss)
            if optimizer is not None:
                if on_step is not None:
                    on_step()
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                optimizer.step()
            for name, value in losses.items():
                sums[name] = sums.get(name, 0.0) + float(value.detach()) * len(image)
            n_images += len(image)
    means = {name: value / n_images for name, value in sums.items()}
    if not np.isfinite(means["total"]):
        raise FloatingPointError("the loss is not finite, training stopped")
    return means


def train(
    config: Q1Config,
    *,
    width: int,
    seed: int,
    pack_dir: Path,
    run_dir: Path,
    device: str = "cpu",
    max_epochs_this_session: int | None = None,
) -> bool:
    """Train one width through all stages. Returns True once everything is finished.

    Writes ``last.pt`` (full state), ``stage_<name>.pt`` (weights after each stage),
    ``best.pt`` (lowest validation loss in the last stage) and ``history.json``.
    ``max_epochs_this_session`` stops early on purpose, which the resume test uses.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    target = torch.device(device)
    settings = {"config": config.to_dict(), "width": width, "seed": seed}

    torch.manual_seed(seed)
    model = TinyNet(width).to(target)
    first_stage, first_epoch, best_loss = 0, 0, float("inf")
    history: list[dict[str, Any]] = []
    optimizer_state = None
    if (run_dir / LAST).exists():
        state = load_state(run_dir / LAST, target)
        if state["settings"] != settings:
            raise ValueError(f"{run_dir} was trained with other settings; use a new folder")
        model.load_state_dict(state["model"])
        first_stage, first_epoch = state["stage"], state["epochs_done"]
        best_loss, history = state["best_loss"], state["history"]
        optimizer_state = state["optimizer"]
        print(f"resuming at stage {first_stage + 1}, after epoch {first_epoch}", flush=True)

    def loader(dataset: PackDataset, order: list[int], drop_last: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=order,
            num_workers=config.num_workers,
            drop_last=drop_last,
            pin_memory=target.type == "cuda",
        )

    epochs_run = 0
    for stage_index in range(first_stage, len(config.stages)):
        stage = config.stages[stage_index]
        is_last_stage = stage_index == len(config.stages) - 1
        start = first_epoch if stage_index == first_stage else 0
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=stage.lr, weight_decay=config.weight_decay
        )
        if optimizer_state is not None:
            if start > 0:
                optimizer.load_state_dict(optimizer_state)
            optimizer_state = None
        for epoch in range(start, stage.epochs):
            if max_epochs_this_session is not None and epochs_run >= max_epochs_this_session:
                return False
            key = (seed, stage_index, epoch)
            data = PackDataset(pack_dir, stage.split, config.augment, key)
            order = np.random.default_rng(key).permutation(len(data)).tolist()
            batches = loader(data, order, drop_last=len(data) > config.batch_size)
            total_steps = len(batches) * stage.epochs
            step = len(batches) * epoch

            def set_learning_rate(
                optimizer=optimizer, stage=stage, total_steps=total_steps
            ) -> None:
                nonlocal step
                rate = learning_rate(step, total_steps, stage.lr, config.warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = rate
                step += 1

            train_loss = _run_epoch(model, batches, config, target, set_learning_rate, optimizer)
            val = PackDataset(pack_dir, "val")
            val_batches = loader(val, list(range(len(val))), drop_last=False)
            val_loss = _run_epoch(model, val_batches, config, target)
            history.append(
                {"stage": stage.name, "epoch": epoch + 1, "train": train_loss, "val": val_loss}
            )
            print(
                f"w{width} {stage.name} {epoch + 1}/{stage.epochs} "
                f"train {train_loss['total']:.4f} val {val_loss['total']:.4f}",
                flush=True,
            )
            if is_last_stage and val_loss["total"] < best_loss:
                best_loss = val_loss["total"]
                save_atomic(model.state_dict(), run_dir / BEST)
            if epoch + 1 == stage.epochs:
                save_atomic(model.state_dict(), run_dir / stage_weights_name(stage.name))
            save_atomic(
                {
                    "settings": settings,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "stage": stage_index,
                    "epochs_done": epoch + 1,
                    "best_loss": best_loss,
                    "history": history,
                },
                run_dir / LAST,
            )
            (run_dir / "history.json").write_text(
                json.dumps(history, indent=1) + "\n", encoding="utf-8", newline="\n"
            )
            epochs_run += 1
    return True
