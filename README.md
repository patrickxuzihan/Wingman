# wingman

I'm building a tiny onboard vision model that watches the airspace around a delivery drone like a wingman. When another company's flight plan is missing or untrusted, can the drone see the other aircraft early enough to avoid a collision?

> **Status:** Preparation is done: the evaluation protocol is frozen (v2) and the datasets are checked. I haven't trained any model yet, so every number below is TODO.

## Motivation

Delivery drones from several companies share the same urban skyway network without sharing their flight plans. Monitoring based on plans assumes that every plan is known and followed. When a company does not report its plans, or a drone drifts off its plan, what each drone can see is the only information left. I want to measure how many near misses and collisions onboard vision can catch, and how many seconds of warning it gives.

This project is about collision risk. Aerodynamic interference between nearby drones is out of scope for now.

## Research questions

| | Question | Data |
|---|---|---|
| Q1 (supporting) | Near-range relative localization with an int8-quantizable model: accuracy vs. parameters and latency | IMRCLab dataset-cv-rel-pos |
| Q2 (main) | Long-range detection and ranging: how detection rate and range error change with target size and distance | AOT subset, NPS-Drones |
| Q3 | System value in a simulated skyway network: near misses and collisions missed by plan-only monitoring, how many onboard perception recovers and how early, and the effect of camera orientation | City of Melbourne building data, synthetic orders |

My full plan, evaluation protocol and phases are in [`GUIDE.md`](GUIDE.md) (in Chinese).

## Results

| Question | Metric | Value | Source |
|---|---|---|---|
| Q1 | 3D position error (median, m), int8 | TODO | TODO |
| Q1 | Configuration accuracy, int8 | TODO | TODO |
| Q1 | Single-thread CPU latency, int8, batch 1 (ms) | TODO | TODO |
| Q1 | Parameters | TODO | TODO |
| Q2 | Detection rate by target size and distance (AOT subset) | TODO | TODO |
| Q2 | Range error by distance (AOT subset) | TODO | TODO |
| Q3 | Event recall, plan-only vs. plan + perception | TODO | TODO |
| Q3 | Warning time before a near miss (s) | TODO | TODO |
| Q3 | Event coverage, forward vs. upward camera | TODO | TODO |

I will generate every value from a file under `results/`.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0a | Evaluation protocol code, synthetic test data, run records | Done |
| 0b | Dataset access and licence checks, protocol freeze | Done |
| 1 | Q1: near-range relative localization | TODO |
| 2 | Q2: long-range detection and ranging | TODO |
| 3 | Q3: skyway simulation and camera orientation | TODO |
| 4 | Write-up and demo | TODO |

## Datasets and licences

I never store datasets in this repository. I record each dataset's terms in [`notes/`](notes/).

- IMRCLab dataset-cv-rel-pos (TU Berlin; arXiv 2303.03898)
- Airborne Object Tracking (AOT), Amazon Prime Air, AWS Open Data
- NPS-Drones (Li et al., IROS 2016; annotations also from mwaseema/Drone-Detection)
- City of Melbourne 2023 Building Footprints and Development Activity Model Footprints

## Repository layout

```
configs/        evaluation protocol, data splits, experiment configs
src/wingman/    library code (core modules do not depend on PyTorch)
scripts/        command-line entry points used by the notebooks
notebooks/      thin Google Colab launchers
tests/          CPU-only tests on synthetic data
results/        one folder per run: config, metadata, metrics
figures/        figures generated from results/
notes/          dataset terms and working notes (in Chinese)
```

## Running

I run the development checks on any machine with Python 3.10–3.13 and no GPU:

```bash
pip install -r requirements-dev.txt
ruff check .
ruff format --check .
pytest
```

I run data downloads, training and evaluation on Google Colab through the notebooks in `notebooks/`. See section 8 of [`GUIDE.md`](GUIDE.md).

## Related work

- Rizvi et al., "Monitoring Inter-Drone Service Interference for Resilient Operations", *IEEE Transactions on Services Computing* 18(3), 2025.
- Weinert et al., "A Quantitatively Derived NMAC Analog for Smaller Unmanned Aircraft Systems Based on Unmitigated Collision Risk", preprint, 2020.
- Srithar et al., "Impact of Spatial Proximity on Drone Services", *UbiComp Companion* 2024.
- Lin et al., "Dynamic and Immersive Framework for Drone Delivery Services in Skyway Networks", *ACM Transactions on Internet Technology* 25(1), 2025.

## License

TODO
