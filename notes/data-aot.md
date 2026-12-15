# Airborne Object Tracking（AOT）：条款与访问记录

状态：许可已在官方页面核实（2026-12-09）；格式和分布已经探查过（`results/20261209_aot_probe`、`results/20261209_aot_ranges`）。

## 基本信息

- 用途：Q2a 远距离检测与测距。
- 来源：Amazon Prime Air，AWS Open Data。registry 页面：https://registry.opendata.aws/airborne-object-tracking/ ；文档链接指向 AIcrowd 挑战页 https://www.aicrowd.com/challenges/airborne-object-tracking-challenge 。
- 已有基线：AirTrack（arXiv 2209.12849），一篇远距离单目测距论文（arXiv 2302.08943）。

## 许可与条款

- 许可：registry 页面写的是 "Community Data License Agreement – Permissive, Version 1.0"，链接 https://cdla.dev/permissive-1-0/ 。页面上没有别的使用条款。
- 条文要点（2026-12-15 读了 https://cdla.dev/permissive-1-0/ ）：可以使用和再发布数据（2.1），条件是附上协议文本或链接、保留对数据提供方的署名、改动过的文件要注明（3.1）；对由数据得出的结果没有限制（3.4）。
- 能否在图里展示原始帧：许可允许，但要附协议链接和署名，并先确认画面里没有人。默认仍用合成帧。
- 画面里会不会出现人：没有逐张看过。要展示某一帧之前，我先单独检查那一帧。
- 核实日期和方式：2026-12-09，读了 registry 页面和 AIcrowd 挑战页。挑战页的数据说明 `DATASET.md`（在 gitlab.aicrowd.com 上）两次请求都超时，没读到。

## 访问

- S3 桶 `airborne-obj-detection-challenge-training`（ARN `arn:aws:s3:::airborne-obj-detection-challenge-training`，区域 us-east-1），可以匿名访问（`aws s3 ls --no-sign-request`）。
- 桶里只有训练集；验证集和测试集没有公开（AIcrowd 挑战页）。
- 规模（AIcrowd 挑战页的 Table 2，不是我的结果）：训练集 11.3 TB，4,154 个序列，4,975,765 张图，2,891,891 个标注；全部数据 13.4 TB。
- 所以我只用固定的序列子集，每个序列处理完就删掉原始帧。
- Colab 能否直接下载：能，匿名 HTTPS 访问就行。
- 桶里有 `part1/`、`part2/`、`part3/` 三部分。part1 有 1,311 个序列；三个 part 的 `groundtruth.csv` 都在 312–320 MB 之间，`groundtruth.json` 在 452–462 MB 之间。
- 官方子集清单 `valid_encounters_maxRange700_maxGap3_minEncLen30.csv` 的列：`encounter_id`、`flight_id`、`framemin`、`framemax`、`framecount`、`enc_len_with_gaps`、`is_above_horizon`、`min/max/median/mean_enc_range`。三个 part 分别有 879、857、466 段相遇，每段至少 30 帧、距离不超过 700 m。第 2 阶段我从这里选子集。
- 单个序列的大小和处理耗时：TODO（第 2 阶段开头先跑 1–2 个序列估算，再定子集大小）

## 格式（官方说明，第 0b 阶段用真实文件核对）

- 训练集分成几个子目录，每个子目录里有 `ImageSets/` 和 `Images/`：
  - `ImageSets/groundtruth.json`，以及表格版 `groundtruth.csv`；
  - `ImageSets/valid_encounters_maxRange700_maxGap3_minEncLen30.json`（和 `.csv`），官方说这是一组有代表性的序列，用不了全量数据时可以先用它；
  - `Images/` 下每个序列一个目录，目录名是 32 位 UUID（就是 flight_id），文件名是"19 位时间戳 + UUID + .png"。
- 图像：2448×2048，8 位灰度 PNG，10 fps；视场 67.8°×56.8°。
- 真值字段（json）：`time`、`blob.frame`、`blob.range_distance_m`（可选）、`id`（如 Airplane1）、`bb`、`labels.is_above_horizon`、`flight_id`、`img_name`。
- `groundtruth.csv` 的列（第一轮探查）：一个无名的行号列、`time`、`flight_id`、`img_name`、`frame`、`id`、`range_distance_m`、`is_above_horizon`、`size_width`、`size_height`、`gt_left`、`gt_top`、`gt_right`、`gt_bottom`。没有目标的帧也占一行，目标列为空。
- 图像核对：2448×2048，8 位灰度（PIL 模式 L）。
- 计划内目标（带 GPS，如 Helicopter1、Airplane1）才有 `range_distance_m`；非计划目标没有距离。
- 边框格式：官方说明有两处写法矛盾，但 csv 的列名直接写明了左、上、右、下，所以我只用 csv。在真实图上的对比度检查里，两个较大的目标都支持按列名读（`results/20261209_aot_probe` 的 image_check）；很小的目标对比度太弱，这个检查对它们没有判断力。
- 小目标的边框是近似框：挑战方把小目标和较小目标分别近似成半径 3 px 和 8 px 的圆，所以很多边框正好是 6×6 和 16×16。
- 距离分布（三个 part 的真值 csv 各读前 32 MB）：有测距的目标距离中位数在 995–1355 m 之间，61%–69% 超过 800 m。
- 400 m 以内的边框基本是真实大小；更远的大多是 16 px 或 6 px 的近似框。分段边界和匹配规则的决定见 `notes/protocol.md`。

## 结论

能用。许可 CDLA-Permissive 1.0，Colab 能匿名访问，格式清楚。第 2 阶段从官方子集清单里选序列，逐序列下载、推理、删帧。
