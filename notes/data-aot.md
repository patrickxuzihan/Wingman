# Airborne Object Tracking（AOT）：条款与访问记录

状态：许可已在官方页面核实（2026-12-09）；数据格式等第 0b 阶段在 Colab 里探查。

## 基本信息

- 用途：Q2a 远距离检测与测距。
- 来源：Amazon Prime Air，AWS Open Data。registry 页面：https://registry.opendata.aws/airborne-object-tracking/ ；文档链接指向 AIcrowd 挑战页 https://www.aicrowd.com/challenges/airborne-object-tracking-challenge 。
- 已有基线：AirTrack（arXiv 2209.12849），一篇远距离单目测距论文（arXiv 2302.08943）。

## 许可与条款

- 许可：registry 页面写的是 "Community Data License Agreement – Permissive, Version 1.0"，链接 https://cdla.dev/permissive-1-0/ 。页面上没有别的使用条款。
- 能否再分发、能否在图里展示原始帧：TODO：读完 CDLA-Permissive 1.0 条文后填写。在那之前我不展示任何 AOT 帧。
- 画面里会不会出现人：TODO
- 核实日期和方式：2026-12-09，读了 registry 页面和 AIcrowd 挑战页。挑战页的数据说明 `DATASET.md`（在 gitlab.aicrowd.com 上）两次请求都超时，没读到。

## 访问

- S3 桶 `airborne-obj-detection-challenge-training`（ARN `arn:aws:s3:::airborne-obj-detection-challenge-training`，区域 us-east-1），可以匿名访问（`aws s3 ls --no-sign-request`）。
- 桶里只有训练集；验证集和测试集没有公开（AIcrowd 挑战页）。
- 规模（AIcrowd 挑战页的 Table 2，不是我的结果）：训练集 11.3 TB，4,154 个序列，4,975,765 张图，2,891,891 个标注；全部数据 13.4 TB。
- 所以我只用固定的序列子集，每个序列处理完就删掉原始帧。
- 单个序列的大小和处理耗时：TODO（我用它来决定子集大小）

## 格式（官方说明，第 0b 阶段用真实文件核对）

- 训练集分成几个子目录，每个子目录里有 `ImageSets/` 和 `Images/`：
  - `ImageSets/groundtruth.json`，以及表格版 `groundtruth.csv`；
  - `ImageSets/valid_encounters_maxRange700_maxGap3_minEncLen30.json`（和 `.csv`），官方说这是一组有代表性的序列，用不了全量数据时可以先用它；
  - `Images/` 下每个序列一个目录，目录名是 32 位 UUID（就是 flight_id），文件名是"19 位时间戳 + UUID + .png"。
- 图像：2448×2048，8 位灰度 PNG，10 fps；视场 67.8°×56.8°。
- 真值字段：`time`、`blob.frame`、`blob.range_distance_m`（可选）、`id`（如 Airplane1）、`bb`、`labels.is_above_horizon`、`flight_id`、`img_name`。
- 计划内目标（带 GPS，如 Helicopter1、Airplane1）才有 `range_distance_m`；非计划目标没有距离。
- 边框格式：官方说明有两处写法矛盾。一处写 "[top, left, width, height]"，另一处说 x, y 是左上角。探查脚本会在真实图上把两种读法都试一遍，看哪种框里确实有目标。
- 子集里的距离分布、目标像素大小分布：TODO（我用它来定协议里的分段边界）

## 结论

TODO（Colab 探查后填写）
