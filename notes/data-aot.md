# Airborne Object Tracking（AOT）：条款与访问记录

状态：未核实（第 0b 阶段在 Colab 里核实）

## 基本信息

- 用途：Q2a 远距离检测与测距。
- 来源：Amazon Prime Air，AWS Open Data，S3 桶 `airborne-obj-detection-challenge-training`。
- 初步了解的内容（未核实）：空对空灰度图，2448×2048；计划内的目标带 `range_distance_m`。
- 已有基线：AirTrack（arXiv 2209.12849），一篇远距离单目测距论文（arXiv 2302.08943）。

## 许可与条款

- 许可：搜索结果显示是 CDLA-Permissive 1.0。TODO：在 registry.opendata.aws 的官方页面上直接核实。
- 能否再分发：TODO
- 能否在图里展示原始帧：TODO。在官方页面核实之前，我不展示任何 AOT 帧。
- 画面里会不会出现人：TODO
- 核实日期和方式：TODO

## 访问

- 下载方式：S3 桶，只能逐个序列下载。
- 全量大小：约 13 TB（初步信息），所以我只用固定的序列子集，每个序列处理完就删掉原始帧。
- Colab 能否直接下载：TODO
- 单个序列的大小和处理耗时：TODO（我用它来决定子集大小）

## 格式（第 0b 阶段填写）

- 目录结构和标注文件格式：TODO
- 哪些目标有 `range_distance_m`：TODO
- 子集里的距离分布、目标像素大小分布：TODO（我用它来定协议里的分段边界）

## 结论

TODO
