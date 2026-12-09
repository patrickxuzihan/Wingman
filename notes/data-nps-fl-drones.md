# NPS-Drones / FL-Drones：条款与访问记录

状态：标注部分已核实（2026-12-09）；视频来源还没找到。

## 基本信息

- 用途：Q2c，和 Dogfight、TransVisDrone 对比。
- 标注：https://github.com/mwaseema/Drone-Detection 。这是 Dogfight 论文的仓库（"Dogfight: Detecting Drones From Drones Videos"，CVPR 2021，arXiv 2103.17242）。
- 仓库里只有标注，没有视频。

## 许可与条款

- 标注仓库许可：MIT，"Copyright (c) 2020 M. Waseem Ashraf"。条文只说"the Software"，没有提到标注、数据集或视频。
- 视频许可：没找到。仓库既没有给视频下载地址，也没有链接到原始数据集页面。
- 能否再分发、能否在图里展示原始帧：不确定，默认不展示。
- 核实日期和方式：2026-12-09，读了 GitHub README、LICENSE，以及 annotations 目录和一个标注文件。

## 访问

- 标注：探查脚本在 Colab 里浅克隆这个仓库，统计标注。
- 视频：TODO。仓库里找不到下载地址。我会再找 NPS 和 FL 两个数据集各自的原始发布页；找不到就跳过 Q2c，并在这里写明找过哪些地方。

## 格式

- 每个视频一个 txt 标注文件：NPS 是 `Clip_001.txt` 起，FL 是 `Video_001.txt` 等 14 个文件。
- 每行格式：`帧号, 框数, x1, y1, x2, y2[, x1, y1, x2, y2 ...]`，帧号从 0 开始。
- 坐标可以是负数（框超出画面边缘）。
- 从样本看，没有目标的帧可能不出现在文件里，但 README 没有明说。
- 视频数量、分辨率、帧率：README 没写。
- Dogfight、TransVisDrone 用的划分和评估协议：TODO（第 2 阶段读论文）

## 结论

TODO
