# NPS-Drones / FL-Drones：条款与访问记录

状态：NPS-Drones 的视频来源和许可已核实（`results/20261209_nps_videos`）；FL-Drones 的视频没有公开下载渠道。

## 基本信息

- 用途：Q2c，和 Dogfight、TransVisDrone 对比。
- 标注：https://github.com/mwaseema/Drone-Detection 。这是 Dogfight 论文的仓库（"Dogfight: Detecting Drones From Drones Videos"，CVPR 2021，arXiv 2103.17242）。
- 仓库里只有标注，没有视频。

## 许可与条款

- 标注仓库许可：MIT，"Copyright (c) 2020 M. Waseem Ashraf"。条文只说"the Software"，没有提到标注、数据集或视频。
- 视频许可：
  - NPS-Drones：原始发布页把一个 "BSD 3-Clause License" 链接标为"数据的分发许可"。条文是标准的 BSD 3-Clause，"Copyright (c) 2022, Charles A. Bouman"，允许再分发，条件是保留版权声明和免责声明。条文写的是"源代码和二进制形式"，用在数据上的意思需要按发布页的说明理解。
  - FL-Drones：没找到。
- 能否再分发、能否在图里展示原始帧：不确定，默认不展示。
- 核实日期和方式：2026-12-09，读了 GitHub README、LICENSE，以及 annotations 目录和一个标注文件。

## 访问

- 标注：探查脚本在 Colab 里浅克隆这个仓库，统计标注。
- NPS-Drones 视频：原始发布页是 https://charlesbouman.org/UAV_Dataset/ （旧地址 engineering.purdue.edu/~bouman/UAV_Dataset/ 会跳转过来）。对应论文是 Li et al., "Multi-target detection and tracking from a single camera in Unmanned Aerial Vehicles (UAVs)", IROS 2016。
  - 页面说明：50 段视频，共 70,250 帧，30 fps，GoPro 3 拍摄，装在定制的三角翼飞机上，每段最多 8 架目标飞机。
  - 下载：所有视频在一个 `Videos.zip` 里（https://www.datadepot.rcac.purdue.edu/bouman/data/uav/Videos.zip ）；另有原始标注 `Video_Annotation-v1.zip` 和更准确的更新版 `Video_Annotation-v2.zip`（用 VATIC 工具标注）。
  - 第二轮探查只用 Range 请求读了压缩包的文件清单：`Videos.zip` 共 2,035,637,654 字节，服务器支持 Range；里面是 `Videos/Clip_1.mov` 到 `Clip_50.mov`，外加几个 macOS 打包时留下的 `__MACOSX` 隐藏文件。
  - 原始标注 v1 每帧一行，格式是 `time_layer: <帧> detections: (x1, y1, x2, y2), ...`；更新版 v2 在 `refined_gt/Clip_<n>_refined.txt` 里，格式是 `帧, 编号, x, y, 宽, 高, 置信度, -1, -1, -1`。
  - Dogfight 仓库的标注是另一种格式（见下），第 2 阶段对比时用 Dogfight 的版本，以便和它的数字可比。
- FL-Drones 视频：原论文是 Rozantsev, Lepetit, Fua, "Flying Objects Detection from a Single Moving Camera", CVPR 2015。EPFL CVLab 的项目页（https://www.epfl.ch/labs/cvlab/research/uav/research-unmanned-detection ）只说收集了数据集，没有下载链接，只留了作者联系方式。我暂时不去联系作者，Q2c 只做 NPS-Drones 部分。
- Dogfight 论文（arXiv 2103.17242）里对 FL-Drones 的描述：14 段视频，共 38,948 帧，分辨率 640×480 和 752×480。

## 格式

- 每个视频一个 txt 标注文件：NPS 是 `Clip_001.txt` 起，FL 是 `Video_001.txt` 等 14 个文件。
- 每行格式：`帧号, 框数, x1, y1, x2, y2[, x1, y1, x2, y2 ...]`，帧号从 0 开始。
- 坐标可以是负数（框超出画面边缘）。
- 从样本看，没有目标的帧可能不出现在文件里，但 README 没有明说。
- 视频数量、分辨率、帧率：Dogfight 仓库的 README 没写；NPS 的见上面发布页的说明。
- 标注统计（第一轮探查，`results/20261209_npsfl_probe`，标注仓库 commit 14cf376）：
  - NPS：50 个文件，45,097 帧有标注，共 59,201 个框；每帧 1–5 个框；框的大小（面积开方）在 9.5–41.5 px 之间，中位数 13.0 px。
  - FL：14 个文件，20,017 帧有标注，共 20,893 个框；框的大小在 9.0–232.1 px 之间，中位数 16.6 px。
- Dogfight、TransVisDrone 用的划分和评估协议：TODO（第 2 阶段读论文）

## 结论

- NPS-Drones：能用，Q2c 只做这一个数据集。
- FL-Drones：拿不到，跳过。
