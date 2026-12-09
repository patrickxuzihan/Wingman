# IMRCLab/dataset-cv-rel-pos：条款与访问记录

状态：部分核实。官方页面和作者代码我已经读过（2026-12-09）；数据本身等第 0b 阶段在 Colab 里探查。

## 基本信息

- 用途：Q1 近距离相对定位的主数据。
- 来源：IMRCLab（TU Berlin），GitHub 仓库 IMRCLab/dataset-cv-rel-pos。
- 论文："A Dataset and Comparative Study for Vision-Based Relative Position Estimation of Multiple UAVs Flying in Close Proximity"，arXiv 2303.03898。
- 论文对比的两种方法：README 没写名字，但训练和推理命令的示例参数是 `-b yolo locanet`，代码注释也提到 YOLOv3 和 LocaNet。第 1 阶段开头我再对照论文确认。
- 内容（README）：Crazyflie AI-deck 拍的 320×320 灰度图，有真实飞行和 Blender 合成两部分。合成图由 IMRCLab/crazyswarm2 的 `blender_viz` 分支生成。

## 许可与条款

- 代码许可：MIT，"Copyright (c) 2023 Intelligent Multi-Robot Coordination Lab @ TU Berlin, Germany"。条文只说"this software"。
- 数据许可：README 和数据共享页都没有单独写数据的许可或使用条款。TODO：必要时我去问数据作者。
- 能否再分发：不确定。在弄清之前我不再分发任何数据。
- 能否在图里展示原始帧：不确定。在弄清之前，我的图一律用合成帧。
- 画面里会不会出现人：TODO（第 0b 阶段看样本）
- 核实日期和方式：2026-12-09，读了 GitHub README、LICENSE，以及作者的 `postprocess.py` 和 `raw2sync_dataset.py`。

## 访问

- 下载方式：README 只给了一个数据链接 https://tubcloud.tu-berlin.de/s/Sa5rN5JK7poGawr ，合成数据和真实数据都在里面。网页版共享页看不到文件清单（页面靠脚本渲染），文件名、是不是压缩包、各有多大都要靠探查。
- 全量大小：TODO（探查脚本通过 WebDAV 列出共享里的文件和大小）
- Colab 能否直接下载：TODO

## 格式（从作者代码读出，第 0b 阶段用真实文件核对）

- 标注文件：`Synchronized-Dataset/dataset_all.yaml`（README 里写成 `dataset.ymal`，以代码为准），由 `yaml.dump` 写出。
- 顶层两个键：`calibration`（每台机器的相机内参、畸变系数和外参 `rvec`/`tvec`）和 `images`。
- `images` 的键是"可见邻机数/图片名"，图片也按可见邻机数放在 `0/`、`1/`、`2/` 等子文件夹里。每张图的字段：
  - `calibration`：机器名；
  - `pose`：观察者在世界系下的位置加四元数，共 7 个数，四元数分量顺序没写；
  - `t`：时间戳；
  - `neighbors`：所有其他机器的世界系位置；
  - `visible_neighbors`：每个可见邻机的 `pix`（投影中心，裁剪到 0–320）、`corners`、`pos`、`pos_world`、`bb`（[xmin, ymin, xmax, ymax]，裁剪到 0–320）。
- 相对位置的坐标系：`pos` 是邻机在相机坐标系下的位置。代码只在 z > 0 时投影，说明 z 是深度方向；轴向和单位 README 没写。我的探查脚本会用内参和畸变把 `pos` 投影回像素，和 `pix` 对比，以此确认是不是 OpenCV 约定。
- 换到观察者水平系 O：需要相机外参（`rvec`/`tvec`，代码注释说 `rvec` 用度）和观察者姿态（四元数）。两者的约定都要在第 0b 阶段用真实数据确认。
- 划分：README 提到训练和测试用的 yaml 文件，但没有定义划分规则。

## 结论

TODO（Colab 探查后填写）
