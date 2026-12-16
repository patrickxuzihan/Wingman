# IMRCLab/dataset-cv-rel-pos：条款与访问记录

状态：格式和坐标约定已核实（`results/20261209_imrc_probe`、`results/20261209_imrc_labels`）；数据许可仍未明确。

## 基本信息

- 用途：Q1 近距离相对定位的主数据。
- 来源：IMRCLab（TU Berlin），GitHub 仓库 IMRCLab/dataset-cv-rel-pos。
- 论文：arXiv 2303.03898。README 写的题目是 "A Dataset and Comparative Study for Vision-Based Relative Position Estimation of Multiple UAVs Flying in Close Proximity"，arXiv 页面现在的题目是 "Virtual Omnidirectional Perception for Downwash Prediction within a Team of Nano Multirotors Flying in Close Proximity"，是同一篇。
- 论文对比的两种方法（2026-12-16 对照论文确认）：tiny-YOLO 和 LocaNet。
- 内容（README）：Crazyflie AI-deck 拍的 320×320 灰度图，有真实飞行和 Blender 合成两部分。合成图由 IMRCLab/crazyswarm2 的 `blender_viz` 分支生成。

## 许可与条款

- 代码许可：MIT，"Copyright (c) 2023 Intelligent Multi-Robot Coordination Lab @ TU Berlin, Germany"。条文只说"this software"。
- 数据许可：README 和数据共享页都没有单独写数据的许可或使用条款。在作者明确说明之前，我按"只能自己研究使用"处理。
- 能否再分发：不确定。在弄清之前我不再分发任何数据。
- 能否在图里展示原始帧：不确定。在弄清之前，我的图一律用合成帧。
- 画面里会不会出现人：机载相机的帧是室内飞行场地里拍的，探查只看了尺寸和通道，没有看内容。另外每次飞行有一张 `robot_number.jpg`（640×480 彩色照片，不是机载相机拍的），可能拍到人，我不使用、也不展示它。
- 核实日期和方式：2026-12-09，读了 GitHub README、LICENSE，以及作者的 `postprocess.py` 和 `raw2sync_dataset.py`。

## 访问

- 下载方式：README 只给了一个数据链接 https://tubcloud.tu-berlin.de/s/Sa5rN5JK7poGawr ，合成数据和真实数据都在里面。网页版共享页看不到文件清单（页面靠脚本渲染），文件名、是不是压缩包、各有多大都要靠探查。
- 共享里只有 4 个 zip（第一轮探查通过 WebDAV 列出），合计约 3.2 GB：

| 文件 | 大小 | 内容 |
|---|---|---|
| `physical_all.zip` | 1,600,339,523 字节 | 真实飞行：47,909 张 jpg、249 个 yaml、351 个 csv、256 个无扩展名的日志 |
| `blender_train50k.zip` | 1,170,364,478 字节 | 合成训练集：50,000 张 jpg 和一个 `dataset.yaml` |
| `blender_test500.zip` | 34,281,179 字节 | 合成测试集：1,500 张 jpg 和一个 `dataset.yaml` |
| `models.zip` | 426,550,985 字节 | 作者训练好的模型：YOLO（`.pt`）和 LocaNet（`.h5` 和 TensorFlow checkpoint），以及训练日志和图 |

- Colab 能否直接下载：能。WebDAV 接口支持 HTTP Range，可以只读 zip 里需要的文件，不用整包下载。
- 我打算把四个 zip 存到 Drive 上，第 1 阶段在 Colab 本地盘解压使用。

## 格式（作者代码 + 第一轮探查核对）

- 标注文件：真实飞行每次一个 `<实验组>/<编号>/Synchronized-Dataset/dataset_all.yaml`（README 里写成 `dataset.ymal`，以代码为准）；实验组有 `downwash`、`teleop`、`random_flight`、`random_flight_ng` 等，每组还有合并后的 yaml（如 `downwash_all.yaml`），内容和逐次的重复。例外：`downwash/12`–`23` 的标注文件叫 `downwash<编号>.yaml`。合成数据是 `blender_*/dataset.yaml`。
- 图像：320×320 的 JPEG。同步后的帧存成三通道，但三个通道完全相同；原始帧（`Raw-Dataset`）是单通道。所以实际都是灰度图，读入时转成单通道即可（`results/20261209_imrc_labels` 的 channels）。
- 第一轮读到的标注文件里没有特殊的 YAML 标签，数值都是普通浮点数。
- "可见"的定义（作者的 `raw2sync_dataset.py`）：中心投影在图像内、离边缘至少 5 px。真实数据还会排除两种情况：边框有一半以上在画面外；边框的宽或高超过图像的三分之一。所以特别近的飞机在真实数据里没有标注，模型检测到它们会被算成误检。
- `pix` 是四舍五入到整数的像素。
- 名字里带 filter 的文件有两种，意思相反（2026-12-16 读作者的 `dataset_filter.py`、`dataset_apply_filter.py` 和 README 确认）：
  - 每次飞行的 `Synchronized-Dataset/filter.yaml` 是剔除名单（`exclude` 列表），里面是标注明显错误的帧。发布的标注文件已经去掉了这些帧（`results/20261215_imrc_prepare`）。85 次飞行里 62 次有名单，`random_flight_ng` 只有 4 次有。
  - 组级的 `random_flight_filter.yaml`、`rfng_filter.yaml` 是按可见邻机数随机抽出的子集，用来平衡类别；`teleop1000.yaml` 看名字和大小也属于这一类。我不用它们。
- 顶层两个键：`calibration`（每台机器的相机内参、畸变系数和外参 `rvec`/`tvec`）和 `images`。
- `images` 的键是"可见邻机数/图片名"，图片也按可见邻机数放在 `0/`、`1/`、`2/` 等子文件夹里。每张图的字段：
  - `calibration`：机器名；
  - `pose`：观察者在世界系下的位置加四元数，共 7 个数，四元数分量顺序没写；
  - `t`：时间戳；
  - `neighbors`：所有其他机器的世界系位置；
  - `visible_neighbors`：每个可见邻机的 `pix`（投影中心，裁剪到 0–320）、`corners`、`pos`、`pos_world`、`bb`（[xmin, ymin, xmax, ymax]，裁剪到 0–320）。
- 相对位置的坐标系：`pos` 是邻机在 OpenCV 相机坐标系下的位置，单位米。依据：用标定的内参和五参数畸变把 `pos` 投影回像素，和标注的 `pix` 相比，第一轮检查的 4 次飞行里残差最大 0.632 px（`results/20261209_imrc_probe`）。
- 换到观察者水平系 O：真值直接用世界坐标和观察者的偏航角计算。第二轮核对确认：四元数是 (w, x, y, z) 顺序，`rvec` 是弧度制的 Rodrigues 向量（代码注释说是度，和数据不符），`rvec`/`tvec` 表示机体到相机的变换。详见 `notes/protocol.md`。
- 规模（`results/20261209_imrc_labels`）：真实飞行一共 85 次（下洗实验 23 次、随机飞行 28 次、新随机飞行 17 次、遥控 17 次）。第 0b 阶段只统计了其中 73 次，共 8,708 个可见邻机标注；漏掉的是标注文件名不同的 `downwash/12`–`23`，共 3,959 张图、669 个可见邻机（`results/20261215_imrc_prepare`）。合成训练集 50,000 张图、100,000 个邻机，合成测试集 1,500 张图、1,500 个邻机。
- `models.zip` 里的基线：YOLO（5 个训练配置，各有 `best.pt`；其中 `blender50k` 的文件大得多，是另一个网络，其余 4 个是 yolov3-tiny）和 LocaNet（6 个 `.h5` 权重）。第 1 阶段对比时直接用作者的权重，方法见 `notes/q1-design.md`。
- 划分：README 没有定义划分规则。论文里，真实数据的训练用 8,216 张、测试用 250 张，都来自随机飞行和遥控这两个场景，是按帧分的。我按整次飞行划分，见 `notes/q1-design.md`。

## 结论

能用，是 Q1 的主数据。格式和坐标约定都清楚，Colab 能直接下载，共约 3.2 GB。数据许可没有写明，所以我不再分发，也不展示原始帧。
