# IMRCLab/dataset-cv-rel-pos：条款与访问记录

状态：部分核实。官方页面和作者代码我已经读过（2026-12-09），第一轮探查也跑过（`results/20261209_imrc_probe`）。坐标约定的正式核对和完整的分布统计在第二轮（`imrc_labels`）。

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

- 标注文件：真实飞行每次一个 `<实验组>/<编号>/Synchronized-Dataset/dataset_all.yaml`（README 里写成 `dataset.ymal`，以代码为准）；实验组有 `downwash`、`teleop`、`random_flight`、`random_flight_ng` 等，每组还有合并后的 yaml（如 `downwash_all.yaml`），内容和逐次的重复。合成数据是 `blender_*/dataset.yaml`。
- 图像：320×320 的 JPEG，存成 RGB 三通道（README 说是灰度）。第二轮检查三个通道是否相同。
- 第一轮读到的标注文件里没有特殊的 YAML 标签，数值都是普通浮点数。
- 顶层两个键：`calibration`（每台机器的相机内参、畸变系数和外参 `rvec`/`tvec`）和 `images`。
- `images` 的键是"可见邻机数/图片名"，图片也按可见邻机数放在 `0/`、`1/`、`2/` 等子文件夹里。每张图的字段：
  - `calibration`：机器名；
  - `pose`：观察者在世界系下的位置加四元数，共 7 个数，四元数分量顺序没写；
  - `t`：时间戳；
  - `neighbors`：所有其他机器的世界系位置；
  - `visible_neighbors`：每个可见邻机的 `pix`（投影中心，裁剪到 0–320）、`corners`、`pos`、`pos_world`、`bb`（[xmin, ymin, xmax, ymax]，裁剪到 0–320）。
- 相对位置的坐标系：`pos` 是邻机在 OpenCV 相机坐标系下的位置，单位米。依据：用标定的内参和五参数畸变把 `pos` 投影回像素，和标注的 `pix` 相比，第一轮检查的 4 次飞行里残差最大 0.632 px（`results/20261209_imrc_probe`）。
- 换到观察者水平系 O：真值直接用世界坐标和观察者的偏航角计算，不依赖外参。外参 `rvec` 看起来是弧度制的 Rodrigues 向量（代码注释说是度，和数据不符），四元数看起来是 (w, x, y, z) 顺序；第二轮正式核对，详见 `notes/protocol.md`。
- 划分：README 提到训练和测试用的 yaml 文件，但没有定义划分规则。

## 结论

TODO（Colab 探查后填写）
