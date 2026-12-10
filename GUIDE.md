# wingman：研究计划与评估协议

这是我做 wingman 的计划：想回答什么问题，用什么数据，怎么评估，分几步做，每一步做到什么程度算完成。

- 这里出现的数字只有两类：我定的协议参数（设计选择，标"初始值"的在第 0 阶段冻结），和引自文献的数字（注明出处）。实验结果只来自 `results/`，这里一个都不写。
- 我一次只做一个阶段。计划有改动时，在对应的 PR 里写明改了什么、为什么改。

---

## 1. 目标

多家配送公司的无人机共用城市上空的航线（skyway network），彼此不共享飞行计划。wingman 是一个能放上无人机的小视觉模型：像僚机一样盯着附近的无人机，估计它的相对位置和相对构型（上下叠飞、并排、前后、斜对角、上下错开），在飞行计划缺失或不可信时，补上接近干扰和碰撞的检测。

我分三条线来做：

1. **近距离相对定位（主线）**：几个旋翼直径以内，估计邻机的 3D 相对位置和构型。模型要小到能量化成 int8。
2. **远距离检测与测距（第二条线）**：几十到几百米外的小目标，看检出率和测距误差随目标大小、距离、视角怎么变。
3. **系统价值**：在仿真的航段网络里，量化"只靠飞行计划"会漏掉多少接近和碰撞事件，加上机载感知后能补回多少，以及相机朝向的影响。

这一版里，我用三个量衡量"能放上无人机"：参数量、int8 模型大小、ONNX Runtime 在 CPU 上单线程 batch 1 的延迟。真机部署不在这一版范围内。

**我不做**：雷达；SDaaSim 的代码；下面几篇论文里没有公开授权的数据；任何来自实习单位的代码、数据或参数。

---

## 2. 相关工作

我只把这几篇当作相关工作引用。

- **Rizvi et al., "Monitoring Inter-Drone Service Interference for Resilient Operations", *IEEE Transactions on Services Computing* 18(3), 2025.**
  航段级"接近干扰"：两机 x/y/z 间距小于阈值算干扰，间距为 0 算碰撞，严重度按对电池的影响分级。论文假设一个 super-provider 事先知道所有公司的飞行计划；future work 提到计划不可信、飞机偏离计划时需要实时检测。wingman 补的就是这块：计划靠不住时，用机上视觉估出这套干扰检测需要的间距和构型。
- **Srithar et al., "Impact of Spatial Proximity on Drone Services", *UbiComp Companion* 2024.**
  两架 Crazyflie 2.1 室内实测，间距 0.3–1 m，5 种相对构型。靠近时耗电普遍上升；前后跟飞时后机能借前机的上洗气流；上下叠飞时下面那架飞不稳。
- **Lin et al., "Dynamic and Immersive Framework for Drone Delivery Services in Skyway Networks", *ACM Transactions on Internet Technology* 25(1), 2025.**
  模拟器 SDaaSim（Unity + Python，AGPL-3.0）。只作背景，不用它的代码。

我由此得出两个设计点：

- 干扰发生在几个旋翼直径以内，所以近距离相对定位是主线，远距离避撞是第二条线。
- Srithar et al. 发现上下叠飞影响最大，而前视相机看不到头顶的飞机。相机朝向是一个要量化的问题（Q2 的 Det-Fly 部分和 Q3）。

我还会用到这些基线：AirTrack（arXiv 2209.12849）、一篇远距离单目测距论文（arXiv 2302.08943）、Dogfight、TransVisDrone，以及 IMRCLab 数据集论文（arXiv 2303.03898）里比较过的两种方法。

---

## 3. 研究问题

我把每个问题都写成"在哪份数据上、算什么指标、画什么图"，指标定义见第 5 节。

### Q1 近距离感知（IMRCLab）

- **Q1a 精度与代价**：一族可以量化到 int8 的小模型（至少 3 个规模），在 IMRCLab 真实测试集上的 3D 位置误差、距离误差、方位误差、构型准确率，随参数量和 int8 延迟怎么变。产出：精度–参数量、精度–延迟两张曲线图，标出帕累托前沿。
- **Q1b 量化代价**：同一模型 int8 相对 float32 的精度变化和延迟变化。
- **Q1c 对比**：在同一测试集、同一协议下，和 IMRCLab 数据集论文比较过的两种方法比。我复现不了的，就引用原文数字并写明协议差异，不和我的结果放在同一列。
- **Q1d 误差结构**：误差按距离分段怎么变；构型混淆矩阵（哪些构型容易混）。

### Q2 远距离感知

- **Q2a AOT 子集（主线）**：检出率和测距误差，随目标像素大小、距离怎么变。产出：按像素大小分段、按距离分段的检出率曲线和测距误差曲线。和 AirTrack、arXiv 2302.08943 的比较，只在协议一致时并列。
- **Q2b Det-Fly**：前视、俯视、仰视三类视角下的检测 AP 和召回，哪种最难。
- **Q2c NPS-Drones / FL-Drones**：按 Dogfight、TransVisDrone 论文里的协议算我的结果，和它们的公开数字对比。

Q2b、Q2c 取决于数据能不能在 Colab 里拿到（见第 4 节、第 9 节）；拿不到我就跳过，并写明原因。

### Q3 系统价值（纯 CPU，仿真）

我用墨尔本建筑数据自建航段网络，配上合成订单；其中一部分公司不报飞行计划，飞机也会偏离计划。

- **Q3a 只靠计划的盲区**：不报计划的公司比例为 0、25%、50%、75%、100% 时，"只靠计划"检测接近和碰撞事件的召回率和精确率。
- **Q3b 感知补回多少**：把 Q1/Q2 实测的感知误差（检出概率、位置误差，按距离分段）注入仿真，"计划加感知"的召回率和精确率比"只靠计划"高多少。
- **Q3c 相机朝向**：前视、上视、前视加上视三种配置，各能覆盖多少事件，按构型拆开看（上下叠飞的事件前视相机能看到多少）。

---

## 4. 数据与许可

我把每份数据的条款记在 `notes/` 里（一份数据一个文件）。下面是我启动时初步查到的信息；第 0 阶段我在 Colab 里每份只下一小部分，核实格式和条款。

| 数据 | 用途 | 内容 | 许可（初步，待核实） | 下载 | 条款记录 |
|---|---|---|---|---|---|
| IMRCLab/dataset-cv-rel-pos（TU Berlin；arXiv 2303.03898） | Q1 主数据 | Crazyflie AI-deck 真实飞行拍的 320×320 灰度图，加 Blender 合成图；每张图标注所有可见邻机相对相机的位置、中心像素和边框 | 代码仓库 MIT；README 没单独写数据的许可 | tubcloud.tu-berlin.de 共享链接，大小未知 | `notes/data-imrclab.md` |
| AOT（Amazon Prime Air，AWS Open Data，S3 桶 `airborne-obj-detection-challenge-training`） | Q2a | 空对空灰度图 2448×2048；计划内的目标带 `range_distance_m` | 搜索结果显示 CDLA-Permissive 1.0，官方注册页没有直接核实 | 全量约 13 TB，只能逐个序列下载，处理完就删 | `notes/data-aot.md` |
| Det-Fly（github.com/Jake-WU/Det-Fly，RA-L 2021） | Q2b | 13,000 多张空对空图，按前视、俯视、仰视分类 | 仓库 MIT | 图片在 OneDrive 和百度网盘，Colab 能否直接下未知 | `notes/data-detfly.md` |
| NPS-Drones / FL-Drones | Q2c | 视频；整理过的边框在 github.com/mwaseema/Drone-Detection | 标注仓库 MIT；视频条款未找到 | 视频下载页未找到 | `notes/data-nps-fl-drones.md` |
| 墨尔本市建筑数据 | Q3 航段网络 | 2023 Building Footprints；Development Activity Model Footprints（楼高是近似值，注明仅供示意） | Building Footprints 为 CC BY；不同门户写法不一致，以 data.melbourne.vic.gov.au 为准 | 门户下载 | `notes/data-melbourne.md` |
| 可选：Bogotá 外卖订单（Mendeley，数据集编号 m9z9hw4nsc） | Q3 订单时间分布 | 订单记录 | 未核实 | Mendeley | `notes/data-bogota-orders.md` |
| 可选：CMU DJI Matrice 100 送货飞行能耗（Scientific Data 2021） | Q3 能耗模型 | 飞行能耗记录 | 未核实 | 论文附带数据 | `notes/data-cmu-energy.md` |

补充说明：

- 第一版 Q3 只数漏掉的事件，不算能耗，所以两份可选数据可以不用。
- 下面这些页面我还没打开核实过：registry.opendata.aws、data.mendeley.com、www.nature.com、research.coe.drexel.edu。第 0 阶段我逐个打开确认；打不开就在 notes 里如实记录，不绕过。
- 数据只进 Colab 和 Google Drive，不经过我的电脑，不进 git。

---

## 5. 统一评估协议

我的所有实验共用这一套协议。协议参数统一放在 `configs/protocol.yaml`（第 0 阶段建立），代码里不写死阈值。

### 5.1 版本

- 第 0 阶段结束前协议版本是 `v0`（可改）；第 0 阶段验收时冻结为 `v1`。
- 每个 `results/<run_id>/` 记录协议版本号和 `protocol.yaml` 的哈希。
- 冻结后的任何改动：版本号加一，在 `notes/` 写明原因和影响范围，重跑受影响的实验。

### 5.2 坐标系

| 名称 | 原点 | 轴 | 用途 |
|---|---|---|---|
| 相机系 C | 相机光心 | x 右、y 下、z 沿光轴向前（OpenCV 约定） | 投影、模型的原始输出 |
| 观察者水平系 O | 观察者机体中心 | x 沿观察者航向在水平面上的投影向前，y 向左，z 竖直向上 | 相对位置、构型、所有 Q1 指标 |
| 世界系 W | 墨尔本 CBD 的一个固定点 | 东–北–上（ENU），米；平面坐标用 GDA2020 / MGA zone 55（EPSG:7855，第 3 阶段确认） | 仿真、接近与碰撞判定 |

- **相对位置 p**：邻机机体中心减观察者机体中心，在 O 系下表示，单位米。O 系去掉了观察者的横滚和俯仰，所以"上方""下方"总是相对于重力。
- **C → O**：需要相机安装外参（C 到机体的旋转和平移）和观察者的横滚、俯仰。数据集里没有姿态的，第 0 阶段记录实际有什么；兜底做法是假设水平（横滚 = 俯仰 = 0），这个近似写进对应的 notes。
- **图像坐标**：像素 (u, v)，u 向右，v 向下，像素中心在整数坐标上，左上角像素中心是 (0, 0)。
- **派生量**：距离 r = ‖p‖；水平距离 d_h = √(p_x² + p_y²)；仰角 θ = atan2(p_z, d_h) ∈ [−90°, 90°]；方位角 φ = atan2(p_y, p_x) ∈ (−180°, 180°]，0° 是正前方，+90° 是正左方。

### 5.3 构型类别

构型完全由相对位置 p 和阈值决定。真值和预测用同一个函数打标签。

| 类别 | 含义 |
|---|---|
| `above` | 邻机在上方（上下叠飞，我在下面，受下洗影响） |
| `below` | 邻机在下方（上下叠飞，我在上面） |
| `ahead` | 邻机在正前方（前后跟飞，我是后机） |
| `behind` | 邻机在正后方（前后跟飞，我是前机） |
| `side` | 邻机在左右两侧（并排；左右合并） |
| `level_offset` | 同高斜对角：同一高度，但不在正前、正后或正侧（Srithar et al. 的 Side-by-Side with Offset） |
| `vertical_offset` | 上下错开：高度明显不同，但没有到叠飞的角度（Srithar et al. 的 Top-Down with Offset） |
| `far` | 超出构型半径，不分构型 |

判定规则，按顺序取第一个满足的：

1. r > R_cfg → `far`
2. θ ≥ θ_v → `above`；θ ≤ −θ_v → `below`
3. |θ| > θ_s → `vertical_offset`
4. |φ| ≤ φ_0 → `ahead`
5. |φ| ≥ 180° − φ_0 → `behind`
6. 90° − φ_0 ≤ |φ| ≤ 90° + φ_0 → `side`
7. 其他 → `level_offset`

r = 0（两机重合）不是合法输入，函数直接报错；这种情况在接近判定里已经是碰撞。

初始值（第 0 阶段冻结）：

| 参数 | 初始值 | 说明 |
|---|---|---|
| θ_v | 60° | 叠飞的仰角下限 |
| θ_s | 20° | "同一高度"的仰角上限 |
| φ_0 | 30° | 前、后、侧三个扇区的半宽 |
| R_cfg | 1.0 m（Crazyflie 量级） | 取自 Srithar et al. 2024 实测间距的上限；其他机型按跨度 D 等比例缩放 |

这 7 类和 Srithar et al. 的 5 种相对位置一一对应（上下、前后各拆成两类），对应关系和依据在 `notes/protocol.md`。第 0b 阶段的数据显示，前视相机几乎看不到 `side`、`behind` 和 `below`，所以 Q1 的构型指标只在有样本的类别上算（见 5.7）。

### 5.4 接近与碰撞

我沿用 Rizvi et al. 的思路（各轴间距小于阈值算干扰，间距为 0 算碰撞），把它具体化成下面的形式：

- 每架飞机近似成一个与 W 系坐标轴对齐的盒子，半宽 (a_xy, a_xy, a_z)，按机型给定；D 是机型跨度（旋翼尖到旋翼尖），a_xy = D / 2。
- 两机在第 i 轴（i ∈ {x, y, z}）上的间距：g_i = max(0, |Δ_i| − (a_i^A + a_i^B))，Δ 是两机中心之差。
- **碰撞**：g_x = g_y = g_z = 0（两个盒子接触或重叠）。
- **干扰**：不是碰撞，且 g_x < τ_x、g_y < τ_y、g_z < τ_z 同时成立。
- 两机机型不同时，阈值按较大的跨度算：τ_i = k_i · max(D_A, D_B)。
- 感知得到的相对位置在 O 系下，先用观察者自己的航向转到 W 系，再做同样的判定。
- 初始值：τ_x = τ_y = τ_z = 2D。第 0 阶段核对 Rizvi et al. 原文的阈值定义（是不是三个轴同时满足、取值多少），以原文为准，写进 `notes/protocol.md`。Q3 里对 τ_z 做敏感性分析。
- **事件**：同一对飞机处于干扰或碰撞状态的一段最长连续时间算一个事件；这段时间里出现过碰撞，事件类型记为碰撞，否则记为干扰。仿真步长初始值 0.5 s。
- 严重度（按对电池的影响分级）第一版不做，因为第一版 Q3 不算能耗。

### 5.5 数据划分

- 一律按序列（一次飞行、一段视频）划分，不按帧划分。同一个序列不会同时出现在两个集合里，测试负责检查。
- 划分清单提交在 `configs/splits/<dataset>.yaml`，在跑任何模型之前定下来。
- 模型选择只用验证集；测试集只用于最终评估。
- **IMRCLab**：训练 = 合成图 + 真实训练序列；验证、测试 = 真实序列。如果数据集论文定义了划分，为了对比优先沿用（第 1 阶段确认）。"只用合成图训练"作为消融单独报。
- **AOT**：固定的序列子集，清单和选择方式在第 2 阶段开头提交，之后不改。
- **Det-Fly、NPS-Drones / FL-Drones**：有官方或对比论文的划分就沿用，没有就按序列划分。

### 5.6 输入分辨率

- **Q1**：320×320 灰度（IMRCLab 原始分辨率），不缩放。模型内部怎么下采样随意，延迟按 320×320 输入测。
- **Q2a AOT**：原图 2448×2048。检测器在原分辨率的切块上跑，切块大小在第 2 阶段的设计说明里定，评估前冻结。目标大小一律按原图像素算。
- **Q2b、Q2c**：第 0 阶段看过原始分辨率后定，写进 `protocol.yaml`。

### 5.7 指标

#### Q1 相对定位

- **匹配**：每张图里，预测和真值按图像中心像素距离做匈牙利匹配，距离 ≤ m_px 才算匹配（初始值 m_px = 16 px，320×320 下）。没匹配上的真值算漏检，没匹配上的预测算误检，另外报检测的精确率和召回率。
- 下面的误差只在匹配上的邻机上算：
  - **距离误差** e_r = |r̂ − r|（米），以及相对误差 e_r / r；
  - **方位误差** e_b = p̂ 和 p 之间的夹角（度）；
  - **3D 位置误差** e_p = ‖p̂ − p‖（米）。
- 每个误差报中位数、平均数、90 分位数，并按距离分段报：[0, 0.5)、[0.5, 0.75)、[0.75, 1.0)、≥ 1.0 m（第 0b 阶段按 IMRCLab 真实飞行的距离分布定的，见 `notes/protocol.md`）。
- **构型**：在真值 r ≤ R_cfg 的匹配邻机上，报 7 类（不含 `far`）的准确率和 macro-F1（只对测试集里有样本的类别取平均），以及混淆矩阵。预测构型由 p̂ 经同一个函数得到；如果模型另有直接预测构型的分类头，两种都报。

#### Q2 检测与测距

- **匹配**：IoU ≥ 0.2 算匹配，以下两种情况例外：
  - AOT 的近似框（挑战方把小目标近似成半径 3 px、8 px 的圆，边框正好是 6×6、16×16）一律按中心距离匹配，分别 ≤ 4 px、≤ 8 px；
  - 其他真值边框 s < 8 px 时，按中心距离 ≤ 4 px 匹配（s = √(宽 × 高)，原图像素）。
- **目标大小分段**（s，原图像素）：[0, 8)、[8, 16)、[16, 32)、[32, 64)、≥ 64，只统计真实边框；近似框不代表目标的真实大小，按 6 px、16 px 两类单独报召回。
- **距离分段**（AOT 的 `range_distance_m`）：[0, 100)、[100, 200)、[200, 400)、[400, 700)、[700, 1000)、[1000, 2000)、≥ 2000 m。700 m 是官方子集用的距离上限；分段依据见 `notes/protocol.md`。
- **检出率**：在一个固定工作点上的召回率，按大小、距离分段报；工作点 = 验证集上 F1 最大的置信度阈值。同时报完整的 PR 曲线、AP，以及每帧误检数（误检没有真值距离，只报总体）。
- **测距误差**：匹配上且有距离真值的目标上，|r̂ − r| 和 |r̂ − r| / r，按距离分段报中位数和 90 分位数。
- **Det-Fly**：三类视角各自的 AP（IoU 0.5）和召回，附样本量。
- **和已有方法对比**：另外按对方论文的匹配规则和指标再算一遍，和我的主协议分开报。引用的数字标"引自论文"。

#### 延迟与模型大小

- ONNX Runtime，`CPUExecutionProvider`；int8 静态量化（QDQ 格式，权重按通道量化），校准集是训练集里固定的一小部分，清单提交在 `configs/`。
- `intra_op_num_threads = 1`，`inter_op_num_threads = 1`，顺序执行，图优化开到 `ORT_ENABLE_ALL`；batch 1；输入为协议分辨率的固定随机张量。
- 预热 50 次，再计时 500 次（`time.perf_counter`），报中位数和 90 分位数（毫秒）。float32 的 ONNX 模型用同样设置也测一遍。
- 记录 CPU 型号和 ONNX Runtime 版本。Colab 每次分到的 CPU 可能不同，同一张对比图里的模型必须在同一次会话里测。
- 模型大小：float 模型的参数量，以及 int8 `.onnx` 文件的字节数。
- Q2 报每个切块和每帧的延迟。

#### Q3 仿真

- **真值事件**：由飞机的真实轨迹（包含偏离计划的部分）按 5.4 算出。
- **两种检测方式**：
  - 只靠计划：只用报了计划的公司的飞行计划预测事件；
  - 计划加感知：在"只靠计划"之上，加入每架飞机机载相机看到的邻机（在视场和量程之内，按 Q1/Q2 的检出概率被检出，位置带 Q1/Q2 的误差）。
- **事件匹配**：预测事件和真值事件属于同一对飞机、时间区间有重叠（容差初始值 1 s）才算匹配，一对一。
- **召回率** = 匹配上的真值事件 / 真值事件；**精确率** = 匹配上的预测事件 / 预测事件。按事件类型（干扰、碰撞）、这对飞机的报计划情况（都报、一方不报、都不报）、事件开始时的构型分别报。
- **相机覆盖率**：事件期间只要有一个时刻，邻机落在两机中任一台相机的视场和量程内，就算覆盖。覆盖率 = 被覆盖的真值事件 / 真值事件。前视、上视、前视加上视分别算。
- **感知误差来源**：从 Q1/Q2 的 `results/` 文件读（检出概率按距离分段，位置误差按距离分段经验重采样），记录来源 run_id。在 Q1/Q2 结果出来之前，用参数化误差模型做扫描，结果标注为"假设误差"。
- 每个设置跑 5 个随机种子（`_s0` 到 `_s4`），报平均和最小–最大范围。
- 飞行计划偏离模型（水平偏移随机游走、时间延误）的参数在第 3 阶段的设计说明里定。

#### 一定要成立的检查

- 把真值当预测输入评估代码：所有误差为 0，准确率、召回率、精确率为 1。
- 合成图上已知位置的目标，经"理想检测器"（直接读合成标签）评估后误差为 0。
- 所有公司都报计划且飞机不偏离计划时，"只靠计划"的召回率和精确率都是 1。

### 5.8 结果记录

每次运行写一个 `results/<run_id>/`，run_id 形如 `20270115_imrc_tinynet`，用了随机种子的加 `_s0`。数据集简称：`imrc`、`aot`、`detfly`、`nps`、`fl`、`sim`。

| 文件 | 内容 |
|---|---|
| `config.yaml` | 完整生效配置 |
| `meta.json` | run_id、种子、git commit 和是否有未提交改动、协议版本和哈希、Python 版本、包版本（含 numpy、torch、onnxruntime、opencv；没装的记 null）、操作系统、CPU 型号、GPU 型号（Colab 的 GPU 类型）、开始和结束时间 |
| `metrics.json` | 汇总指标 |
| `per_sequence.csv` | 每个序列或分片一行 |
| `progress.json` | 已完成的序列或分片（续跑用） |
| `figures/` | 小图（PNG 或 SVG），只用合成帧或许可允许的帧 |

逐帧预测这类大文件留在 Drive 上；单个文件超过约 5 MB 的不进 git。

---

## 6. 阶段与验收标准

| 阶段 | 内容 | 在哪跑 |
|---|---|---|
| 0a | 评估协议代码、合成测试数据生成器、结果记录工具 | 本地 |
| 0b | 数据可达性与许可核实、协议冻结、锁版本 | Colab + 本地 |
| 1 | Q1 近距离相对定位（IMRCLab） | Colab + 本地 |
| 2 | Q2 远距离检测与测距（2a AOT 子集，2b Det-Fly，2c NPS/FL-Drones） | Colab + 本地 |
| 3 | Q3 航段仿真与相机朝向 | Colab（CPU 运行时）+ 本地 |
| 4 | 写作与演示 | 本地 |

我可以在第 2 阶段之前或同时开始第 3 阶段：先用参数化误差模型，Q1/Q2 的结果出来后再换成实测误差。

### 第 0a 阶段：协议代码与合成数据（本地）

产出：

- `configs/protocol.yaml` 和 `src/wingman/protocol.py`（读取、校验、算哈希）；
- `geometry.py`（C、O、W 之间的变换，针孔投影，派生角度）、`labels.py`（构型）、`proximity.py`（间距、干扰、碰撞、从时间序列提取事件）、`metrics.py`（第 5.7 节的全部指标和匹配）；
- `synth.py`：合成测试图生成器。纯 numpy，针孔相机，已知内参；无人机画成 X 形机架加 4 个旋翼圆盘，按已知 3D 位置投影；背景加渐变和噪声；固定种子可复现；标注格式和数据适配器的输出一致；
- `runinfo.py`：写 `results/<run_id>/` 的 `config.yaml` 和 `meta.json`；
- `annotations.py`（真值和预测共用的标注格式）和 `assignment.py`（匈牙利算法，不依赖 SciPy）。

验收：

- [ ] 所有协议参数都在 `protocol.yaml` 里，有版本号；代码里没有写死的阈值
- [ ] 构型函数：每条边界（θ = θ_v、θ = θ_s、|φ| = φ_0 等）和 r = 0 都有测试，结果和 5.3 一致
- [ ] 接近与碰撞：盒子刚好接触、间距刚好等于阈值、只有一个轴超阈值等情况都有测试
- [ ] 指标：真值当预测时误差为 0、各种率为 1；已知偏移的输入得到手算结果
- [ ] 合成数据：已知 3D 位置投影出的中心像素和解析解一致；渲染图里机体的质心和投影中心相差不到 0.5 px；理想检测器在合成数据上评估误差为 0
- [ ] `meta.json` 包含 5.8 列出的全部字段；没装 torch 时对应版本记为 null，不报错
- [ ] 测试检查所有核心模块都不 import torch
- [ ] `ruff check`、`ruff format --check`、`pytest` 通过

### 第 0b 阶段：数据核实与协议冻结（Colab + 本地）

我分两轮做：

1. **探查**：`scripts/probe_data.py` 先列出每份数据的远端清单和大小，再只读很小的样本。压缩包和大文件用 HTTP Range 只读需要的部分，每次下载都有上限。每一步的结果和错误都写进 `results/<run_id>/summary.json`。环境由 `scripts/colab_env.py` 记录。
2. **定稿**：根据探查结果完善适配器，看分布定分段边界，填完 notes，冻结协议，锁版本。

产出：

- `notebooks/00_data_probe.ipynb`（薄启动器）和对应脚本：每份数据只下一小部分到 Colab，用适配器解析，写一个格式摘要到 `results/<run_id>/`（文件数、分辨率、标注字段、样本数、每个序列的帧数、全量大小估计）；
- `notes/data-*.md` 填完；`notes/protocol.md` 写清 5.3、5.4 和文献定义的对应关系；`notes/colab-env.md` 记录 Colab 的 Python 版本和预装的 torch 版本；
- `requirements.txt` 锁版本。

验收：

- [ ] 每份数据的 notes：许可原文链接、关键条款、核实日期；能否再分发；能否在图里用原始帧；Colab 下载方式和结果（成功，或失败原因）
- [ ] 每份能下的数据：适配器能解析样本，`results/<run_id>/` 里有格式摘要
- [ ] IMRCLab 标注的坐标系弄清楚，写明怎么换到 O 系（有没有姿态数据）
- [ ] 看过 IMRCLab 的距离分布、AOT 子集的距离和目标大小分布后，分段边界定下来
- [ ] 读完 Srithar et al. 和 Rizvi et al. 的定义，5.3、5.4 的初始值确认或修改
- [ ] `protocol.yaml` 冻结为 `v1`
- [ ] Colab 的 Python 版本已记录，依赖已锁版本
- [ ] 数据没有进我的电脑，也没有进 git

### 第 1 阶段：Q1 近距离相对定位（IMRCLab）

产出：

- `datasets/imrclab.py`（不 import torch）和 `configs/splits/imrc.yaml`；
- `models/`：小 CNN 族（至少 3 个宽度）、训练脚本（可续跑）、ONNX 导出、int8 量化、延迟测量；
- `notebooks/10_q1_train.ipynb`；
- 本地报告脚本：从 `results/` 生成曲线和表格。

验收：

- [ ] 按序列划分，测试检查训练、验证、测试三者没有重叠
- [ ] 至少 3 个模型规模，每个都有 float 和 int8 的 `results/<run_id>/`
- [ ] 精度–参数量、精度–延迟曲线（从 `results/` 生成）
- [ ] int8 相对 float 的精度和延迟变化表；int8 明显好于 float 时先查原因
- [ ] 按距离分段的误差表，构型混淆矩阵
- [ ] 两种对比方法：同协议复现的结果，或引用原文数字并写明协议差异
- [ ] 训练断线后能从 Drive 上的 checkpoint 续跑；续跑逻辑在本地 CPU 上用合成数据的微型训练测过（需要 torch 的测试在没装 torch 时自动跳过）

### 第 2 阶段：Q2 远距离检测与测距

我在开头先写一页设计说明（`notes/q2-design.md`）：AOT 子集怎么选、切块大小、测距方法、匹配规则确认。

产出：

- `datasets/aot.py`：按序列清单逐个下载 → 推理 → 保存预测 → 删除原始帧，记录进度和磁盘占用；
- 检测与测距模型，`notebooks/20_q2_aot.ipynb`；
- 视数据可达性：`datasets/detfly.py`、`datasets/nps_fl.py` 和对应笔记本。

验收：

- [ ] AOT 子集序列清单和选择方式在评估前提交到 `configs/`
- [ ] 逐序列处理、可续跑；每个序列处理完原始帧就删，日志里有磁盘占用
- [ ] 检出率、测距误差按像素大小、距离分段的表和图
- [ ] 远处或小目标的指标好于近处或大目标时，先查原因
- [ ] 和 AirTrack、arXiv 2302.08943 的比较只在协议一致时并列，否则分开写
- [ ] Det-Fly：三类视角各自的 AP、召回和样本量；拿不到数据就写明跳过
- [ ] NPS/FL-Drones：按对方协议算的结果，引用的数字单独标注；拿不到视频就写明跳过

### 第 3 阶段：Q3 航段仿真与相机朝向

我在开头先写一页设计说明（`notes/q3-design.md`）：航段网络怎么从建筑数据生成、订单模型、偏离模型、相机视场和量程。

产出：

- `datasets/melbourne.py`：建筑轮廓和楼高 → 障碍物；
- `sim/`：航段网络、订单、航班、偏离计划、事件检测、感知模型、相机视场（全部不 import torch）；
- `notebooks/30_q3_sim.ipynb`（CPU 运行时，因为要下载墨尔本数据）；本地测试只用玩具网格。

验收：

- [ ] 同种子同结果（测试）
- [ ] 所有公司都报计划且不偏离时，"只靠计划"的召回率和精确率都是 1（测试，加一次实跑）
- [ ] 感知零误差、视场全覆盖时，"计划加感知"补回所有在感知范围内的事件（测试）
- [ ] 不报计划比例 × 相机朝向 × 5 个种子的结果全部在 `results/` 里
- [ ] 感知误差从 Q1/Q2 的 `results/` 读取并记录来源 run_id；在那之前的结果标注为"假设误差"
- [ ] 按构型统计的前视、上视覆盖率
- [ ] τ_z 的敏感性分析

### 第 4 阶段：写作与演示

- [ ] README 总表由脚本从 `results/` 生成，每个数字能追溯到具体文件
- [ ] 图只用合成帧或许可允许的帧，理由记在 `notes/`
- [ ] `notes/` 里每份数据的条款完整
- [ ] 简历条目（`notes/resume.md`），数字全部来自 `results/`
- [ ] 可选：浏览器演示（ONNX Runtime Web 跑 int8 模型，输入合成帧）

---

## 7. 代码结构（计划）

```
wingman/
├── GUIDE.md  README.md
├── pyproject.toml  requirements.txt  requirements-dev.txt
├── configs/            # protocol.yaml、数据划分、实验配置
├── src/wingman/
│   ├── geometry.py  labels.py  proximity.py  metrics.py  protocol.py   # 核心，不 import torch
│   ├── annotations.py  # 真值和预测共用的标注格式
│   ├── assignment.py   # 匈牙利算法（一对一匹配）
│   ├── synth.py        # 合成测试图
│   ├── runinfo.py      # 写 results/<run_id>/ 的元数据
│   ├── probe.py        # 探查数据用的纯函数（清单、结构、分布）
│   ├── remote.py       # 网络读取（标准库；有字节上限，支持 HTTP Range）
│   ├── datasets/       # 数据适配器，不 import torch
│   ├── sim/            # 航段仿真，不 import torch
│   └── models/         # 只有这里用 torch 和 ONNX Runtime
├── scripts/            # 笔记本调用的命令行入口
├── notebooks/          # Colab 薄启动器
├── tests/
├── results/<run_id>/   # 进 git
├── figures/            # README 和报告用的图，本地从 results/ 生成
└── notes/              # 中文笔记和条款记录
```

- 路径一律用 `pathlib`，代码要在 macOS、Windows、Linux 上都能跑。
- 需要 torch 的测试标 `@pytest.mark.torch`，或者在模块开头写 `pytest.importorskip("torch")`；没装 torch 时自动跳过。

---

## 8. 工作流程：本地和 Colab

### 8.1 本地

我在本地只做三件事：写代码；跑 `ruff` 和 `pytest`（CPU，只用合成数据）；根据 `results/` 生成报告和图。我不在本地下载数据、训练或跑完整评估。

本地环境只装开发依赖，不装 torch：

macOS / Linux：

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements-dev.txt
```

Windows（PowerShell）：

```powershell
uv venv .venv
.venv\Scripts\activate
uv pip install -r requirements-dev.txt
```

检查：

```bash
ruff check .
ruff format --check .
pytest
```

Git：

- 每个阶段（或一个范围明确的任务）一个分支，在本地提交。提交前上面三项检查都要通过。
- 检查过提交后，我把分支推到 GitHub，开 PR 合进 main。PR 描述写清改了什么，并对照第 6 节逐条勾验收标准。

### 8.2 Colab

Colab 只从 GitHub 拉代码，不往 GitHub 推，所以笔记本里不放 GitHub token，也不配置 git 身份。仓库是公开的，Colab 用 HTTPS 匿名 clone；如果以后改成私有仓库，我要先改这一节。

**每次去 Colab 跑之前，我先把要用的分支推到 GitHub**，否则 Colab 跑的是旧代码。

笔记本是薄启动器，固定这几步：

```python
# 1. 参数
BRANCH = "main"                    # 这个分支必须已经推到 GitHub
RUN_ID = "20270115_imrc_tinynet"
REPO_URL = "https://github.com/patrickxuzihan/Wingman.git"
DRIVE_ROOT = "/content/drive/MyDrive/wingman"

# 2. 挂载 Google Drive
from google.colab import drive
drive.mount("/content/drive")

# 3. 拉代码（只读）
!rm -rf /content/wingman
!git clone --depth 1 --branch {BRANCH} {REPO_URL} /content/wingman
%cd /content/wingman
!git log -1 --format=%H
!python --version

# 4. 安装
!pip install -q -r requirements.txt
!pip install -q -e . --no-deps

# 5. 调脚本（脚本在各阶段加入）
!python scripts/<script>.py --config configs/<experiment>.yaml --run-id {RUN_ID} --drive-root {DRIVE_ROOT}
```

Drive 上的目录：

```
MyDrive/wingman/
├── data/<dataset>/          # 小样本和缓存；AOT 只放当前在处理的序列
├── checkpoints/<run_id>/    # last.pt、best.pt
└── results/<run_id>/        # 跑完拷回本地仓库
```

- 大量小文件从 Drive 读很慢：先把压缩包拷到 `/content`，在那里解压和读取。
- **断线续跑**：脚本每处理完一个序列或分片就更新 Drive 上的 `progress.json`；重新运行同一个 run_id 时跳过已完成的部分。训练每隔固定步数把 checkpoint 写到 Drive，重启时从 `last.pt` 接着训。
- **结果拷回本地**：我从 Drive 下载 `results/<run_id>/`，放进本地仓库的 `results/<run_id>/`，确认没有超过约 5 MB 的文件、没有数据集帧，然后提交。如果用 Google Drive 桌面版，我只同步 `results/`，不同步 `data/` 和 `checkpoints/`。
- **合理性检查**：在新结果上继续之前，我先检查：
  - `meta.json` 里的 commit 在仓库里存在；
  - 合成图上已知位置的误差为 0；
  - 远处或小目标的指标没有好于近处或大目标；
  - int8 没有明显好于 float；
  - 同一个序列没有同时出现在训练和测试里。

---

## 9. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| IMRCLab 数据没写许可 | 不确定能否再分发、能否展示原始帧 | 只在 Colab 和 Drive 里做研究用途，不再分发；图用合成帧；第 0b 阶段确认，必要时我去问数据作者 |
| IMRCLab 共享链接失效或大小超出预期 | 第 1 阶段卡住 | 第 0b 阶段先探；下好的数据留在 Drive 私有目录 |
| AOT 太大，Colab 磁盘和计算单元有限 | 跑不完 | 固定子集；逐序列下载 → 推理 → 删帧；先跑 1–2 个序列估算每序列耗时，再定子集大小 |
| AOT 许可未直接核实 | 能否使用、能否展示不确定 | 在官方页面核实前不展示任何 AOT 帧 |
| Det-Fly 在 OneDrive 和百度网盘，Colab 可能下不了 | Q2b 做不了 | 试 OneDrive 直链；不行就跳过 Q2b 并记录；数据不经过我的电脑中转；相机朝向问题由 Q3 仿真回答 |
| NPS/FL-Drones 视频找不到 | Q2c 做不了 | 找不到就跳过，写明 |
| Colab 断线 | 白跑 | 逐序列、分片处理；`progress.json`；checkpoint 定期写 Drive |
| 忘了先推代码就去 Colab 跑 | 跑的是旧代码 | 笔记本打印 commit；`meta.json` 记录 commit；结果拷回后核对 |
| Colab 每次分到的 CPU、GPU 不同 | 延迟不可比 | 同一张对比图的模型在同一次会话里测；记录硬件；延迟只做相对比较 |
| Colab 的 CPU 不是机载芯片 | "能放上无人机"的说服力有限 | 同时报参数量、int8 模型大小、单线程延迟；真机部署写进局限 |
| 合成图到真实图的差距 | 合成数据训练的模型在真实图上掉点 | 测试集只用真实图；"只用合成图训练"单独作为消融报 |
| 序列泄漏 | 结果虚高 | 按序列划分；测试检查无重叠 |
| 协议漂移 | 前后结果不可比 | 协议版本号和哈希写进每个 run；改协议要重跑 |
| torch、ONNX Runtime、OpenCV 版本差异 | 结果不能复现 | 每个 run 记录版本；跑通后锁版本 |
| 数据误进本地电脑或 git | 违反数据规则 | 本地只用合成数据；`.gitignore` 排除数据、权重和图像；Drive 桌面版只同步 `results/` |
| 画面里出现人 | 隐私问题 | 默认不展示任何真实帧 |
| 三个研究问题范围太大 | 做不完 | Q1 是主线；Q2 里 AOT 是主线，Q2b、Q2c 视数据而定；Q3 可以先用参数化误差，不必等 Q2 |

---

## 10. 待定事项

| 事项 | 什么时候定 |
|---|---|
| IMRCLab 数据集论文比较过的两种方法是什么、有没有代码 | 第 1 阶段开头 |
| Srithar et al. 5 种构型的具体定义，和 5.3 怎么对应 | 第 0b 阶段 |
| Rizvi et al. 干扰阈值的定义和取值 | 第 0b 阶段 |
| Colab 的 Python 版本和预装 torch 版本 | 第 0b 阶段 |
| 各分段边界（距离、目标大小） | 第 0b 阶段 |
| AOT 子集怎么选 | 第 2 阶段开头 |
| 代码的许可证 | 第 4 阶段之前 |
