# notes

我的工作笔记，中文。

## 数据条款

我给每份数据建了一个文件，记录许可、访问方式和格式。第 0b 阶段我在 Colab 里核实后填完；核实之前的内容都标"未核实"。

| 文件 | 数据 | 用途 |
|---|---|---|
| [data-imrclab.md](data-imrclab.md) | IMRCLab/dataset-cv-rel-pos | Q1 主数据 |
| [data-aot.md](data-aot.md) | Airborne Object Tracking（AOT） | Q2a |
| [data-detfly.md](data-detfly.md) | Det-Fly | Q2b |
| [data-nps-fl-drones.md](data-nps-fl-drones.md) | NPS-Drones / FL-Drones | Q2c |
| [data-melbourne.md](data-melbourne.md) | 墨尔本市建筑数据 | Q3 |
| [data-bogota-orders.md](data-bogota-orders.md) | Bogotá 外卖订单（可选） | Q3 |
| [data-cmu-energy.md](data-cmu-energy.md) | CMU DJI Matrice 100 能耗（可选） | Q3 |

## 每个条款文件里我要回答的问题

1. 许可是什么，原文在哪（链接、核实日期、关键条款原文摘录）。
2. 能不能用于我的研究，能不能再分发。
3. 能不能在图或演示里展示原始帧；画面里会不会出现人。
4. 在 Colab 里怎么下载，下载是否成功；失败的话原因是什么。
5. 格式：文件结构、分辨率、标注字段、坐标系、样本数、全量大小。

## 我后面会加的笔记

- `protocol.md`：评估协议里的定义和文献定义的对应关系，以及协议的每次改动。
- `colab-env.md`：Colab 的 Python 版本和预装包版本。
- [q1-design.md](q1-design.md)：第 1 阶段的数据划分、模型输入输出和理由。
- `q2-design.md`、`q3-design.md`：第 2、3 阶段开头的设计说明。
