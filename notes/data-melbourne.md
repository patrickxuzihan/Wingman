# 墨尔本市建筑数据：条款与访问记录

状态：2023 Building Footprints 的元数据已在门户上核实（2026-12-09）；Development Activity Model Footprints 还没确认是哪个数据集。

## 基本信息

- 用途：Q3，生成航段网络的障碍物（建筑轮廓和楼高）。
- 门户：https://data.melbourne.vic.gov.au/ （Opendatasoft，API 在 `/api/explore/v2.1/`）。

## 2023 Building Footprints

- 数据集 id：`2023-building-footprints`。
- 许可：门户写 "CC BY"，链接是 CC BY 4.0 的法律条文。门户的署名字段是空的。TODO：我要确认署名文本，用的时候写进 README。
- 记录数：41,701（门户元数据，不是我的结果）。
- 采集时间：2023 年 5 月；不再更新。门户给的可靠性等级是 "Useful with caveats"。
- 字段：
  - `structure_extrusion`：每栋建筑或结构的高度值；
  - `footprint_extrusion`：每个轮廓多边形的高度值；
  - 四个以 AHD（澳大利亚高程基准）表示的高程：`structure_max/min_elevation`、`footprint_max/min_elevation`；
  - 其余还有 `roof_type`、`footprint_type`、`structure_id`、`date_captured` 和几何字段。
  - 高度的单位门户没写。
- 同一栋楼可能有多个叠起来的多边形，分别表示塔楼、裙楼和退台。
- 坐标参考系：门户元数据没写；边界框的数值是经纬度，我推测是 WGS84，待确认。

## Development Activity Model Footprints

- 在门户里还没确认是哪个数据集 id。搜索结果里有一个 `development-activity-model-sketchup-massing`，它的说明是：楼高只是近似值，不反映建筑细节，不适合用于分析或比较。
- 探查脚本会再搜一次，并读出各候选数据集的元数据。
- 不管最后用哪个，用到它的结果里我都注明"楼高只是示意"。

## 访问

- 导出接口：`/api/explore/v2.1/catalog/datasets/<id>/exports/<格式>`（Opendatasoft 的标准接口，探查时确认）。
- 我只在 Colab 里下载，数据不进我的电脑。

## 结论

TODO（Colab 探查后填写）
