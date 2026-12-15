# 墨尔本市建筑数据：条款与访问记录

状态：两个数据集都已在门户上找到并读了元数据（第一轮探查，`results/20261209_melbourne_probe`）。

## 基本信息

- 用途：Q3，生成航段网络的障碍物（建筑轮廓和楼高）。
- 门户：https://data.melbourne.vic.gov.au/ （Opendatasoft，API 在 `/api/explore/v2.1/`）。

## 2023 Building Footprints

- 数据集 id：`2023-building-footprints`。
- 许可：门户写 "CC BY"，链接是 CC BY 4.0 的法律条文。门户的署名字段是空的，所以第 3 阶段用到时，我按 CC BY 的要求署名 City of Melbourne，并附上数据集链接和许可链接。
- 记录数：41,701（门户元数据，不是我的结果）。
- 采集时间：2023 年 5 月；不再更新。门户给的可靠性等级是 "Useful with caveats"。
- 字段：
  - `structure_extrusion`：每栋建筑或结构的高度值；
  - `footprint_extrusion`：每个轮廓多边形的高度值；
  - 四个以 AHD（澳大利亚高程基准）表示的高程：`structure_max/min_elevation`、`footprint_max/min_elevation`；
  - 其余还有 `roof_type`、`footprint_type`、`structure_id`、`date_captured` 和几何字段。
  - 高度的单位门户没写。
- 同一栋楼可能有多个叠起来的多边形，分别表示塔楼、裙楼和退台。
- 坐标参考系：门户元数据没写。探查读了 500 条样本，坐标都是经纬度（经度 144.906–144.991，纬度 −37.847 到 −37.776），我推测是 WGS84，第 3 阶段确认。
- 高度单位门户没写。样本里 `structure_extrusion` 的中位数是 7.0，最大 154.5，量级像是米，第 3 阶段确认。
- 导出格式：门户提供 csv、json、geojson、shp、parquet 等。

## Development Activity Model Footprints

- 数据集 id：`development-activity-model-footprints`，许可 CC BY（CC BY 4.0），1,274 条记录，门户上的修改日期是 2022-11-09。
- 字段：`bldhgt_ahd`（楼顶高程）、`base_ahd`（地面高程）、`num_floors`、`status`、`permit_num`、`address`、`land_use_1/2/3`、`shape_type`、`datadate`、几何字段。
- 另一个同名系列的数据集 `development-activity-model-sketchup-massing` 没有记录，说明里写着楼高只是近似值，不适合用于分析或比较。
- 不管最后用哪个，用到它的结果里我都注明"楼高只是示意"。

## 访问

- 导出接口：`/api/explore/v2.1/catalog/datasets/<id>/exports/<格式>`（Opendatasoft 的标准接口，探查时确认）。
- 我只在 Colab 里下载，数据不进我的电脑。

## 结论

能用。主要用 2023 Building Footprints，许可 CC BY 4.0，门户提供直接导出。高度单位和坐标参考系在第 3 阶段使用前再确认。
