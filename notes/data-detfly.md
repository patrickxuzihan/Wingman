# Det-Fly：条款与访问记录

状态：部分核实。README 和 LICENSE 我已经读过（2026-12-09）；Colab 能否下载等第 0b 阶段探查。

## 基本信息

- 用途：Q2b，看相对视角对检测难度的影响。
- 来源：https://github.com/Jake-WU/Det-Fly
- 论文："Air-to-Air Visual Detection of Micro-UAVs: An Experimental Evaluation of Deep Learning"，IEEE Robotics and Automation Letters 6(2)，2021，第 1020–1027 页。
- 内容（README）：13,000 多张空对空图，目标无人机由另一架飞行中的无人机（DJI Mavic2）拍摄。视角分三类：front view、top view、bottom view，占比 36.4%、32.5%、31.1%。

## 许可与条款

- 仓库许可：MIT，"Copyright (c) 2020 Jake-WU"。条文只说"the Software"，没有提到图片和标注。
- 数据许可：README 没有单独写数据的许可或使用条款。
- 能否再分发：不确定。
- 能否在图里展示原始帧：不确定，默认不展示。
- 画面里会不会出现人：TODO
- 核实日期和方式：2026-12-09，读了 GitHub README 和 LICENSE。

## 访问

- README 给了四个下载链接：
  - OneDrive/SharePoint 上的标注文件夹和 JPEGImages 文件夹各一个；
  - 百度网盘上的标注和图片各一个（带提取码）。
- 这些都是共享文件夹，一般要用浏览器打开。探查脚本只检查它们从 Colab 能不能访问、返回的是什么页面。
- 如果 Colab 下不了，我就跳过 Q2b 并在这里记录原因。数据不经过我的电脑中转。
- 全量大小：README 没写。

## 格式

- 标注格式：README 没写。文件夹名 JPEGImages 像 Pascal VOC 的布局，但没有明说。
- 图像分辨率、视角标签怎么给出、有没有官方划分：README 都没写。

## 结论

TODO（Colab 探查后填写）
