# Colab 环境记录

## 2026-12-09（第 0b 阶段第一轮，CPU 运行时）

来源：`results/20261209_colab_env/env.json`。

- Python：3.13.18
- 系统：Linux 6.6（x86_64，glibc 2.39）
- CPU：Intel Xeon @ 2.20GHz，2 核；内存 12.7 GB；`/content` 磁盘约 226 GB
- GPU：无（CPU 运行时）
- 预装包：

| 包 | 版本 |
|---|---|
| numpy | 2.4.6 |
| pyyaml | 6.0.4 |
| matplotlib | 3.10.0 |
| pillow | 13.0.0 |
| torch | 2.14.1+cpu |
| torchvision | 0.29.1+cpu |
| opencv | 5.1.0.95 |
| scipy | 1.16.3 |
| pandas | 2.2.3 |
| shapely | 2.2.0 |
| geopandas | 1.2.1 |
| pyproj | 3.8.0 |
| pytest | 9.2.0 |
| onnx、onnxruntime | 未预装 |

## 锁版本

- `requirements.txt` 按上表锁定 numpy、pyyaml、matplotlib、pillow，这样在 Colab 上安装时不会换掉预装版本。
- torch 用 Colab 预装的版本。GPU 运行时的 torch 是 CUDA 版，版本号可能和 CPU 运行时不同；第 1 阶段第一次用 GPU 运行时，我会再记录一次。
- onnx 和 onnxruntime 在第 1 阶段加入，到时锁版本。
- 本地开发环境用同样的版本，Python 用 3.12（项目支持 3.10–3.13）。
