# XFeat Edge Visual Localization & ONNX Runtime Optimization

面向边缘计算平台的轻量化深度特征（**XFeat**, CVPR 2024）视觉定位、**ONNX Opset-17 算子重构与无 PyTorch 依赖推理优化**基准评测项目。

所有数据均在 **Intel Core i7-9700F + NVIDIA GeForce RTX 3060 12 GB** 平台基于官方 **TUM `rgbd_dataset_freiburg1_xyz`**（787 帧同步 RGB-D + 毫米级真值轨迹）与官方 XFeat 预训练权重实测获得。

---

## 1. 核心实测结果一览

### 1.1 ONNX 导出、算子重构与跨平台推理性能（`640×480`, `top_k=2000`）

针对官方 `XFeatModel` 中的非标准 `Tensor.unfold`，重写为等价纯 `Reshape + Transpose` 导出 **ONNX Opset-17**（见 [`src/xfeat_onnx_wrapper.py`](src/xfeat_onnx_wrapper.py) 与 [`weights/xfeat_640x480.onnx`](weights/xfeat_640x480.onnx)）：
- **模型精简**：权重体积由 `5.96 MB`（含未用 fine-matcher）精简至 **`2.53 MB`**（`-57.6%`）。
- **数值一致性验证（PyTorch vs ONNX Runtime）**：特征图 `max_abs_diff = 4.21e-6`，关键点热图 `9.75e-6`，置信度图 `4.46e-6`。

| 推理后端 | 平均耗时 (ms) | P95 耗时 (ms) | 推理帧率 (FPS) | 相对 PyTorch-CPU 加速 | CPU 占用 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch CPU | 53.75 | 55.08 | 18.61 | 1.00× | 95.5% |
| **ONNX Runtime CPU（4 线程限制）** | **18.20** | **18.73** | **54.94** | **2.95×** | **49.8%** |
| **ONNX Runtime CPU（全线程）** | **16.66** | **17.81** | **60.02** | **3.23×** | **95.9%** |
| PyTorch GPU（RTX 3060 12 GB） | 5.59 | 6.86 | 178.90 | 9.62× | 12.5% |

![ONNX Edge Deployment Benchmark](results/figures/fig2_onnx_edge_deployment.png)

---

### 1.2 ORB vs SIFT vs XFeat（ONNX-CPU）正常与弱光定位对比

测试口径：在 TUM `fr1/xyz` 等间隔抽取 **120 组跨帧图像**（步长 5 帧），统一 **1000 特征预算**，执行双帧对称去畸变、深度反投影、**PnP-RANSAC** 与 **Huber 鲁棒非线性优化**；定位成功阈值为 `RANSAC 内点 ≥ 15` 且 `平移误差 < 5 cm`、`旋转误差 < 5°`。弱光工况采用软件模拟（`gamma=2.6, gain=0.22, noise_std=6.0`）。

| 工况 | 算法 | 提取 (ms) | 匹配 (ms) | PnP+Huber (ms) | 端到端 FPS | 平均 RANSAC 内点 | 定位成功率 | 平移 RMSE (cm) | 旋转 RMSE (°) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 正常光照 | ORB | 6.39 | 1.51 | 6.41 | 69.9 | 324.2 | 99.17% | 1.122 | 0.694 |
| 正常光照 | SIFT | 29.51 | 2.89 | 5.78 | 26.2 | 253.0 | 99.17% | 1.038 | 0.656 |
| 正常光照 | **XFeat (ONNX-CPU)** | **15.79** | **3.78** | **11.88** | **31.8** | **318.4** | **100.0%** | **1.132** | **0.694** |
| 模拟弱光 | ORB | 3.81 | 0.44 | 4.19 | 118.6 | 111.0 | 81.67% | 1.110 | 0.675 |
| 模拟弱光 | SIFT | 25.72 | 0.24 | 3.64 | 33.8 | 47.5 | 76.67% | 1.053 | 0.634 |
| 模拟弱光 | **XFeat (ONNX-CPU)** | **16.75** | **2.97** | **21.20** | **24.4** | **225.5** | **100.0%** | **1.264** | **0.745** |

![Benchmark Dashboard](results/figures/fig1_benchmark_comparison.png)

#### 弱光退化工况特征匹配可视化（绿线 = PnP-RANSAC 内点，红线 = 外点）
![Low-Light Matching Comparison](results/figures/fig3_lowlight_matching_visual.png)

---

### 1.3 工程排错记录：畸变建模不一致导致的 172 cm 累积漂移定位与修复

- **问题现象**：初期在无回环链式视觉里程计测试中，三类算法均出现约 `165–172 cm` 的异常单向累积漂移（单步平移误差 `2.3–2.4 cm`）。
- **根因定位**：参考帧深度反投影直接使用原始像素坐标（未去畸变），而 `solvePnPRansac` 对当前帧输入了 `TUM_FR1_DIST` 畸变系数，导致帧间产生系统性畸变偏置。
- **修复效果**：修正为双帧对称去畸变（原像素查深度、去畸变像素反投影 + 零畸变 PnP 与 Huber 非线性优化）后，单步平移 RMSE 降至 **`1.04–1.13 cm`**，无回环链式 ATE RMSE 降至 **`5.53 cm (ORB) / 5.96 cm (SIFT) / 6.97 cm (XFeat)`**。

![Chained Odometry Trajectory](results/figures/fig4_trajectory_and_errors.png)

---

## 2. 项目目录结构

```text
xfeat-edge-visual-localization/
├── src/
│   ├── tum_loader.py              # TUM RGB-D 时间戳同步、SE(3) 真值解析与弱光模拟
│   ├── xfeat_onnx_wrapper.py      # ONNX 算子重构封装 & 纯 NumPy/OpenCV 无 PyTorch 推理引擎
│   ├── export_and_bench_onnx.py   # ONNX Opset-17 导出、数值一致性验证与 CPU/GPU 压测
│   ├── localization_benchmark.py  # ORB / SIFT / XFeat 统一视觉定位与链式里程计评测
│   └── generate_report_plots.py   # 实测图表自动生成脚本
├── cpp_ros2_reference/
│   └── xfeat_ort_node.cpp         # C++17 / ONNX Runtime + ROS 2 边缘部署节点模板
├── weights/
│   └── xfeat_640x480.onnx         # 导出的 2.53 MB ONNX Opset-17 模型
└── results/
    ├── onnx_benchmark.json        # 推理加速与数值一致性原始记录
    ├── localization_benchmark.json# 120 帧对与链式轨迹原始评测数据
    └── figures/                   # 4 张实测可视化对比图
```

---

## 3. 快速复现

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 拉取官方 XFeat 源码（仅重新导出 ONNX 时需要；纯 ONNX Runtime 推理无需此步）
git clone --depth 1 https://github.com/verlab/accelerated_features.git third_party/accelerated_features

# 3. 下载 TUM rgbd_dataset_freiburg1_xyz 并解压至 data/rgbd_dataset_freiburg1_xyz/
# https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz

# 4. 运行 ONNX 导出与压测
python src/export_and_bench_onnx.py

# 5. 运行 ORB / SIFT / XFeat 定位基准与图表生成
python src/localization_benchmark.py
python src/generate_report_plots.py
```
