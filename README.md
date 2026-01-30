# 弱监督语义分割 (WSSS) 数据生成流水线

## 项目简介
本项目利用 ImageNet 预训练的 ResNet50 分类网络，结合 CAM (Class Activation Mapping) 和随机游走 (Random Walk) 算法，将 PASCAL VOC 2012 数据集从“类别标签”转化为“像素级语义分割 Mask”。

## 目录结构说明

### 📂 02_Data_Production (核心脚本)
* **`batch_process_semantic.py`**: **[Main]** 全自动生产脚本。
    * 功能：读取 VOC 图片 -> ResNet 推理 -> 映射 Top-5 类别到 VOC ID -> 生成语义 Mask。
    * 输出：`Data_Output/pseudo_labels_semantic/`
    * 速度：RTX 3050 Ti 约 55it/s。

### 📂 03_Visualization_Tools (可视化工具)
* **`check_semantic.py`**: **[Check]** 验货脚本。
    * 功能：给生成的 Mask 上色（猫=褐, 人=白, 车=灰），并与原图对比展示。

### 📂 01_Demos_and_Tests (实验草稿)
* `test2.py`: 单张图片的算法验证脚本（包含随机游走的核心数学实现）。

## 环境依赖
* Python 3.9
* PyTorch (GPU)
* OpenCV, NumPy, TQDM