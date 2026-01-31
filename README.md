# 弱监督语义分割 (WSSS) 全流程实战
> **From Weak Labels to Fully Supervised Model**

## 📖 项目简介
本项目实现了一个完整的弱监督语义分割流水线。
1.  **数据生成**：利用 ImageNet 预训练的 ResNet50 分类网络，结合 CAM (类激活映射) 和随机游走 (Random Walk) 算法，将 PASCAL VOC 2012 的图像级标签转化为像素级语义分割 Mask。
2.  **模型训练**：使用生成的伪标签 (Pseudo Labels) 训练 **DeepLabV3+** 模型。
3.  **推理测试**：实现了任意尺寸图片的自动补边推理与可视化。

## 📂 目录结构说明

### 📂 01_Demos_and_Tests (原理验证)
* `test2.py`: 单张图片的算法验证脚本（包含随机游走的核心数学实现）。
* `cam_result.jpg`: 阶段性热力图输出。

### 📂 02_Data_Production (数据生产)
* **`batch_process_semantic.py`**: **[核心生成器]**
    * **功能**：读取 VOC 图片 -> ResNet 推理 -> 映射 Top-5 类别 -> 生成语义分割 Mask。
    * **输出**：`Data_Output/pseudo_labels_semantic/` (直接用于后续训练)。
    * **性能**：RTX 3050 Ti 下约为 55it/s。

### 📂 03_Visualization_Tools (工具箱)
* **`check_semantic.py`**: **[验货工具]**
    * **功能**：给生成的 Mask 上色（如：猫=红, 车=绿），并与原图叠加展示，用于检查数据集质量。
* **`utils_format_convert.py`**: (可选) 批量图片格式转换与 XML 同步重命名脚本。

### 📂 04_Model_Training (模型训练与推理) ✨NEW
* **`train_deeplab.py`**: **[训练脚本]**
    * **模型**：DeepLabV3+ (ResNet34 Backbone)。
    * **配置**：适配 RTX 3050 Ti (4GB)，采用 320x320 随机裁剪训练，BatchSize=4。
    * **特性**：集成 Albumentations 数据增强，自动忽略 255 边缘像素。
* **`predict_demo.py`**: **[推理脚本]**
    * **功能**：加载 `best_model.pth`，对任意网络图片进行分割预测。
    * **特性**：包含自动 Padding 机制，解决尺寸不匹配 (RuntimeError) 问题。
* **`models/`**: 存放训练好的权重文件 (`best_model.pth`)。

---

## 🚀 快速开始 (Quick Start)

### 第一步：生成数据
运行数据生产脚本，批量生成伪标签：
```bash
python 02_Data_Production/batch_process_semantic.py
```
### 第二步：训练模型
使用生成的 Mask 训练 DeepLabV3+：
```bash
# 建议在脚本中确认 IMAGES_DIR 和 MASKS_DIR 路径
python 04_Model_Training/train_deeplab.py
```
 * **训练耗时参考**：10 Epochs 约 1.5 小时 (RTX 3050 Ti)
### 第三步：模型推理
找一张图片测试模型效果：
```bash
python 04_Model_Training/predict_demo.py
```
## 🛠️ 环境依赖 (Requirements)
* **Python 3.9+** 

* **PyTorch (GPU版本)**

* **OpenCV, NumPy, Matplotlib**

* **Segmentation Models Pytorch (SMP)**

* **Albumentations**

安装命令：
```bash
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)
pip install segmentation-models-pytorch albumentations opencv-python matplotlib tqdm
```

