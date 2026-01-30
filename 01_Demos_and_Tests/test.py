import torch
from torchvision import models, transforms
from torch.nn import functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image

# 1. 加载预训练模型 (ResNet50)
# ResNet50 是做 CAM 最经典的模型，因为它的结构天然适合
model = models.resnet50(pretrained=True)
model.eval()  # 开启评估模式

# 2. 注册 Hook (钩子) - 这是最关键的一步！
# 我们需要拿到 "layer4" (ResNet 最后一个卷积层) 的输出
features_blobs = []


def hook_feature(module, input, output):
    features_blobs.append(output.data.cpu().numpy())


# 将钩子挂载到 layer4 上
model.layer4.register_forward_hook(hook_feature)

# 3. 准备图片处理管道
# 标准的 ImageNet 预处理参数
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 读取图片
img_path = r"C:\Users\handsome\Desktop\picture\cat.jpg"  # 你的图片路径
original_img = Image.open(img_path).convert('RGB')
img_tensor = preprocess(original_img)
img_variable = img_tensor.unsqueeze(0)  # 增加 batch 维度

# 4. 前向传播
logit = model(img_variable)  # 这一步会触发我们的钩子
h_x = F.softmax(logit, dim=1).data.squeeze()
probs, idx = h_x.sort(0, True)

# 打印预测结果
print(f"预测类别 ID: {idx[0].item()}, 概率: {probs[0].item():.4f}")

# 5. 生成 CAM (核心算法)
# 获取最后一层全连接层 (fc) 的权重
params = list(model.parameters())
weight_softmax = np.squeeze(params[-2].data.cpu().numpy())  # ResNet最后是一个FC层，params[-2]是其权重


def returnCAM(feature_conv, weight_softmax, class_idx):
    # feature_conv: (1, 2048, 7, 7) -> 最后的特征图
    # weight_softmax: (1000, 2048) -> 全连接层权重
    b, nc, h, w = feature_conv.shape

    # 取出预测类别对应的权重向量
    cam = weight_softmax[class_idx].dot(feature_conv.reshape((nc, h * w)))

    # 重新 reshape 回 (7, 7)
    cam = cam.reshape(h, w)

    # 归一化处理 (把数值压缩到 0-255 之间方便画图)
    cam = cam - np.min(cam)
    cam_img = cam / np.max(cam)
    cam_img = np.uint8(255 * cam_img)

    # 把 (7, 7) 的热力图放大回 (224, 224)
    output_cam = cv2.resize(cam_img, (224, 224))
    return output_cam


# 生成热力图
CAMs = returnCAM(features_blobs[0], weight_softmax, [idx[0].item()])

# 6. 可视化叠加
# 读取原图并 resize 到 224x224
img = cv2.imread(img_path)
height, width, _ = img.shape
heatmap = cv2.applyColorMap(cv2.resize(CAMs, (width, height)), cv2.COLORMAP_JET)
result = heatmap * 0.3 + img * 0.5  # 调整叠加比例

cv2.imwrite('cam_result.jpg', result)
print("热力图已保存为 cam_result.jpg")

# 在 Notebook 中直接显示
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(original_img)
plt.title('Original')
plt.axis('off')

plt.subplot(1, 2, 2)
# 这步是为了让 plt 正确显示 cv2 的 BGR 格式
plt.imshow(cv2.cvtColor(result.astype('uint8'), cv2.COLOR_BGR2RGB))
plt.title(f'CAM (Class: {idx[0].item()})')
plt.axis('off')
plt.show()

# --- Step 2: 制作伪标签 (Pseudo Label Generation) ---

# 1. 定义阈值 (这些是经验值，可以调)
# 注意：CAMs 的范围目前是 0-255 (我们在 returnCAM 里转过 uint8 了)
max_val = np.max(CAMs)
fg_threshold = max_val * 0.50  # 大于 50% 亮度的算前景
bg_threshold = max_val * 0.20  # 小于 20% 亮度的算背景

# 2. 初始化 Mask (全白=255/忽略)
# 255 是 PyTorch CrossEntropyLoss 默认的 ignore_index
mask = np.ones_like(CAMs, dtype=np.uint8) * 255

# 3. 填色
mask[CAMs > fg_threshold] = 1   # 1 代表猫 (类别 ID)
mask[CAMs < bg_threshold] = 0   # 0 代表背景

# --- 可视化展示 ---
# 为了方便人眼观察，我们把 0(黑), 1(猫), 255(灰) 映射成可见颜色
# 0 -> 黑色 (背景)
# 1 -> 白色 (猫)
# 255 -> 灰色 (不确定区域)

viz_mask = np.zeros((224, 224, 3), dtype=np.uint8) + 128 # 默认灰色
viz_mask[mask == 0] = [0, 0, 0]       # 背景变黑
viz_mask[mask == 1] = [255, 255, 255] # 前景变白

plt.figure(figsize=(15, 5))

# 图1: 原始热力图
plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(result.astype('uint8'), cv2.COLOR_BGR2RGB))
plt.title('Step 1: Raw CAM')
plt.axis('off')

# 图2: 我们生成的伪标签 (Mask)
plt.subplot(1, 3, 2)
plt.imshow(viz_mask)
plt.title('Step 2: Generated Pseudo Mask\n(White=Cat, Black=BG, Grey=Ignore)')
plt.axis('off')

# 图3: Mask 叠在原图上 (检查准不准)
plt.subplot(1, 3, 3)
masked_img = original_img.resize((224, 224))
plt.imshow(masked_img)
plt.imshow(viz_mask, alpha=0.5) # 半透明叠加
plt.title('Overlay Check')
plt.axis('off')

plt.show()