import torch
from torchvision import models, transforms
from torch.nn import functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image

# ==================== 第一部分：生成原始 CAM (复制自 Step 1) ====================

# 1. 准备模型
print("正在加载模型...")
model = models.resnet50(pretrained=True)
model.eval()

# 注册钩子
features_blobs = []


def hook_feature(module, input, output):
    features_blobs.append(output.data.cpu().numpy())


model.layer4.register_forward_hook(hook_feature)

# 2. 读取图片 (请确保 test.jpg 在同级目录下)
img_path = r"/pseudo_labels/2007_000027.png"
try:
    original_img = Image.open(img_path).convert('RGB')
    print(f"成功读取图片: {img_path}")
except FileNotFoundError:
    print(f"错误：在目录下找不到 {img_path}，请检查文件名！")
    exit()

# 预处理
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
img_tensor = preprocess(original_img)
img_variable = img_tensor.unsqueeze(0)

# 3. 前向传播生成 CAM
logit = model(img_variable)
h_x = F.softmax(logit, dim=1).data.squeeze()
probs, idx = h_x.sort(0, True)

# 获取权重并计算 CAM
params = list(model.parameters())
weight_softmax = np.squeeze(params[-2].data.cpu().numpy())


def returnCAM(feature_conv, weight_softmax, class_idx):
    b, nc, h, w = feature_conv.shape
    cam = weight_softmax[class_idx].dot(feature_conv.reshape((nc, h * w)))
    cam = cam.reshape(h, w)
    cam = cam - np.min(cam)
    cam_img = cam / np.max(cam)
    cam_img = np.uint8(255 * cam_img)
    return cv2.resize(cam_img, (224, 224))


# 拿到原始 CAM
CAMs = returnCAM(features_blobs[0], weight_softmax, [idx[0].item()])
print("原始 CAM 生成完毕。")

# ==================== 第二部分：随机游走优化 (Step 3) ====================

# 准备 OpenCV 格式的图片用于计算矩阵
img_cv = cv2.imread(img_path)
img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
img_cv = cv2.resize(img_cv, (224, 224))  # 统一尺寸
h, w = img_cv.shape[:2]


# 1. 计算亲和度矩阵 (Affinity Matrix)
def get_affinity_matrix(img):
    # 缩小计算以防内存溢出
    small_h, small_w = 64, 64
    img_small = cv2.resize(img, (small_w, small_h))

    img_vec = img_small.reshape(-1, 3) / 255.0

    # 计算像素相似度 (欧氏距离)
    dist_matrix = np.linalg.norm(img_vec[:, None, :] - img_vec[None, :, :], axis=2)

    sigma = 0.1
    affinity = np.exp(-dist_matrix / (sigma ** 2))

    # 过滤掉不相关的像素
    mask = dist_matrix < 0.2
    affinity = affinity * mask

    # 归一化
    d = np.sum(affinity, axis=1)
    d[d == 0] = 1
    trans_matrix = affinity / d[:, None]

    return trans_matrix, small_h, small_w


print("正在计算亲和度矩阵并进行随机游走 (请稍等)...")
trans_matrix, sh, sw = get_affinity_matrix(img_cv)

# 2. 执行随机游走
cam_small = cv2.resize(CAMs, (sw, sh))
cam_vec = cam_small.reshape(-1, 1)

iterations = 10  # 迭代10次
for i in range(iterations):
    cam_vec = np.dot(trans_matrix, cam_vec)
    # 归一化
    cam_vec = (cam_vec - cam_vec.min()) / (cam_vec.max() - cam_vec.min() + 1e-5)

# 还原尺寸
refined_cam = cam_vec.reshape(sh, sw)
refined_cam = cv2.resize(refined_cam, (w, h))
refined_cam = np.uint8(255 * refined_cam)

print("处理完成！正在绘图...")

# ==================== 第三部分：画图对比 ====================

heatmap_old = cv2.applyColorMap(CAMs, cv2.COLORMAP_JET)
heatmap_new = cv2.applyColorMap(refined_cam, cv2.COLORMAP_JET)

# 叠加显示
result_old = heatmap_old * 0.3 + img_cv * 0.5
result_new = heatmap_new * 0.3 + img_cv * 0.5

plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(result_old.astype('uint8'), cv2.COLOR_BGR2RGB))
plt.title('Original CAM (Before)')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(result_new.astype('uint8'), cv2.COLOR_BGR2RGB))
plt.title('Refined with Random Walk (After)')
plt.axis('off')

plt.show()

# ==================== 第四部分：生成最终伪标签 (Final Pseudo Label) ====================

# 1. 再次阈值化 (这次我们对优化后的 Refined CAM 操作)
# 因为扩散后热力值分布变了，阈值通常可以设得宽松一点
refined_cam_norm = refined_cam / 255.0 # 归一化到 0-1

# 定义新的阈值
final_mask = np.ones_like(refined_cam_norm, dtype=np.uint8) * 255 # 默认全部忽略(灰色)

# 强确信区域 (前景)
final_mask[refined_cam_norm > 0.35] = 1 # 稍微降低阈值，因为热力扩散开了，平均亮度会降一点

# 强确信背景 (背景)
final_mask[refined_cam_norm < 0.15] = 0

# 2. 可视化最终产物
viz_final = np.zeros((h, w, 3), dtype=np.uint8) + 128 # 灰色底
viz_final[final_mask == 0] = [0, 0, 0]       # 背景黑
viz_final[final_mask == 1] = [255, 255, 255] # 前景白

plt.figure(figsize=(6, 6))
plt.imshow(viz_final)
plt.title('Final Training Data (Pseudo Mask)')
plt.axis('off')
plt.show()

# 3. 保存它！(这才是我们要的最终文件)
# 注意：保存 mask 通常是单通道 png，不要存成 jpg (有压缩噪点)
cv2.imwrite('cat_pseudo_label.png', final_mask)
print("最终伪标签已保存为 cat_pseudo_label.png，你可以用它来训练 DeepLab 了！")