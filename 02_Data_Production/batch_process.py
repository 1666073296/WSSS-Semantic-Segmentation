import os
import glob
import torch
from torchvision import models, transforms
from torch.nn import functional as F
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

# ==================== 1. 配置区域 ====================
# 修改为你的实际路径
voc_img_root = r"C:\Users\handsome\Downloads\archive\VOC2012\JPEGImages"
save_root = r"./pseudo_labels"

# ==================== 2. 模型初始化 ====================
print("正在初始化 ResNet50 (GPU模式)...")
device = torch.device("cuda")  # 强制使用 CUDA
model = models.resnet50(pretrained=True)
model.to(device)
model.eval()

# 注册钩子
features_blobs = []


def hook_feature(module, input, output):
    features_blobs.append(output)  # 直接存 Tensor，不转 numpy


model.layer4.register_forward_hook(hook_feature)

# 获取权重 (转为 Tensor 放在 GPU 上)
params = list(model.parameters())
weight_softmax = params[-2].data  # (1000, 2048)

# 预处理
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# ==================== 3. 核心处理函数 (全GPU加速版) ====================
def process_single_image(img_path, save_name):
    try:
        original_img = Image.open(img_path).convert('RGB')
    except:
        return

    # 1. 预处理 -> GPU
    img_tensor = preprocess(original_img).to(device)
    img_variable = img_tensor.unsqueeze(0)

    features_blobs.clear()

    # 2. 前向传播
    with torch.no_grad():  # 关键：不计算梯度，节省显存和时间
        logit = model(img_variable)
        h_x = F.softmax(logit, dim=1).squeeze()
        probs, idx = h_x.sort(0, True)
        class_idx = idx[0]

        # 3. 生成 CAM (GPU Tensor 操作)
        feature_conv = features_blobs[0]  # (1, 2048, 7, 7)
        b, nc, h, w = feature_conv.shape

        # 矩阵乘法: (2048) * (2048, 49) -> (49)
        cam = torch.matmul(weight_softmax[class_idx], feature_conv.reshape(nc, h * w))
        cam = cam.reshape(h, w)

        # 归一化
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-7)

        # 4. 随机游走 (GPU 加速核心部分!)
        # 下采样图片用于计算矩阵 (64x64)
        small_size = 64
        img_small = F.interpolate(img_variable, size=(small_size, small_size), mode='bilinear', align_corners=False)
        img_vec = img_small.squeeze().permute(1, 2, 0).reshape(-1, 3)  # (N, 3)

        # 计算欧氏距离 (利用 PyTorch cdist 极速计算)
        # cdist 直接计算两个集合向量的距离，不用手动广播
        dist_matrix = torch.cdist(img_vec.unsqueeze(0), img_vec.unsqueeze(0)).squeeze()

        # 亲和度
        affinity = torch.exp(-dist_matrix / (0.1 ** 2))
        affinity[dist_matrix >= 0.2] = 0  # 稀疏化

        # 归一化矩阵
        d = affinity.sum(dim=1, keepdim=True)
        d[d == 0] = 1
        trans_matrix = affinity / d

        # 准备 CAM
        # CAM 从 7x7 插值到 64x64
        cam_small = F.interpolate(cam.unsqueeze(0).unsqueeze(0), size=(small_size, small_size), mode='bilinear',
                                  align_corners=False)
        cam_vec = cam_small.view(-1, 1)

        # 矩阵乘法迭代 (纯 GPU 运算)
        for _ in range(5):
            cam_vec = torch.mm(trans_matrix, cam_vec)
            cam_vec = (cam_vec - cam_vec.min()) / (cam_vec.max() - cam_vec.min() + 1e-7)

        # 恢复尺寸
        refined_cam = cam_vec.view(1, 1, small_size, small_size)
        refined_cam = F.interpolate(refined_cam, size=(original_img.height, original_img.width), mode='bilinear',
                                    align_corners=False)
        refined_cam = refined_cam.squeeze()

        # 5. 生成 Mask 并转回 CPU 保存
        final_mask = torch.ones_like(refined_cam, dtype=torch.uint8) * 255
        final_mask[refined_cam > 0.35] = 1
        final_mask[refined_cam < 0.15] = 0

        # 转为 numpy 保存
        mask_np = final_mask.cpu().numpy()
        cv2.imwrite(os.path.join(save_root, save_name + ".png"), mask_np)


# ==================== 4. 主循环 ====================
if __name__ == '__main__':
    if not os.path.exists(save_root):
        os.makedirs(save_root)

    img_list = glob.glob(os.path.join(voc_img_root, "*.jpg"))
    print(f"找到 {len(img_list)} 张图片，GPU 加速引擎启动！")

    # 全量运行
    for img_path in tqdm(img_list):
        file_name = os.path.basename(img_path).split('.')[0]
        process_single_image(img_path, file_name)