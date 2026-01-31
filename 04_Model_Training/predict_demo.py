import os
import torch
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
import albumentations as albu  # ✅ 新增引用

# ================= 配置区 =================
MODEL_PATH = r"./models/best_model.pth"
TEST_IMAGE_PATH = r"test_cat.jpg"  # 这里换成你的新图片
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# PASCAL VOC 颜色表
VOC_COLORMAP = [
    [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128], [128, 0, 128],
    [0, 128, 128], [128, 128, 128], [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],
    [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128], [0, 64, 0], [128, 64, 0],
    [0, 192, 0], [128, 192, 0], [0, 64, 128]
]
CLASSES = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
           'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse',
           'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']


def visualize_result(image, pred_mask):
    """把预测结果画出来"""
    h, w = pred_mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    unique_classes = np.unique(pred_mask)
    detected = [CLASSES[i] for i in unique_classes if i != 0]
    print(f"🧐 模型在图中发现了: {detected}")

    for cls_index in unique_classes:
        color_mask[pred_mask == cls_index] = VOC_COLORMAP[cls_index]

    # 混合显示
    overlay = cv2.addWeighted(image, 0.6, color_mask, 0.4, 0)

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.title(f"Original (Detected: {detected})")
    plt.imshow(image)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("Prediction")
    plt.imshow(overlay)
    plt.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    # 1. 加载模型
    print("⏳ 正在加载模型...")
    model = smp.DeepLabV3Plus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=21)

    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH))
        print("✅ 权重加载成功！")
    else:
        print(f"❌ 找不到模型: {MODEL_PATH}")
        exit()

    model.to(DEVICE)
    model.eval()

    # 2. 读取图片
    if not os.path.exists(TEST_IMAGE_PATH):
        print(f"❌ 找不到图片: {TEST_IMAGE_PATH}")
        exit()

    image = cv2.imread(TEST_IMAGE_PATH)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # ---------------------------------------------------------
    # 🔥 核心修复：自动补边 (Padding)
    # 让长宽变成 32 的倍数，比如 183 -> 192, 275 -> 288
    # ---------------------------------------------------------
    padder = albu.PadIfNeeded(min_height=None, min_width=None, pad_height_divisor=32, pad_width_divisor=32,
                              border_mode=0)
    padded_image = padder(image=image)['image']

    print(f"📏 原图尺寸: {image.shape[:2]} -> 补边后: {padded_image.shape[:2]}")

    # 3. 预处理
    preprocessing_fn = smp.encoders.get_preprocessing_fn("resnet34", "imagenet")
    input_tensor = preprocessing_fn(padded_image)
    input_tensor = input_tensor.transpose(2, 0, 1).astype('float32')
    x_tensor = torch.from_numpy(input_tensor).to(DEVICE).unsqueeze(0)

    # 4. 预测
    with torch.no_grad():
        pr_mask = model(x_tensor)
        pr_mask = pr_mask.argmax(dim=1).squeeze().cpu().numpy()

    # 5. 可视化 (直接显示补边后的图，这样Mask才能对齐)
    visualize_result(padded_image, pr_mask)