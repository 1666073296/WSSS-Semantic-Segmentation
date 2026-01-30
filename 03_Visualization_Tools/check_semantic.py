import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# ================= 配置区域 =================
# 1. 语义分割伪标签路径
mask_root = r"./pseudo_labels_semantic"
# 2. 原图路径 (用于对比)
img_root = r"C:\Users\handsome\Downloads\archive\VOC2012\JPEGImages"

# ================= PASCAL VOC 标准色盘 (RGB) =================
# 每个类别对应的颜色 [R, G, B]
VOC_COLORMAP = [
    [0, 0, 0],  # 0: Background (黑)
    [128, 0, 0],  # 1: Aeroplane (暗红)
    [0, 128, 0],  # 2: Bicycle (暗绿)
    [128, 128, 0],  # 3: Bird
    [0, 0, 128],  # 4: Boat
    [128, 0, 128],  # 5: Bottle
    [0, 128, 128],  # 6: Bus
    [128, 128, 128],  # 7: Car
    [64, 0, 0],  # 8: Cat (深褐)
    [192, 0, 0],  # 9: Chair
    [64, 128, 0],  # 10: Cow
    [192, 128, 0],  # 11: Diningtable
    [64, 0, 128],  # 12: Dog (深紫)
    [192, 0, 128],  # 13: Horse
    [64, 128, 128],  # 14: Motorbike
    [255, 255, 255],  # 15: Person (这里我改成白色方便看，原标准是[192, 128, 128])
    [0, 64, 0],  # 16: Pottedplant
    [128, 64, 0],  # 17: Sheep
    [0, 192, 0],  # 18: Sofa
    [128, 192, 0],  # 19: Train
    [0, 64, 128]  # 20: Tvmonitor
]

VOC_CLASSES = [
    'Background', 'Aeroplane', 'Bicycle', 'Bird', 'Boat', 'Bottle',
    'Bus', 'Car', 'Cat', 'Chair', 'Cow', 'Diningtable', 'Dog', 'Horse',
    'Motorbike', 'Person', 'Pottedplant', 'Sheep', 'Sofa', 'Train', 'Tvmonitor'
]


def visualize_semantic():
    # 获取生成的所有 mask
    if not os.path.exists(mask_root):
        print(f"错误：找不到文件夹 {mask_root}")
        return

    mask_files = os.listdir(mask_root)
    print(f"找到 {len(mask_files)} 张语义标签。随机抽取 5 张展示...")

    # 随机打乱看看不同结果，或者固定看前几张
    import random
    random.shuffle(mask_files)

    count = 0
    for mask_file in mask_files:
        if count >= 5: break  # 只看5张
        if not mask_file.endswith('.png'): continue

        file_id = mask_file.split('.')[0]
        mask_path = os.path.join(mask_root, mask_file)
        img_path = os.path.join(img_root, file_id + ".jpg")

        # 1. 读取 Mask (OpenCV读取会自动把单通道图读成灰度)
        mask = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), -1)
        if mask is None: continue

        # 看看这张图里有哪些类别
        unique_ids = np.unique(mask)
        # 过滤掉 0(背景) 和 255(忽略)
        detected_classes = [VOC_CLASSES[i] for i in unique_ids if i != 0 and i != 255]

        # 2. 上色
        h, w = mask.shape
        viz_img = np.zeros((h, w, 3), dtype=np.uint8)

        for i in range(len(VOC_COLORMAP)):
            viz_img[mask == i] = VOC_COLORMAP[i]

        # 255 (忽略区域) 标为淡灰色
        viz_img[mask == 255] = [200, 200, 200]

        # 3. 读取原图
        if os.path.exists(img_path):
            original = Image.open(img_path).convert('RGB')
            original = np.array(original)
        else:
            original = np.zeros_like(viz_img)

        # 4. 绘图
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(original)
        plt.title(f"ID: {file_id}")
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.imshow(viz_img)
        title_str = "Detected: " + ", ".join(detected_classes) if detected_classes else "Background only"
        plt.title(title_str)
        plt.axis('off')

        plt.tight_layout()
        plt.show()

        count += 1


if __name__ == '__main__':
    visualize_semantic()