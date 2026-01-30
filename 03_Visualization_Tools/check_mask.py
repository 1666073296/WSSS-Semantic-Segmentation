import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ================= 配置区域 =================
# 1. 你的伪标签路径 (PNG)
mask_path = r"/pseudo_labels/2007_000027.png"

# 2. 对应的原始图片路径 (JPG) - 用来对比
# 请去你的 Kaggle 解压目录里找到这张原图的路径，填在这里
# 比如: E:\Datasets\VOCdevkit\VOC2012\JPEGImages\2007_000027.jpg
image_path = r"C:\Users\handsome\Downloads\archive\VOC2012\JPEGImages\2007_000027.jpg"


# (如果暂时找不到原图，可以把上面这就行注释掉，只看 Mask)

# ================= 核心函数：解决中文路径读取问题 =================
def cv_imread(file_path):
    """能够读取中文路径的图片读取函数"""
    try:
        # np.fromfile 读取原始字节，cv2.imdecode 解码
        img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), -1)
        return img
    except Exception as e:
        print(f"读取失败: {file_path}")
        return None


# ================= 主逻辑 =================
def visualize():
    # 1. 读取 Mask
    print(f"正在读取 Mask: {mask_path}")
    mask = cv_imread(mask_path)

    if mask is None:
        print("错误：找不到 Mask 文件，请检查路径！")
        return

    # 打印一下 Mask 里的数值看看
    unique_values = np.unique(mask)
    print(f"Mask 中的像素值有: {unique_values}")
    # 预期结果应该是 [0, 1, 255] 或者 [0, 1]

    # 2. 上色 (把不可见的 1 变成可见的颜色)
    # 创建一个彩色的画布
    h, w = mask.shape
    viz_mask = np.zeros((h, w, 3), dtype=np.uint8)

    # 0 -> 黑色 (背景)
    viz_mask[mask == 0] = [0, 0, 0]
    # 1 -> 红色 (前景/物体) - 这样就显眼了！
    viz_mask[mask == 1] = [255, 0, 0]
    # 255 -> 白色 (忽略区域)
    viz_mask[mask == 255] = [255, 255, 255]

    # 3. 读取原图 (如果有)
    original_img = None
    if os.path.exists(image_path):
        original_img = cv_imread(image_path)
        if original_img is not None:
            # BGR 转 RGB 用于 matplotlib 显示
            original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

    # 4. 画图展示
    plt.figure(figsize=(12, 6))

    if original_img is not None:
        # 如果有原图，显示对比
        plt.subplot(1, 2, 1)
        plt.imshow(original_img)
        plt.title("Original Image")
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.imshow(viz_mask)
        plt.title("Generated Pseudo Label\n(Red=Object, White=Ignore, Black=BG)")
        plt.axis('off')
    else:
        # 如果没原图，只显示 Mask
        plt.imshow(viz_mask)
        plt.title("Generated Pseudo Label\n(Red=Object, White=Ignore, Black=BG)")
        plt.axis('off')

    plt.show()


if __name__ == '__main__':
    visualize()