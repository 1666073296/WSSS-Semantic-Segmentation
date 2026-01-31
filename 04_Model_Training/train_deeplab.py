import os

os.environ["http_proxy"] = "http://127.0.0.1:7890"
os.environ["https_proxy"] = "http://127.0.0.1:7890"

import cv2
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
import segmentation_models_pytorch as smp
import albumentations as albu
from tqdm import tqdm

# ==================== 1. 核心配置区 ====================
# 请确认这个路径是你电脑上存 PASCAL VOC 原图(.jpg)的真实路径
IMAGES_DIR = r"C:\Users\handsome\Downloads\archive\VOC2012\JPEGImages"

# Mask 路径 (我们刚才生成的语义标签文件夹)
MASKS_DIR = r"../Data_Output/pseudo_labels_semantic"

# 模型保存路径
SAVE_DIR = r"./models"
if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)

# 显存优化策略：
# RTX 3050Ti (4GB) 显存较紧缺，建议 BatchSize=2 或 4。
# 如果报错 "CUDA out of memory"，请把这里改成 2。
BATCH_SIZE = 4
LR = 0.0001
EPOCHS = 10
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# PASCAL VOC 的 21 个类别
CLASSES = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
           'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse',
           'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']


# ==================== 2. 自定义数据集读取器 ====================
class VOCDataset(Dataset):
    def __init__(self, images_dir, masks_dir, classes=None, augmentation=None, preprocessing=None):
        self.ids = os.listdir(masks_dir)  # 以生成的 Mask 文件名为准
        # 预先生成路径列表
        self.images_fps = [os.path.join(images_dir, image_id.replace('.png', '.jpg')) for image_id in self.ids]
        self.masks_fps = [os.path.join(masks_dir, image_id) for image_id in self.ids]

        # 转换类别名称为索引值 (虽然这里暂未用到 filter，但保留结构)
        self.class_values = [CLASSES.index(cls.lower()) for cls in classes]
        self.augmentation = augmentation
        self.preprocessing = preprocessing

    def __getitem__(self, i):
        # 1. 读取图片 (RGB)
        image = cv2.imread(self.images_fps[i])
        if image is None:
            # 如果读不到图，打印报错并随机返回一张纯黑图防止崩溃（增强鲁棒性）
            print(f"❌ 读取失败: {self.images_fps[i]}")
            image = np.zeros((320, 320, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 2. 读取 Mask (灰度模式)
        mask = cv2.imread(self.masks_fps[i], 0)
        if mask is None:
            mask = np.zeros((320, 320), dtype=np.uint8)

        # 3. 应用增强 (Augmentation)
        if self.augmentation:
            sample = self.augmentation(image=image, mask=mask)
            image, mask = sample['image'], sample['mask']

        # 4. 应用预处理 (Preprocessing) - 归一化等
        if self.preprocessing:
            sample = self.preprocessing(image=image, mask=mask)
            image, mask = sample['image'], sample['mask']

        # ★★★ 核心修复点 ★★★
        # 此时 image 和 mask 都是 NumPy 数组。
        # 我们必须手动把它们转换成 Tensor，才能调用 .long() 或送入模型。
        # float() 是因为输入图片需要是浮点数，long() 是因为 CrossEntropy 需要整数标签。
        return torch.from_numpy(image).float(), torch.from_numpy(mask).long()

    def __len__(self):
        return len(self.ids)


# ==================== 3. 增强与预处理工具 ====================
def get_training_augmentation():
    train_transform = [
        albu.HorizontalFlip(p=0.5),
        albu.ShiftScaleRotate(scale_limit=0.1, rotate_limit=10, shift_limit=0.1, p=0.5, border_mode=0),
        # 移除了 always_apply=True，因为 p=1 是一样的效果，且新版库不再支持前者
        albu.PadIfNeeded(min_height=320, min_width=320, p=1, border_mode=0),
        albu.RandomCrop(height=320, width=320, p=1),
    ]
    return albu.Compose(train_transform)


def get_preprocessing(preprocessing_fn):
    # 封装预处理函数，处理 Lambda 参数兼容性问题
    _transform = [
        albu.Lambda(image=lambda x, **kwargs: preprocessing_fn(x)),
        albu.Lambda(image=lambda x, **kwargs: x.transpose(2, 0, 1).astype('float32')),
    ]
    return albu.Compose(_transform)


# ==================== 4. 主训练流程 ====================
if __name__ == '__main__':
    # 显存清理，防止之前的碎片占用
    torch.cuda.empty_cache()

    print(f"🚀 开始准备训练，设备: {DEVICE}")

    # --- 1. 搭建模型 ---
    model = smp.DeepLabV3Plus(
        encoder_name="resnet34",  # 3050Ti 推荐用 resnet34 或 resnet18
        encoder_weights="imagenet",  # 加载预训练权重，收敛更快
        in_channels=3,
        classes=21  # VOC 21类
    )

    # 锁定模型到设备
    model.to(DEVICE)

    # 获取对应骨干网络的预处理函数
    preprocessing_fn = smp.encoders.get_preprocessing_fn("resnet34", "imagenet")

    # --- 2. 准备数据 ---
    full_dataset = VOCDataset(
        IMAGES_DIR, MASKS_DIR,
        classes=CLASSES,
        augmentation=get_training_augmentation(),
        preprocessing=get_preprocessing(preprocessing_fn)
    )

    # 划分数据集：90% 训练，10% 验证
    # 如果数据量很大，这个验证集会很大，这里仅作演示
    train_size = int(0.9 * len(full_dataset))
    valid_size = len(full_dataset) - train_size
    train_dataset, valid_dataset = torch.utils.data.random_split(full_dataset, [train_size, valid_size])

    print(f"📂 数据加载完成: 训练集 {len(train_dataset)} 张, 验证集 {len(valid_dataset)} 张")

    # pin_memory=True 可以加速数据从 CPU 内存到 GPU 显存的传输
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)

    # --- 3. 优化器与损失 ---
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # 学习率调整策略 (可选，这里加上可以让后期训练更稳)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    # --- 4. 训练循环 ---
    print(f"⚡ 开始 {EPOCHS} 个 Epoch 的训练...")
    best_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0

        # 进度条
        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

        for image, mask in loop:
            image = image.to(DEVICE)
            mask = mask.to(DEVICE)

            optimizer.zero_grad()

            # 前向传播
            logits = model(image)

            # 计算损失
            loss = loss_fn(logits, mask)

            # 反向传播
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            # 更新进度条显示的 Loss
            loop.set_postfix(loss=loss.item())

        # 每个 Epoch 结束后更新学习率
        scheduler.step()

        # 平均 Loss
        avg_train_loss = train_loss / len(train_loader)
        print(f"   Epoch {epoch + 1} Average Loss: {avg_train_loss:.4f}")

        # 保存最优模型
        if avg_train_loss < best_loss:
            best_loss = avg_train_loss
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, 'best_model.pth'))
            print(f"   💾 Loss 降低，模型已保存到 {SAVE_DIR}/best_model.pth")

        # 也可以每隔几轮保存一个 checkpoint
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, f'checkpoint_epoch_{epoch + 1}.pth'))

    print("\n🎉 训练全部完成！")