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
voc_img_root =  r"C:\Users\handsome\Downloads\archive\VOC2012\JPEGImages"
# 为了不覆盖刚才的成果，我们新建一个文件夹
save_root = r"./pseudo_labels_semantic"

# ==================== 2. “翻译官”逻辑 (ImageNet -> VOC) ====================
# PASCAL VOC 2012 类别 ID 表
VOC_CLASSES = {
    1: 'Aeroplane', 2: 'Bicycle', 3: 'Bird', 4: 'Boat', 5: 'Bottle',
    6: 'Bus', 7: 'Car', 8: 'Cat', 9: 'Chair', 10: 'Cow',
    11: 'Diningtable', 12: 'Dog', 13: 'Horse', 14: 'Motorbike', 15: 'Person',
    16: 'Pottedplant', 17: 'Sheep', 18: 'Sofa', 19: 'Train', 20: 'Tvmonitor'
}


def imagenet_to_voc(imagenet_id):
    """
    一个简化的映射函数，将 ImageNet 1000类 映射到 VOC 20类。
    注意：这只是一个近似映射，用于教学和演示。
    """
    nid = imagenet_id

    # 1. Aeroplane (404: airliner, 895: warplane)
    if nid in [404, 895]: return 1
    # 2. Bicycle (444: bicycle, 671: mountain bike)
    if nid in [444, 671]: return 2
    # 3. Bird (ImageNet 10-24, 80-100 etc. 很多鸟类)
    if 7 <= nid <= 24 or 80 <= nid <= 100 or 127 <= nid <= 146: return 3
    # 4. Boat (472, 554, 625, 814, etc.)
    if nid in [472, 554, 625, 814, 484, 914]: return 4
    # 5. Bottle (440, 720, 737, 898, 899)
    if nid in [440, 720, 737, 898, 899]: return 5
    # 6. Bus (654, 779, 829)
    if nid in [654, 779, 829]: return 6
    # 7. Car (436, 511, 817, 407, 468, 609, 627, 656, 661, 751, 864, etc.)
    if nid in [436, 511, 817, 407, 468, 609, 627, 656, 661, 751, 864]: return 7
    # 8. Cat (281-285)
    if 281 <= nid <= 285: return 8
    # 9. Chair (423, 559, 765, 823)
    if nid in [423, 559, 765, 823]: return 9
    # 10. Cow (345-353)
    if 345 <= nid <= 353: return 10
    # 11. Diningtable (532, 820)
    if nid in [532, 820]: return 11
    # 12. Dog (151-268) - ImageNet里狗的种类超级多
    if 151 <= nid <= 268: return 12
    # 13. Horse (339, 340)
    if nid in [339, 340]: return 13
    # 14. Motorbike (670, 665)
    if nid in [670, 665]: return 14
    # 15. Person (981: ballplayer, 603: gymnast, 977: scuba diver, 459: groom)
    # ImageNet里没有通用的"人"，只有职业。这里只列举几个常见的。
    if nid in [981, 603, 977, 459, 587]: return 15
    # 16. Pottedplant (504, 738)
    if nid in [504, 738]: return 16
    # 17. Sheep (348, 349, 350)
    if nid in [348, 349, 350]: return 17
    # 18. Sofa (831)
    if nid in [831]: return 18
    # 19. Train (466, 547, 822)
    if nid in [466, 547, 822]: return 19
    # 20. Tvmonitor (508, 664, 782, 851)
    if nid in [508, 664, 782, 851]: return 20

    # 如果没匹配上，返回 None (当作背景或忽略)
    return None


# ==================== 3. 模型准备 (GPU) ====================
print("正在初始化 ResNet50 (语义分割版)...")
device = torch.device("cuda")
model = models.resnet50(pretrained=True)
model.to(device)
model.eval()

features_blobs = []


def hook_feature(module, input, output):
    features_blobs.append(output)


model.layer4.register_forward_hook(hook_feature)

params = list(model.parameters())
weight_softmax = params[-2].data

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# ==================== 4. 处理函数 (加入类别逻辑) ====================
def process_single_image(img_path, save_name):
    try:
        original_img = Image.open(img_path).convert('RGB')
    except:
        return

    img_tensor = preprocess(original_img).to(device)
    img_variable = img_tensor.unsqueeze(0)
    features_blobs.clear()

    with torch.no_grad():
        logit = model(img_variable)
        h_x = F.softmax(logit, dim=1).squeeze()
        probs, idx = h_x.sort(0, True)

        # --- 关键修改：寻找属于 VOC 类别的 Top-1 ---
        # 我们不只看第一名，我们看前5名里有没有属于 VOC 的
        # 如果 ResNet 觉得第一名是"网球"(VOC没有)，第二名是"人"(VOC有)，那我们取"人"

        target_imagenet_id = None
        target_voc_id = None

        for k in range(5):  # 检查 Top-5
            current_id = idx[k].item()
            voc_id = imagenet_to_voc(current_id)
            if voc_id is not None:
                target_imagenet_id = current_id
                target_voc_id = voc_id
                break

        # 如果前5名都不是 VOC 里的东西，这图可能就没法用了，或者我们就取 Top-1 强行生成(如果不怕错)
        # 这里为了演示质量，如果没有匹配到 VOC 类别，我们就跳过生成 Mask
        if target_voc_id is None:
            # 或者生成全黑图
            return

            # --- 生成 CAM (使用找到的 target_imagenet_id) ---
        feature_conv = features_blobs[0]
        b, nc, h, w = feature_conv.shape
        cam = torch.matmul(weight_softmax[target_imagenet_id], feature_conv.reshape(nc, h * w))
        cam = cam.reshape(h, w)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-7)

        # --- 随机游走 (同上) ---
        small_size = 64
        img_small = F.interpolate(img_variable, size=(small_size, small_size), mode='bilinear', align_corners=False)
        img_vec = img_small.squeeze().permute(1, 2, 0).reshape(-1, 3)
        dist_matrix = torch.cdist(img_vec.unsqueeze(0), img_vec.unsqueeze(0)).squeeze()
        affinity = torch.exp(-dist_matrix / (0.1 ** 2))
        affinity[dist_matrix >= 0.2] = 0
        d = affinity.sum(dim=1, keepdim=True)
        d[d == 0] = 1
        trans_matrix = affinity / d

        cam_small = F.interpolate(cam.unsqueeze(0).unsqueeze(0), size=(small_size, small_size), mode='bilinear',
                                  align_corners=False)
        cam_vec = cam_small.view(-1, 1)

        for _ in range(5):
            cam_vec = torch.mm(trans_matrix, cam_vec)
            cam_vec = (cam_vec - cam_vec.min()) / (cam_vec.max() - cam_vec.min() + 1e-7)

        refined_cam = cam_vec.view(1, 1, small_size, small_size)
        refined_cam = F.interpolate(refined_cam, size=(original_img.height, original_img.width), mode='bilinear',
                                    align_corners=False)
        refined_cam = refined_cam.squeeze()

        # --- 生成 Semantic Mask ---
        # 默认全白(255)
        final_mask = torch.ones_like(refined_cam, dtype=torch.uint8) * 255

        # 核心改变：前景像素值 = 对应的 VOC ID (比如猫就是8，狗就是12)
        # 而不是之前的 1
        final_mask[refined_cam > 0.35] = target_voc_id
        final_mask[refined_cam < 0.15] = 0

        mask_np = final_mask.cpu().numpy()
        cv2.imwrite(os.path.join(save_root, save_name + ".png"), mask_np)


# ==================== 5. 主循环 ====================
if __name__ == '__main__':
    if not os.path.exists(save_root):
        os.makedirs(save_root)

    img_list = glob.glob(os.path.join(voc_img_root, "*.jpg"))
    print(f"找到 {len(img_list)} 张图片，开始生成【语义分割】标签...")

    for img_path in tqdm(img_list):
        file_name = os.path.basename(img_path).split('.')[0]
        process_single_image(img_path, file_name)