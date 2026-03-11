import os
import cv2
import albumentations as A
from tqdm import tqdm

# -------------------------- 配置参数 --------------------------
# 原始数据集路径
IMAGE_DIR = "block_datasets/images/val"   # 图片文件夹
LABEL_DIR = "block_datasets/labels/val"   # 标签文件夹

# 增强后数据集保存路径
AUG_IMAGE_DIR = "block_datasets/images/val"
AUG_LABEL_DIR = "block_datasets/labels/val"

# 数据增强策略（兼容新版 albumentations）
transform = A.Compose(
    [
        A.HorizontalFlip(p=0.5),                 # 水平翻转
        A.RandomBrightnessContrast(p=0.2),      # 随机亮度对比度
        A.Rotate(limit=15, p=0.5),              # ±15度旋转
        A.RandomResizedCrop(
            size=(640, 640),                    # 新版写法：必须用 size
            scale=(0.8, 1.0),
            ratio=(0.75, 1.33),
            p=0.5
        ),                                      # 随机裁剪缩放
    ],
    bbox_params=A.BboxParams(
        format='yolo',
        label_fields=['class_labels'],
        min_visibility=0.1,
        clip=True
    )
)

# 每张原图生成多少张增强图
NUM_AUG_PER_IMAGE = 10
# -------------------------------------------------------------

# 创建输出目录
os.makedirs(AUG_IMAGE_DIR, exist_ok=True)
os.makedirs(AUG_LABEL_DIR, exist_ok=True)

# 获取所有图片文件
image_files = [
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
]

for img_file in tqdm(image_files, desc="Processing images"):
    # 1. 读取图像
    img_path = os.path.join(IMAGE_DIR, img_file)
    image = cv2.imread(img_path)
    if image is None:
        print(f"Warning: 无法读取图片，跳过 {img_path}")
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 2. 读取对应的标签
    label_file = os.path.splitext(img_file)[0] + ".txt"
    label_path = os.path.join(LABEL_DIR, label_file)
    if not os.path.exists(label_path):
        print(f"Warning: 标签不存在，跳过 {label_path}")
        continue

    bboxes = []
    class_labels = []

    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) != 5:
                print(f"Warning: 标签格式错误，跳过一行 -> {label_path}: {line}")
                continue

            try:
                cls_id = int(float(parts[0]))
                x, y, w_bbox, h_bbox = map(float, parts[1:5])
            except ValueError:
                print(f"Warning: 标签解析失败，跳过一行 -> {label_path}: {line}")
                continue

            bboxes.append([x, y, w_bbox, h_bbox])
            class_labels.append(cls_id)

    if not bboxes:
        print(f"Warning: 没有有效标签，跳过 {label_path}")
        continue

    # 3. 生成增强图像和标签
    for i in range(NUM_AUG_PER_IMAGE):
        try:
            augmented = transform(
                image=image,
                bboxes=bboxes,
                class_labels=class_labels
            )
        except Exception as e:
            print(f"Warning: 增强失败，跳过 {img_file} 第 {i} 次: {e}")
            continue

        aug_image = augmented['image']
        aug_bboxes = augmented['bboxes']
        aug_class_labels = augmented['class_labels']

        # 过滤掉无效框
        valid_bboxes = []
        valid_classes = []

        for bbox, cls in zip(aug_bboxes, aug_class_labels):
            x, y, w_b, h_b = bbox
            if 0 <= x <= 1 and 0 <= y <= 1 and 0 < w_b <= 1 and 0 < h_b <= 1:
                valid_bboxes.append(bbox)
                valid_classes.append(cls)

        if not valid_bboxes:
            continue  # 如果所有框都无效，跳过这张增强图

        # 4. 保存增强后的图像
        aug_img_name = f"{os.path.splitext(img_file)[0]}_aug_{i}.jpg"
        aug_img_path = os.path.join(AUG_IMAGE_DIR, aug_img_name)
        cv2.imwrite(aug_img_path, cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR))

        # 5. 保存对应的标签
        aug_label_name = f"{os.path.splitext(label_file)[0]}_aug_{i}.txt"
        aug_label_path = os.path.join(AUG_LABEL_DIR, aug_label_name)
        with open(aug_label_path, 'w', encoding='utf-8') as f:
            for cls, bbox in zip(valid_classes, valid_bboxes):
                x, y, w_b, h_b = bbox
                f.write(f"{cls} {x:.6f} {y:.6f} {w_b:.6f} {h_b:.6f}\n")

print("数据增强完成！")