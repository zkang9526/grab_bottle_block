import os
import random
import shutil
from pathlib import Path

def split_yolo_dataset(dataset_dir, train_ratio=0.8, seed=42, copy_files=True):
    """
    将 YOLO 数据集划分为 train / val

    参数：
        dataset_dir: 数据集根目录，里面包含 images 和 labels
        train_ratio: 训练集比例，默认 0.8
        seed: 随机种子，保证可复现
        copy_files: True 表示复制文件，False 表示移动文件
    """
    random.seed(seed)

    dataset_path = Path(dataset_dir)
    images_dir = dataset_path / "images"
    labels_dir = dataset_path / "labels"

    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError("dataset_dir 下必须同时存在 images 和 labels 文件夹")

    # 支持的图片后缀
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # 获取所有图片文件
    image_files = [f for f in images_dir.iterdir() if f.is_file() and f.suffix.lower() in img_exts]

    if not image_files:
        raise ValueError("images 文件夹中没有找到图片文件")

    # 只保留有对应 label 的图片
    valid_pairs = []
    missing_labels = []

    for img_path in image_files:
        label_path = labels_dir / (img_path.stem + ".txt")
        if label_path.exists():
            valid_pairs.append((img_path, label_path))
        else:
            missing_labels.append(img_path.name)

    if not valid_pairs:
        raise ValueError("没有找到成对的图片和标签文件")

    if missing_labels:
        print("以下图片没有对应标签，已跳过：")
        for name in missing_labels:
            print(" -", name)

    # 打乱数据
    random.shuffle(valid_pairs)

    train_count = int(len(valid_pairs) * train_ratio)
    train_pairs = valid_pairs[:train_count]
    val_pairs = valid_pairs[train_count:]

    # 创建目标目录
    target_dirs = [
        images_dir / "train",
        images_dir / "val",
        labels_dir / "train",
        labels_dir / "val",
    ]
    for d in target_dirs:
        d.mkdir(parents=True, exist_ok=True)

    # 复制或移动函数
    op = shutil.copy2 if copy_files else shutil.move

    def process_pairs(pairs, split_name):
        for img_path, label_path in pairs:
            dst_img = images_dir / split_name / img_path.name
            dst_label = labels_dir / split_name / label_path.name
            op(str(img_path), str(dst_img))
            op(str(label_path), str(dst_label))

    process_pairs(train_pairs, "train")
    process_pairs(val_pairs, "val")

    print(f"总样本数: {len(valid_pairs)}")
    print(f"训练集: {len(train_pairs)}")
    print(f"验证集: {len(val_pairs)}")
    print("划分完成！")


if __name__ == "__main__":
    # 把这里改成你的数据集路径
    dataset_dir = "block_datasets"

    # True = 复制原文件，False = 直接移动原文件
    split_yolo_dataset(dataset_dir, train_ratio=0.8, seed=42, copy_files=False)
