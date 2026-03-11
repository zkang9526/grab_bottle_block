from ultralytics import YOLO

def main():
    # 选择模型
    # 可选：
    # yolov8n.pt  最轻量，训练快
    # yolov8s.pt  稍大一点，效果通常更好
    model = YOLO("yolo11n.pt")

    # 开始训练
    results = model.train(
        data="data.yaml",     # 数据集配置文件
        epochs=300,           # 训练轮数
        imgsz=640,            # 输入尺寸
        batch=64,             # batch size
        device=0,             # 0 表示第1张GPU，没GPU可写 device="cpu"
        project="runs/train", # 结果保存目录
        name="exp",           # 本次训练名称
        pretrained=True,      # 使用预训练权重
        save=True,            # 保存权重
        verbose=True
    )

    print("训练完成")
    print(results)

if __name__ == "__main__":
    main()