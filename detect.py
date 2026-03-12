import cv2
import time
import math
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO


# =========================
# 1. 配置区
# =========================
MODEL_PATH = "bottle.pt"      # 你的 YOLO pt 模型路径
CONF_THRES = 0.4            # 置信度阈值
IMG_SIZE = 640              # YOLO 推理尺寸
USE_CENTER_DISTANCE = True  # True: 用框中心点测距；False: 用框内中位数深度测距（更稳）

# RealSense 分辨率和帧率
COLOR_WIDTH = 640
COLOR_HEIGHT = 480
DEPTH_WIDTH = 640
DEPTH_HEIGHT = 480
FPS = 30


# =========================
# 2. 工具函数
# =========================
def get_depth_at_pixel(depth_frame, x, y):
    """获取某像素点深度（米）"""
    h = depth_frame.get_height()
    w = depth_frame.get_width()
    if x < 0 or x >= w or y < 0 or y >= h:
        return 0.0
    return depth_frame.get_distance(x, y)


def get_robust_depth(depth_frame, x1, y1, x2, y2, sample_step=4):
    """
    在检测框内部采样，取中位数深度，通常比直接取中心点更稳。
    返回单位：米
    """
    xs = []
    ys = []

    # 缩小一点框，减少背景干扰
    box_w = x2 - x1
    box_h = y2 - y1
    shrink_x = int(box_w * 0.2)
    shrink_y = int(box_h * 0.2)

    sx1 = max(x1 + shrink_x, 0)
    sy1 = max(y1 + shrink_y, 0)
    sx2 = max(sx1 + 1, x2 - shrink_x)
    sy2 = max(sy1 + 1, y2 - shrink_y)

    distances = []
    for yy in range(sy1, sy2, sample_step):
        for xx in range(sx1, sx2, sample_step):
            d = depth_frame.get_distance(xx, yy)
            if 0.05 < d < 10.0:  # 过滤无效值
                distances.append(d)

    if len(distances) == 0:
        return 0.0

    return float(np.median(distances))


def deproject_to_3d(depth_intrinsics, x, y, depth_m):
    """
    把像素点 + 深度 转成相机坐标系下的 3D 点 (X, Y, Z)，单位米
    """
    point_3d = rs.rs2_deproject_pixel_to_point(depth_intrinsics, [x, y], depth_m)
    return point_3d  # [X, Y, Z]


def draw_box_and_info(img, box, cls_name, conf, dist_m, xyz=None):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.circle(img, (cx, cy), 4, (0, 0, 255), -1)

    label = f"{cls_name} {conf:.2f}"
    if dist_m > 0:
        label += f" | {dist_m:.3f} m"
    else:
        label += " | N/A"

    cv2.putText(
        img, label, (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
    )

    if xyz is not None:
        X, Y, Z = xyz
        xyz_text = f"X:{X:.3f} Y:{Y:.3f} Z:{Z:.3f}"
        cv2.putText(
            img, xyz_text, (x1, min(y2 + 20, img.shape[0] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1
        )


# =========================
# 3. 主程序
# =========================
def main():
    # 加载模型
    model = YOLO(MODEL_PATH)

    # 初始化 RealSense
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.z16, FPS)
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, FPS)

    profile = pipeline.start(config)

    # 深度对齐到彩色图
    align = rs.align(rs.stream.color)

    # 可选：获取 depth scale（这里只做调试时可用）
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    print(f"[INFO] RealSense depth scale: {depth_scale}")

    prev_time = time.time()

    try:
        while True:
            # 取帧
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)

            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if not depth_frame or not color_frame:
                continue

            # numpy 图像
            color_image = np.asanyarray(color_frame.get_data())

            # 获取内参，用于 3D 坐标反投影
            depth_intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics

            # YOLO 推理
            results = model.predict(
                source=color_image,
                imgsz=IMG_SIZE,
                conf=CONF_THRES,
                verbose=False
            )

            annotated = color_image.copy()

            if len(results) > 0:
                result = results[0]

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes_xyxy = result.boxes.xyxy.cpu().numpy().astype(int)
                    confs = result.boxes.conf.cpu().numpy()
                    clss = result.boxes.cls.cpu().numpy().astype(int)

                    for box, conf, cls_id in zip(boxes_xyxy, confs, clss):
                        x1, y1, x2, y2 = box.tolist()

                        # 限制边界
                        x1 = max(0, min(x1, color_image.shape[1] - 1))
                        y1 = max(0, min(y1, color_image.shape[0] - 1))
                        x2 = max(0, min(x2, color_image.shape[1] - 1))
                        y2 = max(0, min(y2, color_image.shape[0] - 1))

                        cx = (x1 + x2) // 2
                        cy = (y1 + y2) // 2

                        # 测距
                        if USE_CENTER_DISTANCE:
                            dist_m = get_depth_at_pixel(depth_frame, cx, cy)
                        else:
                            dist_m = get_robust_depth(depth_frame, x1, y1, x2, y2)

                        # 3D 坐标
                        xyz = None
                        if dist_m > 0:
                            xyz = deproject_to_3d(depth_intrinsics, cx, cy, dist_m)

                        # 类别名
                        if hasattr(model, "names") and cls_id in model.names:
                            cls_name = model.names[cls_id]
                        else:
                            cls_name = str(cls_id)

                        draw_box_and_info(
                            annotated,
                            (x1, y1, x2, y2),
                            cls_name,
                            float(conf),
                            dist_m,
                            xyz
                        )

            # 显示 FPS
            now = time.time()
            fps = 1.0 / (now - prev_time)
            prev_time = now

            cv2.putText(
                annotated,
                f"FPS: {fps:.2f}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.imshow("D435i YOLO Distance", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()