import os
import shutil
import random
from pathlib import Path

# ====== 改这里：你的数据集根目录 ======
DATASET_ROOT = r"D:/shuttlecock/shuttle_byhand_new/shuttle_image/yolov8_dataset"
# 切分比例
TRAIN_RATIO = 0.8
SEED = 42
# 训练参数
IMG_SIZE = 640
EPOCHS = 100
BATCH = 16
MODEL = "yolov8n-seg.pt"   # 可换 yolov8s-seg.pt 等

# ======================================================
# 工具函数
# ======================================================
def find_image_file(img_dir: Path, stem: str):
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
        f = img_dir / f"{stem}{ext}"
        if f.exists():
            return f
    return None

def safe_clear_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)

def main():
    root = Path(DATASET_ROOT)
    img_dir = root / "images"
    seg_dir = root / "labels_seg"

    assert img_dir.exists(), f"images 目录不存在: {img_dir}"
    assert seg_dir.exists(), f"labels_seg 目录不存在: {seg_dir}"

    # 只挑选有 seg 标签的样本
    label_files = sorted(seg_dir.glob("*.txt"))
    pairs = []
    for lf in label_files:
        stem = lf.stem
        imgf = find_image_file(img_dir, stem)
        if imgf is not None:
            pairs.append((imgf, lf))

    if not pairs:
        raise RuntimeError("没有找到任何带 seg 标签的样本（labels_seg/*.txt 对应不到 images/*）")

    # 随机切分
    random.seed(SEED)
    random.shuffle(pairs)
    n_train = int(len(pairs) * TRAIN_RATIO)
    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:]

    # 目标目录
    images_train = root / "images_split" / "train"
    images_val   = root / "images_split" / "val"
    labels_train = root / "labels_split" / "train"
    labels_val   = root / "labels_split" / "val"

    for p in [images_train, images_val, labels_train, labels_val]:
        safe_clear_dir(p)

    # 拷贝文件
    def copy_pairs(pairs, img_dst, lbl_dst):
        for imgf, lblf in pairs:
            shutil.copy2(imgf, img_dst / imgf.name)
            shutil.copy2(lblf, lbl_dst / lblf.name)

    copy_pairs(train_pairs, images_train, labels_train)
    copy_pairs(val_pairs,   images_val,   labels_val)

    print(f"[INFO] 样本数：{len(pairs)}，训练集：{len(train_pairs)}，验证集：{len(val_pairs)}")
    print(f"[INFO] 训练图片目录：{images_train}")
    print(f"[INFO] 验证图片目录：{images_val}")

    # 生成 seg_split.yaml
    seg_yaml = f"""# Auto-generated for YOLOv8 segment training
path: {root.as_posix()}
train: images_split/train
val: images_split/val

# 单类：shuttlecock
nc: 1
names: ["shuttlecock"]
"""
    yaml_path = root / "seg_split.yaml"
    yaml_path.write_text(seg_yaml, encoding="utf-8")
    print(f"[INFO] 写入 data 配置：{yaml_path}")

    # 启动训练
    try:
        import torch
        device = 0 if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"

    from ultralytics import YOLO
    print(f"[INFO] 启动训练：model={MODEL}, imgsz={IMG_SIZE}, epochs={EPOCHS}, batch={BATCH}, device={device}")
    model = YOLO(MODEL)
    model.train(
        data=str(yaml_path),
        imgsz=IMG_SIZE,
        epochs=EPOCHS,
        batch=BATCH,
        device=device,
        workers=0  # Windows 常见多进程报错，设 0 更稳
    )
    print("[INFO] 训练完成！默认输出在 runs/segment/train*/")

if __name__ == "__main__":
    main()
