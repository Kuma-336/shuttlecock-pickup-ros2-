#!/usr/bin/env python3
print(">>> SCRIPT STARTED")
# -*- coding: utf-8 -*-
"""
把 LabelMe 的两种羽毛球标注形态统一转换为 YOLOv8 数据：
1) 分割（seg）：需要 polygon 的 shuttlecock；写到 labels_seg/
2) 关键点（pose）：始终尝试写 head 关键点（取 circle 圆心），写到 labels_pose/
   - bbox：优先 polygon 外接矩形；否则使用 head/tail 两个圆的并集（带 margin）
   - 可见性 v：head_n 或“看不见球头场景” → v=1；可见 → v=2；缺失 → v=0

用法：
  python convert_labelme_to_yolov8_multi.py --src <labelme_dir> --dst yolov8_dataset
"""

import argparse
import json
import math
import os
import shutil
from pathlib import Path

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def circle_center_radius(points):
    # LabelMe circle: points[0]=center, points[1]=perimeter point
    (x0,y0),(x1,y1) = points
    r = math.hypot(x1-x0, y1-y0)
    return x0, y0, r

def aabb_from_poly(pts):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)

def aabb_union(a, b):
    if a is None: return b
    if b is None: return a
    return (min(a[0], b[0]),
            min(a[1], b[1]),
            max(a[2], b[2]),
            max(a[3], b[3]))

def aabb_from_circle(cx, cy, r):
    return (cx - r, cy - r, cx + r, cy + r)

def clamp01(x):  # 保底
    return max(0.0, min(1.0, x))

def normalize_xy(x, y, W, H):
    return x / W, y / H

def normalize_box(aabb, W, H, margin=1.15):
    xmin,ymin,xmax,ymax = aabb
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    w  = (xmax - xmin)
    h  = (ymax - ymin)
    w *= margin
    h *= margin
    # 防止 0 尺寸（极端情况）
    w = max(w, 1.0)
    h = max(h, 1.0)
    return clamp01(cx / W), clamp01(cy / H), clamp01(w / W), clamp01(h / H)

def visible_from_label(lbl: str, default_visible=2):
    # 以 _n 结尾视为不可见但估计（v=1）
    return 1 if lbl.endswith('_n') else default_visible

def convert_one(json_path: Path, dst_img_dir: Path, dst_seg_dir: Path, dst_pose_dir: Path,
                cls_id: int = 0, margin: float = 1.15):
    data = json.load(open(json_path, 'r', encoding='utf-8'))
    W, H = data['imageWidth'], data['imageHeight']
    shapes = data.get('shapes', [])

    # 读取图片并复制
    image_name = Path(data['imagePath']).name
    src_img_file = json_path.parent / image_name
    if src_img_file.exists():
        shutil.copy2(src_img_file, dst_img_dir / image_name)
    else:
        # 如果缺图但有 imageData，可选：先跳过复制；用户可用 labelme_json_to_dataset 还原
        pass

    # 收集元素
    shuttle_polys = []        # 所有 shuttlecock polygon
    head_circle = None        # (cx,cy,r,v)
    tail_circle = None        # (cx,cy,r,v)

    for shp in shapes:
        lbl = shp.get('label', '')
        st  = shp.get('shape_type', '')
        pts = shp.get('points', [])

        if lbl == 'shuttlecock' and st == 'polygon':
            shuttle_polys.append(pts)

        elif lbl.startswith('head') and st == 'circle':
            cx, cy, r = circle_center_radius(pts)
            v = visible_from_label(lbl, default_visible=2)
            head_circle = (cx, cy, r, v)

        elif lbl.startswith('shuttlecock_tail') and st == 'circle':
            cx, cy, r = circle_center_radius(pts)
            v = visible_from_label(lbl, default_visible=2)
            tail_circle = (cx, cy, r, v)

    # --------- 生成 bbox ----------
    aabb = None
    # 优先 polygon
    for poly in shuttle_polys:
        aabb = aabb_union(aabb, aabb_from_poly(poly))
    # 无 polygon 时，用圆并集
    if aabb is None:
        if head_circle:
            aabb = aabb_union(aabb, aabb_from_circle(head_circle[0], head_circle[1], head_circle[2]))
        if tail_circle:
            aabb = aabb_union(aabb, aabb_from_circle(tail_circle[0], tail_circle[1], tail_circle[2]))
    # 仍然没有（极端缺失），跳过
    if aabb is None:
        return  # 这张没法产生合规 bbox

    cx_n, cy_n, w_n, h_n = normalize_box(aabb, W, H, margin=margin)

    # --------- 写 pose 标签（框 + head 点） ----------
    # head 点（取圆心）
    if head_circle:
        hx_n, hy_n = normalize_xy(head_circle[0], head_circle[1], W, H)
        hv = head_circle[3]  # 2 可见；1 不可见但估计
    else:
        hx_n, hy_n, hv = 0.0, 0.0, 0  # 缺失

    pose_line = f"{cls_id} {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f} {hx_n:.6f} {hy_n:.6f} {hv:d}\n"
    (dst_pose_dir / (json_path.stem + '.txt')).write_text(pose_line, encoding='utf-8')

    # --------- 写 seg 标签（必须要有 polygon） ----------
    # YOLOv8-seg 一行：class x1 y1 x2 y2 ...  (坐标需归一化，且至少3点)
    if shuttle_polys:
        # 多个 polygon（理论多实例），这里逐个写成多行——若你的图片只含一个羽毛球，也可合并成一行
        seg_lines = []
        for poly in shuttle_polys:
            if len(poly) >= 3:
                coords = []
                for x, y in poly:
                    xn, yn = normalize_xy(x, y, W, H)
                    coords += [f"{clamp01(xn):.6f}", f"{clamp01(yn):.6f}"]
                seg_lines.append(f"{cls_id} " + " ".join(coords))
        if seg_lines:
            (dst_seg_dir / (json_path.stem + '.txt')).write_text("\n".join(seg_lines) + "\n", encoding='utf-8')
    # 若无 polygon：不写 seg 标签文件（训练分割时自动跳过该图）

def write_yaml(dst_root: Path):
    # 生成两个 dataset.yaml：seg.yaml + pose.yaml
    seg_yaml = f"""path: {dst_root.as_posix()}
train: images
val: images

# 注意：分割任务只会使用存在 labels_seg/<name>.txt 的图
# 若某张图没有 seg 标签文件，则在训练时会被跳过
nc: 1
names: ['shuttlecock']
"""
    pose_yaml = f"""path: {dst_root.as_posix()}
train: images
val: images

nc: 1
names: ['shuttlecock']

kpt_shape: [1,3]   # 1个关键点，每点(x,y,v) —— 这里仅输出 head
skeleton: []       # 如需画连线可填 [[0,0]] 占位；此处留空
"""
    (dst_root / 'seg.yaml').write_text(seg_yaml, encoding='utf-8')
    (dst_root / 'pose.yaml').write_text(pose_yaml, encoding='utf-8')

def main():
    print(">>> SCRIPT STARTED")
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', type=str, required=True, help='LabelMe JSON 所在目录')
    ap.add_argument('--dst', type=str, required=True, help='输出 YOLOv8 数据集目录')
    ap.add_argument('--margin', type=float, default=1.15, help='无多边形时，圆并集 bbox 的放大系数')
    ap.add_argument('--class-id', type=int, default=0, help='类别ID，默认0=shuttlecock')
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    img_dir  = dst / 'images'
    seg_dir  = dst / 'labels_seg'
    pose_dir = dst / 'labels_pose'

    ensure_dir(img_dir)
    ensure_dir(seg_dir)
    ensure_dir(pose_dir)

    print("="*60)
    print(f"开始转换 LabelMe → YOLOv8")
    print(f"源目录: {src}")
    print(f"目标目录: {dst}")
    print("="*60)

    json_files = sorted(src.glob('*.json'))
    n_all = len(json_files)
    n_ok  = 0
    if n_all == 0:
        print("[警告] 在源目录中没有找到任何 .json 文件！")

    for jp in json_files:
        try:
            convert_one(jp, img_dir, seg_dir, pose_dir, cls_id=args.class_id, margin=args.margin)
            print(f"[OK] 转换成功: {jp.name}")
            n_ok += 1
        except Exception as e:
            print(f"[FAIL] 跳过 {jp.name}: {e}")

    write_yaml(dst)

    print("="*60)
    print(f"完成：{n_ok}/{n_all} 个 JSON 转换")
    print(f"- 图片： {img_dir}")
    print(f"- 分割标签： {seg_dir}   （仅有 polygon 的图片才有）")
    print(f"- 关键点标签： {pose_dir}  （全部尽量生成 head 点）")
    print(f"- seg.yaml / pose.yaml 在： {dst}")
    print("="*60)

if __name__ == '__main__':
    main()