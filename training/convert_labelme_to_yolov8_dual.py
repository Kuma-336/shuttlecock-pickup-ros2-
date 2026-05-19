# -*- coding: utf-8 -*-
"""
把 LabelMe 的两种羽毛球标注形态一次性转换成两份可直接训练的 YOLOv8 数据集：
1) 分割数据集：<dst>/yolov8_dataset_seg/{images,labels,seg.yaml}
   - 需要 'shuttlecock' polygon；每个实例一行：class x1 y1 ... xn yn（归一化）
2) 关键点数据集：<dst>/yolov8_dataset_pose/{images,labels,pose.yaml}
   - 只输出 head 关键点（取 circle 圆心），kpt_shape=[1,3]，skeleton=[]
   - bbox：优先 polygon 的外接矩形；否则用 head/tail 两圆并集 + margin

两种标注形态：
- 可见球头：head(circle) + shuttlecock(polygon)
- 不可见球头：head(circle，用于估计，v=1) + shuttlecock_tail(circle)，通常无 polygon

可见性约定：
- label 以 _n 结尾视为不可见但估计 → v=1；正常 → v=2；缺失 → v=0
python "D:\shuttlecock\convert_labelme_to_yolov8_dual.py" `
  --src "D:\shuttlecock\shuttle_byhand_new\shuttle_image" `
  --dst "D:\shuttlecock\shuttle_byhand_new\shuttle_image"
"""

import argparse, json, math, os, shutil
from pathlib import Path

def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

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
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))

def aabb_from_circle(cx, cy, r): return (cx-r, cy-r, cx+r, cy+r)

def norm_xy(x, y, W, H): return x / W, y / H
def clamp01(x): return max(0.0, min(1.0, x))

def norm_box(aabb, W, H, margin=1.15):
    xmin,ymin,xmax,ymax = aabb
    cx, cy = (xmin+xmax)/2.0, (ymin+ymax)/2.0
    w, h = (xmax-xmin), (ymax-ymin)
    w = max(1.0, w*margin); h = max(1.0, h*margin)
    return clamp01(cx/W), clamp01(cy/H), clamp01(w/W), clamp01(h/H)

def visible_from_label(lbl, default_visible=2):
    return 1 if str(lbl).endswith('_n') else default_visible

def convert_one(json_path: Path, seg_img: Path, seg_lbl: Path,
                pose_img: Path, pose_lbl: Path, cls_id=0, margin=1.15):

    data = json.load(open(json_path, 'r', encoding='utf-8'))
    W, H = data['imageWidth'], data['imageHeight']
    shapes = data.get('shapes', [])
    image_name = Path(data['imagePath']).name
    src_img = json_path.parent / image_name

    # 复制图片到两套数据集
    if src_img.exists():
        shutil.copy2(src_img, seg_img / image_name)
        shutil.copy2(src_img, pose_img / image_name)

    shuttle_polys = []
    head_circle = None  # (cx,cy,r,v)
    tail_circle = None  # (cx,cy,r,v)

    for shp in shapes:
        lbl = shp.get('label','')
        st  = shp.get('shape_type','')
        pts = shp.get('points',[])

        if lbl == 'shuttlecock' and st == 'polygon':
            shuttle_polys.append(pts)

        elif lbl.startswith('head') and st == 'circle':
            cx, cy, r = circle_center_radius(pts)
            head_circle = (cx, cy, r, visible_from_label(lbl, 2))

        elif lbl.startswith('shuttlecock_tail') and st == 'circle':
            cx, cy, r = circle_center_radius(pts)
            tail_circle = (cx, cy, r, visible_from_label(lbl, 2))

    # ---------- SEG 标签（polygon -> labels/*.txt） ----------
    if shuttle_polys:
        lines = []
        for poly in shuttle_polys:
            if len(poly) >= 3:
                coords = []
                for x, y in poly:
                    xn, yn = norm_xy(x, y, W, H)
                    coords += [f"{clamp01(xn):.6f}", f"{clamp01(yn):.6f}"]
                lines.append(f"{cls_id} " + " ".join(coords))
        if lines:
            (seg_lbl / f"{json_path.stem}.txt").write_text("\n".join(lines) + "\n", encoding='utf-8')

    # ---------- POSE 标签（bbox + head(x,y,v)） ----------
    # bbox：优先 polygon；否则 head/tail 两圆并集
    aabb = None
    for poly in shuttle_polys:
        aabb = aabb_union(aabb, aabb_from_poly(poly))
    if aabb is None:
        if head_circle: aabb = aabb_union(aabb, aabb_from_circle(head_circle[0], head_circle[1], head_circle[2]))
        if tail_circle: aabb = aabb_union(aabb, aabb_from_circle(tail_circle[0], tail_circle[1], tail_circle[2]))
    if aabb is None:
        return  # 无法构造 bbox，跳过

    cx_n, cy_n, w_n, h_n = norm_box(aabb, W, H, margin=margin)

    if head_circle:
        hx_n, hy_n = norm_xy(head_circle[0], head_circle[1], W, H)
        hv = head_circle[3]  # 2 可见；1 不可见但估计
    else:
        hx_n, hy_n, hv = 0.0, 0.0, 0

    pose_line = f"{cls_id} {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f} {hx_n:.6f} {hy_n:.6f} {hv:d}\n"
    (pose_lbl / f"{json_path.stem}.txt").write_text(pose_line, encoding='utf-8')

def write_yamls(dst_root: Path):
    seg_root  = dst_root / "yolov8_dataset_seg"
    pose_root = dst_root / "yolov8_dataset_pose"

    seg_yaml = f"""path: {seg_root.as_posix()}
train: images
val: images
nc: 1
names: ['shuttlecock']
"""
    pose_yaml = f"""path: {pose_root.as_posix()}
train: images
val: images
nc: 1
names: ['shuttlecock']
kpt_shape: [1,3]
skeleton: []
"""
    (seg_root / "seg.yaml").write_text(seg_yaml, encoding="utf-8")
    (pose_root / "pose.yaml").write_text(pose_yaml, encoding="utf-8")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', type=str, required=True, help='LabelMe JSON+图片所在目录')
    ap.add_argument('--dst', type=str, required=True, help='输出根目录（会生成两个子数据集）')
    ap.add_argument('--margin', type=float, default=1.15, help='无多边形时 bbox 放大系数')
    ap.add_argument('--class-id', type=int, default=0)
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    seg_root  = dst / "yolov8_dataset_seg"
    pose_root = dst / "yolov8_dataset_pose"

    seg_img,  seg_lbl  = seg_root / "images",  seg_root / "labels"
    pose_img, pose_lbl = pose_root / "images", pose_root / "labels"

    for d in [seg_img, seg_lbl, pose_img, pose_lbl]:
        ensure_dir(d)

    json_files = sorted(src.glob("*.json"))
    print("="*70)
    print("开始转换 LabelMe → YOLOv8（双数据集）")
    print("源目录 :", src)
    print("输出(seg): ", seg_root)
    print("输出(pose):", pose_root)
    print("JSON 数量:", len(json_files))
    print("="*70)

    n_ok = 0
    for jp in json_files:
        try:
            convert_one(jp, seg_img, seg_lbl, pose_img, pose_lbl,
                        cls_id=args.class_id, margin=args.margin)
            print(f"[OK] {jp.name}")
            n_ok += 1
        except Exception as e:
            print(f"[FAIL] {jp.name} -> {e}")

    write_yamls(dst)
    print("="*70)
    print(f"完成：{n_ok}/{len(json_files)} 个 JSON")
    print("seg.yaml :", seg_root / "seg.yaml")
    print("pose.yaml:", pose_root / "pose.yaml")
    print("="*70)

if __name__ == "__main__":
    main()
