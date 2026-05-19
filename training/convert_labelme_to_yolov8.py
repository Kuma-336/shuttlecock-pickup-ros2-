import json
import os
from pathlib import Path

# 设定源文件夹和目标文件夹
src_dir = Path("D:/AI/ultralytics-8.3.159/datasets/shuttle_byhand/shuttle_img")        # LabelMe 标注文件夹
dst_dir = Path("D:/AI/ultralytics-8.3.159/datasets/yolov8_output")      # 输出 YOLOv8 格式文件夹
image_width, image_height = 640, 640                                    # 所有图像的大小一致

# 创建目标文件夹（如果不存在的话）
dst_dir.mkdir(parents=True, exist_ok=True)

def is_point_in_rectangle(point, rect_points):
    """判断点是否在矩形内"""
    px, py = point
    (x1, y1), (x2, y2) = rect_points
    # 确保 x1 <= x2 和 y1 <= y2
    x_min, x_max = min(x1, x2), max(x1, x2)
    y_min, y_max = min(y1, y2), max(y1, y2)
    return x_min <= px <= x_max and y_min <= py <= y_max

def convert_to_yolov8pose(json_file: Path, output_dir: Path):
    """将单个 LabelMe JSON 转为 YOLOv8-Pose 标签（含 x,y,v）"""
    data = json.loads(json_file.read_text(encoding='utf-8'))
    image_path = data.get('imagePath', json_file.stem + '.jpg')
    
    # 使用实际图像尺寸
    image_width = data.get('imageWidth', 640)
    image_height = data.get('imageHeight', 640)
    
    # 获取所有 shuttle 对象
    shuttles = [shape for shape in data['shapes'] if shape['label'] == 'shuttle']
    
    # 获取所有头部和尾部点
    heads = [shape for shape in data['shapes'] if shape['label'] in ['head', 'head_n']]
    backs = [shape for shape in data['shapes'] if shape['label'] in ['back', 'back_n']]
    
    annotations = []
    
    # 处理每个 shuttle
    for shuttle in shuttles:
        shuttle_points = shuttle['points']
        
        # 找到在这个 shuttle 内的 head 和 back
        shuttle_head = None
        shuttle_back = None
        
        for head in heads:
            head_point = head['points'][0]
            if is_point_in_rectangle(head_point, shuttle_points):
                shuttle_head = head
                break
        
        for back in backs:
            back_point = back['points'][0]
            if is_point_in_rectangle(back_point, shuttle_points):
                shuttle_back = back
                break
        
        if shuttle_head is None or shuttle_back is None:
            print(f"[WARN] {json_file.name} 中有 shuttle 未找到对应的 head 和 back，已跳过。")
            continue
        
        # 计算边界框中心点和宽高
        (x1, y1), (x2, y2) = shuttle_points
        cx = ((x1 + x2) / 2) / image_width
        cy = ((y1 + y2) / 2) / image_height
        w = abs(x2 - x1) / image_width
        h = abs(y2 - y1) / image_height
        
        # 获取头部和尾部坐标
        hx, hy = shuttle_head['points'][0]
        bx, by = shuttle_back['points'][0]
        
        # 判断可见性 (v): 1=可见, 0=不可见
        hv = 0 if shuttle_head['label'].endswith('_n') else 1
        bv = 0 if shuttle_back['label'].endswith('_n') else 1
        
        # 归一化坐标
        hx_n, hy_n = hx/image_width, hy/image_height
        bx_n, by_n = bx/image_width, by/image_height
        
        # 0 表示 shuttle 类别；每个关键点 x y v
        line = f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} " \
               f"{hx_n:.6f} {hy_n:.6f} {hv} " \
               f"{bx_n:.6f} {by_n:.6f} {bv}"
        annotations.append(line)
    
    if not annotations:
        print(f"[WARN] {json_file.name} 中未找到完整的 shuttle+head+back 标注，已跳过。")
        return
    
    out_file = output_dir / (Path(image_path).stem + ".txt")
    out_file.write_text("\n".join(annotations), encoding='utf-8')
    print(f"[OK] 转换完成：{out_file.relative_to(Path.cwd())}")

def process_all_json(src_dir: Path, dst_dir: Path):
    for js in src_dir.glob("*.json"):
        convert_to_yolov8pose(js, dst_dir)

if __name__ == "__main__":
    process_all_json(src_dir, dst_dir)
