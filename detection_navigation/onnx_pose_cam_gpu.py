import cv2
import numpy as np
import onnxruntime as ort

MODEL_PATH = r"D:\shuttlecock\best.onnx"   # 替换你的 onnx 路径
IMG_SIZE   = 640           # 你的模型输入
CONF_THRES = 0.8
IOU_THRES  = 0.45
KPT_THRES  = 0.30
NUM_KPTS   = 2

# 用 CUDA EP；若不可用会自动回退到 CPU
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
sess = ort.InferenceSession(MODEL_PATH, providers=providers)

# 打印确认实际使用的 EP
print("Available providers:", ort.get_available_providers())
print("Session providers :", sess.get_providers())

inp_name  = sess.get_inputs()[0].name
out_names = [o.name for o in sess.get_outputs()]

def letterbox(im, new_shape=(IMG_SIZE, IMG_SIZE), color=(114,114,114)):
    h, w = im.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2; dh /= 2
    im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    im = cv2.copyMakeBorder(im, int(dh), int(dh+0.5), int(dw), int(dw+0.5),
                            cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)

def nms(boxes, scores, iou=0.45):
    idx = scores.argsort()[::-1]
    keep = []
    while idx.size > 0:
        i = idx[0]; keep.append(i)
        if idx.size == 1: break
        xx1 = np.maximum(boxes[i,0], boxes[idx[1:],0])
        yy1 = np.maximum(boxes[i,1], boxes[idx[1:],1])
        xx2 = np.minimum(boxes[i,2], boxes[idx[1:],2])
        yy2 = np.minimum(boxes[i,3], boxes[idx[1:],3])
        w = np.maximum(0.0, xx2-xx1); h = np.maximum(0.0, yy2-yy1)
        inter = w*h
        area_i   = (boxes[i,2]-boxes[i,0])*(boxes[i,3]-boxes[i,1])
        area_rem = (boxes[idx[1:],2]-boxes[idx[1:],0])*(boxes[idx[1:],3]-boxes[idx[1:],1])
        iouv = inter / (area_i + area_rem - inter + 1e-6)
        idx = idx[1:][iouv <= iou]
    return keep

def postprocess(pred, kpts_num, conf_th, iou_th, ratio, dwdh):
    base = 5 + kpts_num*3
    has_cls = pred.shape[1] > base
    obj = pred[:, 4]
    conf = obj * pred[:, base:].max(1) if has_cls else obj
    m = conf >= conf_th
    if not np.any(m): return [], [], []
    p = pred[m]; conf = conf[m]
    cx, cy, w, h = p[:,0], p[:,1], p[:,2], p[:,3]
    x1, y1, x2, y2 = cx-w/2, cy-h/2, cx+w/2, cy+h/2
    boxes = np.stack([x1,y1,x2,y2], 1)

    kpts = p[:,5:5+kpts_num*3].reshape(-1, kpts_num, 3)
    dw, dh = dwdh
    boxes[:,[0,2]] -= dw; boxes[:,[1,3]] -= dh; boxes /= ratio
    kpts[:,:,0] = (kpts[:,:,0] - dw) / ratio
    kpts[:,:,1] = (kpts[:,:,1] - dh) / ratio

    keep = nms(boxes, conf, iou_th)
    return boxes[keep], conf[keep], kpts[keep]

cap = cv2.VideoCapture(0)
assert cap.isOpened(), "无法打开摄像头"

while True:
    ok, frame = cap.read()
    if not ok: break
    img_lb, ratio, dwdh = letterbox(frame)
    blob = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
    blob = blob.transpose(2,0,1)[None,...].copy()

    pred = sess.run(out_names, {inp_name: blob})[0]   # (1,N,C) or (1,C,N)
    if pred.ndim == 3 and pred.shape[1] < pred.shape[2]:
        pred = pred.transpose(0,2,1)
    pred = np.squeeze(pred, 0)                        # (N,C)

    boxes, scores, kpts = postprocess(pred, NUM_KPTS, CONF_THRES, IOU_THRES, ratio, dwdh)

    vis = frame.copy()
    for b, s, kp in zip(boxes.astype(int), scores, kpts):
        x1,y1,x2,y2 = b
        cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(vis, f"{s:.2f}", (x1, max(0,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        for i in range(NUM_KPTS):
            kx, ky, kc = kp[i]
            if kc >= KPT_THRES:
                cv2.circle(vis, (int(kx), int(ky)), 4, (255,0,0), -1)
        if NUM_KPTS == 2 and kp[0,2] >= KPT_THRES and kp[1,2] >= KPT_THRES:
            cv2.line(vis, (int(kp[0,0]), int(kp[0,1])), (int(kp[1,0]), int(kp[1,1])), (255,255,255), 2)

    cv2.imshow("YOLOv8-Pose (2kpts) - CUDA", vis)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
