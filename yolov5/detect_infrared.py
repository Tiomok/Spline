import pandas as pd
from torchvision import transforms
import os
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

#from ultralytics.utils.plotting import Annotator, colors, save_one_box
from yolov5.models.common import DetectMultiBackend
from yolov5.utils.dataloaders import IMG_FORMATS, VID_FORMATS, LoadImages, LoadScreenshots, LoadStreams
from yolov5.utils.general import (LOGGER, Profile, check_file, check_img_size, check_imshow, check_requirements, colorstr, cv2,
                           increment_path, non_max_suppression, print_args, scale_boxes, strip_optimizer, xyxy2xywh)
from yolov5.utils.torch_utils import select_device, smart_inference_mode
from yolov5.utils.augmentations import letterbox  # ← 关键

import torch
device = torch.device(0)

# inputsize = [640,640]
INPUT_SZ = 640
CONF_THRES = 0.25
IOU_THRES  = 0.45
def load_infrared_model():
    # weights = r"D:\Python\attack\Cross-modal_Patch_Attack\model\visible_best.pt"
    weights =r"D:\MyWork\Python_project\DL\yolov\Cross-modal_Patch_Attack-main\Cross-modal_Patch_Attack-main\yolov5\runs\train\inria-yolov5s2\weights\best.pt"
    # 模型位置
    device = select_device(0)
    model = DetectMultiBackend(weights, device=device, dnn=False, data="", fp16=False)
    # device=“cpu” 可仅使用cpu
    return model



@torch.no_grad()
def detect_infrared(model, img_tensor_bchw):
    """
    输入: img_tensor_bchw: (1,3,H,W) float32, 0~1, RGB
    输出: (best_bbox_xyxy, best_conf) 或 (None, 0)
    """
    device = model.device
    stride = int(model.stride) if hasattr(model, 'stride') else 32
    imgsz  = check_img_size(INPUT_SZ, s=stride)

    # 把 (1,3,H,W) 转回 numpy HWC 做 letterbox（也可以直接对单张 PIL/ndarray 调用）
    img_np = (img_tensor_bchw[0].cpu().numpy().transpose(1, 2, 0) * 255).astype('uint8')  # HWC, uint8
    # letterbox 到 imgsz，保持比例
    lb, ratio, (dw, dh) = letterbox(img_np, new_shape=imgsz, stride=stride, auto=True)
    lb = lb[:, :, ::-1]  # BGR->RGB or RGB->BGR? DetectMultiBackend内部期望RGB，这里确保一致
    lb = lb.transpose(2, 0, 1)  # HWC->CHW
    lb = np.ascontiguousarray(lb)

    im = torch.from_numpy(lb).to(device).float() / 255.0  # 0~1
    im = im.unsqueeze(0)  # (1,3,sz,sz)

    pred = model(im, augment=False, visualize=False)
    pred = non_max_suppression(pred, CONF_THRES, IOU_THRES, classes=None, agnostic=False, max_det=1000)

    det = pred[0]
    if det is None or len(det) == 0:
        return None, 0.0

    # 只保留 person 类（假设是 0）
    person = det[det[:, 5] == 0]
    if person is None or len(person) == 0:
        return None, 0.0

    # 取最高置信度
    best = person[person[:, 4].argmax()]
    # 不需要反变换坐标时，直接返回置信度即可
    bbox_xyxy = best[:4].tolist()
    conf = float(best[4].item())
    return bbox_xyxy, conf


def process_images_in_batch(model, input_dir, output_dir,excel_output_path):
    # 图像预处理
    input_size = (1280,1280)
    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
    ])

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    records = []

    # 遍历输入目录中的所有图片
    for img_name in os.listdir(input_dir):
        img_path = os.path.join(input_dir, img_name)

        try:
            img = Image.open(img_path).convert("RGB")  # 确保图片为RGB模式
            img_tensor = transform(img).unsqueeze(0)  # 增加批次维度

            bbox, confidence = detect_infrared(model, img_tensor)

            if bbox is not None:
                orig_bbox = [
                    int(bbox[0] * img.width / inputsize[0]),
                    int(bbox[1] * img.height / inputsize[1]),
                    int(bbox[2] * img.width / inputsize[0]),
                    int(bbox[3] * img.height / inputsize[1])
                ]

                draw = ImageDraw.Draw(img)
                draw.rectangle(orig_bbox, outline="red", width=3)

                # 绘制置信度
                try:
                    font = ImageFont.truetype("arial.ttf", 50)
                except IOError:
                    font = ImageFont.load_default()

                text = f"{confidence:.4f}"
                text_position = (orig_bbox[0] + 5, orig_bbox[1] + 5)
                draw.text(text_position, text, font=font, fill="red")

                # 保存带有检测框的图片
                output_img_path = os.path.join(output_dir, img_name)
                img.save(output_img_path)
                print(f"保存成功: {output_img_path}")

                # 记录图片名称和置信度到列表
                records.append({
                    "图片名称": img_name,
                    "置信度": confidence.item()
                })
            else:
                print(f"{img_name} 中未检测到人员")
                # 如果未检测到人员，也可以选择记录置信度为0或其他标记
                records.append({
                    "图片名称": img_name,
                    "置信度": 0
                })
        except Exception as e:
            print(f"处理 {img_name} 时出错: {e}")
            # 处理出错的图片，可以选择记录错误信息
            records.append({
                "图片名称": img_name,
                "置信度": "Error"
            })

    # 将记录保存到Excel
    df = pd.DataFrame(records)
    df.to_excel(excel_output_path, index=False)
    print(f"Excel文档已保存到: {excel_output_path}")
if __name__ == '__main__':
    # 加载模型
    model= load_infrared_model()
    input_dir = r"C:\Users\18981\Pictures\物理鲁棒性实验1-角度"
    # input_dir_attack=r"C:\Users\18981\Desktop\1\1"
    # output_dir = r"D:\Python\attack\Cross-modal_Patch_Attack\result\finalNir\results"
    output_dir_attack=r"D:\Python\attack\Cross-modal_Patch_Attack\result\finalNir\物理实验结果\鲁棒性对比实验-角度"
    # excel_output_path = r"D:\Python\attack\Cross-modal_Patch_Attack\result\finalNir\形状\检测结果.xlsx"
    excel_output_path_attack =r"D:\Python\attack\Cross-modal_Patch_Attack\result\finalNir\物理实验结果\鲁棒性对比实验-角度\检测结果.xlsx"
    process_images_in_batch(model, input_dir, output_dir_attack,excel_output_path_attack)

