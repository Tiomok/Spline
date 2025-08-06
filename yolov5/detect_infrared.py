import pandas as pd
from torchvision import transforms
import os
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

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

import torch
device = torch.device(0)

inputsize = [1280,1280]
def load_infrared_model():
    # weights = r"D:\Python\attack\Cross-modal_Patch_Attack\model\visible_best.pt"
    weights =r"yolov5\yolov5x6.pt"
    # 模型位置
    device = select_device(0)
    model = DetectMultiBackend(weights, device=device, dnn=False, data="", fp16=False)
    # device=“cpu” 可仅使用cpu
    return model



def detect_infrared(model,img):
    person_label_id = 0
    # img = transform(img).unsqueeze(0)

    # img = torch.from_numpy(img).to(model.device)
    # img = img.half() if model.fp16 else img.float()  #g uint8 to fp16/32
    # img /= 255  # 0 - 255 to 0.0 - 1.0

    if len(img.shape) == 3:
            img = img[None]  # expand for batch dim
    H = len(img[0][0])
    W = len(img[0][0][0])
    # img = nn.functional.interpolate(img, (inputsize[0], inputsize[1]), mode='bilinear', align_corners=False)
    # img = img.half() if model.fp16 else img.float()
    img = img.cuda()
    pred = model(img,augment=False,visualize=False)

    conf_thres=0.2 # confidence threshold
    iou_thres=0.35
    t=0.4
    pred = non_max_suppression(pred, conf_thres, iou_thres, None, False, max_det=1000)

    # print(pred)
    if len(pred[0]) == 0:
        return None,0
    person_detections = [d for d in pred[0] if int(d[5]) == person_label_id]
    # print("person_detections:{}".format(person_detections))
    if len(person_detections) == 0:
        return None, 0

    best_detection = max(person_detections, key=lambda x: x[4])
    # print("best_detection:{}".format(best_detection))

    left = max(int(best_detection[0].item()),0)
    up = max(int(best_detection[1].item()),0)
    right = min(int(best_detection[2].item()),inputsize[0])
    below = min(int(best_detection[3].item()),inputsize[1])
    left = int(left*W/inputsize[0])
    up = int(up*H/inputsize[1])
    right = int(right*W/inputsize[0])
    below = int(below*H/inputsize[1])
    return [left,up,right,below],best_detection[4].clone().detach()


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

    #以下测试用代码，忽略，原代码已封装成函数
    # process_images_in_batch(model,input_dir,output_dir,excel_output_path)

    # 读取测试图像
    # img_path = r"D:\Python\attack\Cross-modal_Patch_Attack\dataset\Nir\426.jpg"
    # # img_path = r"D:\Python\attack\Cross-modal_Patch_Attack\dataset\attack_infrared_02\01.png"
    # img = Image.open(img_path)

    # # 图像预处理
    # input_size = (1280,1280)  # YOLOv5x6 默认输入尺寸为1280x1280
    # transform = transforms.Compose([
    #     transforms.Resize(input_size),
    #     transforms.ToTensor(),
    # ])
    #
    # img_tensor = transform(img).unsqueeze(0)  # 增加批次维度
    # try:
    #     bbox, confidence = detect_infrared(model, img_tensor)
    #
    #     # 打印检测结果
    #     if bbox is not None:
    #         print(f"Detected person with confidence {confidence:.4f}")
    #
    #         orig_bbox = [
    #             int(bbox[0] * 1920 / 1280),
    #             int(bbox[1] * 1080 / 1280),
    #             int(bbox[2] * 1920 / 1280),
    #             int(bbox[3] * 1080 / 1280)
    #         ]
    #         print(f"Bounding box: {bbox}")
    #         # 在原始图像上绘制边框
    #         draw = ImageDraw.Draw(img)
    #
    #         draw.rectangle(orig_bbox, outline="red", width=3)
    #
    #         # 绘制置信度数字
    #         try:
    #             # 尝试加载内置字体
    #             font = ImageFont.truetype("arial.ttf", 50)
    #         except IOError:
    #             # 如果加载失败，则使用默认字体
    #             font = ImageFont.load_default()
    #
    #         text = f"{confidence:.4f}"
    #         text_size = draw.textsize(text, font=font)
    #         text_position = (orig_bbox[0]+5, orig_bbox[1]+5)
    #
    #         # 绘制置信度文本，加粗显示
    #         draw.text(text_position, text, font=font, fill="red")
    #         # 显示图像
    #         img.show()
    #         # 保存带有边框的图像
    #         output_img_path = fr"D:\Python\attack\Cross-modal_Patch_Attack\result\finalNir\1\{img}.jpg"
    #         img.save(output_img_path)
    #         print(f"带有边框的图像已保存到 {output_img_path}")
    #     else:
    #         print("No person detected")
    # except RuntimeError as e:
    #     print(f"RuntimeError: {e}")
