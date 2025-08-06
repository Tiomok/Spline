import os
import re
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import xml.etree.ElementTree as ET
from itertools import chain
from DE import DifferentialEvolutionAlgorithm
from yolov5.detect_infrared import load_infrared_model, detect_infrared

# -------- 参数设置 --------
image_dir = r'D:\temp\Naturalistic-Patch\Train\JPEGImages'
annotation_dir = r'D:\temp\Naturalistic-Patch\Train\Annotations'
trans = transforms.Compose([transforms.ToTensor()])

def numerical_sort(value):
    numbers = re.findall(r'\d+', value)
    return int(numbers[0]) if numbers else 0

def load_bbox_from_voc_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    bboxes = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        if name.lower() != 'person':
            continue
        bbox = obj.find('bndbox')
        xmin = int(float(bbox.find('xmin').text))
        ymin = int(float(bbox.find('ymin').text))
        xmax = int(float(bbox.find('xmax').text))
        ymax = int(float(bbox.find('ymax').text))
        bboxes.append([xmin, ymin, xmax, ymax])
    return bboxes

def limit_region(bbox):
    x_left = bbox[0] + (bbox[2] - bbox[0]) / 4
    x_right = bbox[2] - (bbox[2] - bbox[0]) / 4
    y_low = bbox[1]
    y_high = bbox[3]
    y_head = y_low + (y_high - y_low) / 4
    y_leg = y_low + (y_high - y_low) / 2
    return x_left, x_right, y_head, y_leg

def get_state(bbox):
    bbox_width = bbox[2] - bbox[0]
    bbox_height = bbox[3] - bbox[1]
    w_step = int(bbox_width / 10)
    h_step = int(bbox_height / 10)
    x_left, x_right = bbox[0], bbox[2]
    y_up, y_below = bbox[1], bbox[3]

    px_1 = (y_up+2.5*h_step + y_up+3*h_step) / 2
    py_1 = (x_left+5*w_step + x_right-3*w_step) / 2
    px_2 = (y_up+4*h_step + y_up+6*h_step) / 2
    py_2 = (x_right-5*w_step + x_right-4*w_step) / 2

    a = 12     # 锚点数量
    bbox_width = bbox[2] - bbox[0]
    bbox_height = bbox[3] - bbox[1]
    e = int(min(bbox_width, bbox_height) * 0.20)
    # e = 10

    eq_points = []
    state = []
    # patch 1
    eq_points_1 = []
    points_1 = []
    for n in range(1, a + 1):
        xx = px_1 + round(e * np.cos(2 * np.pi * (n - 1) / a), 2)
        yy = py_1 + round(e * np.sin(2 * np.pi * (n - 1) / a), 2)
        eq_points_1.append([xx, yy])
    eq_points_1.append([px_1 + round(e * np.cos(0), 2), py_1 + round(e * np.sin(0), 2)])
    for i in range(len(eq_points_1) - 1):
        pre_x = eq_points_1[i][0]
        pre_y = eq_points_1[i][1]
        x = eq_points_1[i + 1][0]
        y = eq_points_1[i + 1][1]
        points_1.append([int(round((pre_x + x) / 2, 2)), int(round((pre_y + y) / 2))])

    # patch 2
    eq_points_2 = []
    points_2 = []
    for n in range(1, a + 1):
        xx = px_2 + round(e * np.cos(2 * np.pi * (n - 1) / a), 2)
        yy = py_2 + round(e * np.sin(2 * np.pi * (n - 1) / a), 2)
        eq_points_2.append([xx, yy])
    eq_points_2.append([px_2 + round(e * np.cos(0), 2), py_2 + round(e * np.sin(0), 2)])
    for i in range(len(eq_points_2) - 1):
        pre_x = eq_points_2[i][0]
        pre_y = eq_points_2[i][1]
        x = eq_points_2[i + 1][0]
        y = eq_points_2[i + 1][1]
        points_2.append([int(round((pre_x + x) / 2, 2)), int(round((pre_y + y) / 2))])

    eq_points.append(eq_points_1)
    eq_points.append(eq_points_2)
    state.append(points_1)
    state.append(points_2)

    return px_1, py_1, px_2, py_2, eq_points, state

if __name__ == "__main__":
    print("加载模型中...")
    threat_infrared_model = load_infrared_model()
    print("模型加载完成！")

    image_files = sorted(os.listdir(image_dir), key=numerical_sort)
    print(f"共检测到 {len(image_files)} 张图像待处理")

    for img_index, img_path in enumerate(image_files):
        print(f"\n[{img_index+1}/{len(image_files)}] 处理图像: {img_path}")

        img_full_path = os.path.join(image_dir, img_path)
        xml_path = os.path.join(annotation_dir, img_path.replace('.png', '.xml'))
        if not os.path.exists(xml_path):
            print(f"跳过未标注文件: {img_path}")
            continue

        bboxes = load_bbox_from_voc_xml(xml_path)
        print(f"检测到 {len(bboxes)} 个目标")

        if len(bboxes) == 0:
            print(f"未检测到目标: {img_path}")
            continue

        infrared_sample = Image.open(img_full_path)
        infrared_input = trans(infrared_sample)
        infrared_ori = torch.stack([infrared_input])
        infrared_det = F.interpolate(infrared_ori, (1280, 1280), mode='bilinear', align_corners=False)
        H, W = infrared_sample.size[1], infrared_sample.size[0]

        for target_id, bbox in enumerate(bboxes):
            print(f"  ▶ 目标 {target_id}: BBox = {bbox}")
            x_left, x_right, y_head, y_leg = limit_region(bbox)
            px_1, py_1, px_2, py_2, eq_points, state = get_state(bbox)
            print(f"    Patch锚点中心: ({px_1:.1f}, {py_1:.1f}) 和 ({px_2:.1f}, {py_2:.1f})")

            points = list(chain.from_iterable(state[0])) + list(chain.from_iterable(state[1]))

            # 计算当前目标的原始检测置信度
            bbox_rescaled = [
                int(bbox[0] * 1280 / W),
                int(bbox[1] * 1280 / H),
                int(bbox[2] * 1280 / W),
                int(bbox[3] * 1280 / H)
            ]
            _, prob_ori_infrared = detect_infrared(threat_infrared_model, infrared_det)
            print(f"    初始红外检测置信度: {prob_ori_infrared:.4f}")

            dea = DifferentialEvolutionAlgorithm(
                sizepop=10,
                vardim=48,
                points=points,
                eq_points=eq_points,
                circle=[px_1, py_1, px_2, py_2],
                region=[y_head, y_leg, x_left, x_right],
                infrared_ori=infrared_ori,
                threat_infrared_model=threat_infrared_model,
                prob_ori_infrared=prob_ori_infrared,
                img_name=f"{img_path[:-4]}_target{target_id}",
                MAXGEN=3,
                params=[1, 0.6],
                h=H,
                w=W
            )
            print("    开始差分进化优化...")
            dea.solve()
            dea.printResult(file_number=f"{img_path[:-4]}_target{target_id}")
            print("    攻击完成，结果已保存。")