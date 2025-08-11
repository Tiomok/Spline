import os
import re
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import xml.etree.ElementTree as ET
from itertools import chain
from DE_temp import DE_ShapeStage, DE_PatternStage, _infer_prob_for_bbox_from_uint8  
from yolov5.detect_infrared import load_infrared_model, detect_infrared
import csv

def log_attack_result(csv_path, image_name, target_id, p0, p_shape, p_final, gens_shape, gens_colour, note=""):
    delta_shape = (p_shape - p0) / max(p0, 1e-6) * 100
    delta_total = (p_final - p0) / max(p0, 1e-6) * 100
    delta_colour = (p_final - p_shape) / max(p_shape, 1e-6) * 100 if p_shape > 0 else float('nan')

    # 同时判断文件存在且非空
    file_exists = os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0

    with open(csv_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "image_name", "target_id", "p0", "p_shape", "p_final",
                "Δp_shape(%)", "Δp_total(%)", "Δp_colour(%)",
                "gens_shape", "gens_colour", "note"
            ])
        writer.writerow([
            image_name, target_id, p0, p_shape, p_final,
            delta_shape, delta_total, delta_colour,
            gens_shape, gens_colour, note
        ])


# -------- 参数设置 --------
image_dir = r'D:\temp\Naturalistic-Patch\Train\JPEGImages'
annotation_dir = r'D:\temp\Naturalistic-Patch\Train\Annotations'
csv_path = r'D:\Python\attack\Cross-modal_Patch_Attack\result\INRIA\attack_results.csv'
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
    e = int(min(bbox_width, bbox_height) * 0.22)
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
        infrared_ori = torch.stack([infrared_input])  # (1,3,H,W)
        H, W = infrared_sample.size[1], infrared_sample.size[0]

        # 准备 uint8 原图用于 bbox 评估
        ori_uint8 = (infrared_ori[0].cpu().numpy() * 255).astype(np.uint8).transpose(1, 2, 0)

        for target_id, bbox in enumerate(bboxes):
            print(f"  ▶ 目标 {target_id}: BBox = {bbox}")
            x_left, x_right, y_head, y_leg = limit_region(bbox)
            px_1, py_1, px_2, py_2, eq_points, state = get_state(bbox)
            print(f"    Patch锚点中心: ({px_1:.1f}, {py_1:.1f}) 和 ({px_2:.1f}, {py_2:.1f})")

            points = list(chain.from_iterable(state[0])) + list(chain.from_iterable(state[1]))

            # —— 按 bbox 评估初始置信度（pad_ratio=0.30 更稳）——
            p0 = _infer_prob_for_bbox_from_uint8(ori_uint8, threat_infrared_model, bbox, pad_ratio=0.30)
            print(f"    初始检测置信度(bbox): {p0:.4f}")

            # 若本就未检出 / 极低，跳过该目标（避免百分比“炸裂”与无意义优化）
            P0_MIN = 1e-3
            if p0 < P0_MIN:
                print("    跳过：该目标在 bbox 裁剪下未检出(p0≈0),不纳入两阶段优化与统计。")
                continue

            # ================== 1) 形状优化阶段 ==================
            shape_stage = DE_ShapeStage(
                sizepop=10,
                vardim=48,
                points=points,
                eq_points=eq_points,
                circle=[px_1, py_1, px_2, py_2],
                region=[y_head, y_leg, x_left, x_right],
                infrared_ori=infrared_ori,
                threat_infrared_model=threat_infrared_model,
                prob_ori_infrared=p0,                         # p0（bbox 口径）
                img_name=f"{img_path[:-4]}_target{target_id}",
                MAXGEN=3,                                    # 放宽代数，由早停控制
                params=[1, 0.6],
                h=H,
                w=W,
                target_bbox=bbox,
                # 形状阶段：为颜色阶段留空间
                shape_drop_cap=0.50,  # 下降到 50% 即可早停
                min_gens=5,
                patience=3,
                eps_drop=0.01,
                check_every=1
            )
            mask = shape_stage.solve_and_save_mask()
            p_after_shape = shape_stage.shape_prob  # 形状阶段后的 p1（bbox）

            # 形状阶段实际迭代代数（t 是从 0 起算）
            gens_shape = int(shape_stage.de.t + 1)

            # ================== 2) 颜色（Pattern）阶段 ==================
            pattern_stage = DE_PatternStage(
                mask=mask,
                infrared_ori=infrared_ori,
                threat_infrared_model=threat_infrared_model,
                prob_ori_infrared=p_after_shape,               # 基线 = 形状后的 p1
                img_name=f"{img_path[:-4]}_target{target_id}",
                h=H,
                w=W,
                maxgen=12,
                sizepop=20,
                target_bbox=bbox,
                base_img_uint8=getattr(shape_stage, "shape_effect_uint8", None)  # ★ 方案 B：用形状效果图作底图
            )
            pattern_stage.p0_full = p0                         # 供日志打印 Δp_total
            pattern_stage.solve()

            # 颜色阶段最终置信度（若“单调保真”未改进可能为 None）
            p_final = getattr(pattern_stage, "p_final_bbox", None)

            # 颜色阶段实际代数：用 trace 里非零的 best fitness 数量估算
            gens_colour = int(getattr(pattern_stage, "effective_gens", 0)) or int(np.count_nonzero(pattern_stage.trace[:, 0]))

            # 记录到 CSV（请确保你已在文件顶部定义了 log_attack_result 函数）
            log_attack_result(
                csv_path=csv_path,
                image_name=img_path,
                target_id=target_id,
                p0=p0,
                p_shape=p_after_shape,
                p_final=(p_final if p_final is not None else p_after_shape),  # 若无改进，用 p_shape 兜底
                gens_shape=gens_shape,
                gens_colour=gens_colour,
                note=("" if p_final is not None else "colour no improvement; kept shape-only")
            )
