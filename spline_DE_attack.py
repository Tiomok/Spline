import os
import re
import shutil
import numpy as np
import cv2
import copy
import time
import torch
import torch.nn as nn 
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from yolov5.detect_infrared import load_infrared_model, detect_infrared

from yolov3.detect_visible import load_visible_model, detect_visible

from itertools import chain
from DE import DifferentialEvolutionAlgorithm
import concurrent.futures
content = 1
trans = transforms.Compose([
                transforms.ToTensor(),
            ])

threat_infrared_model = load_infrared_model()
# threat_visible_model = load_visible_model()

infrared_dir = r'D:\Python\attack\Cross-modal_Patch_Attack\dataset\Nir_对比实验'

visible_dir = r'D:\Python\attack\Cross-modal_Patch_Attack\dataset\attack_visible_03'

def limit_region(bbox):
    x_left = bbox[0] + (bbox[2] - bbox[0]) / 4
    x_right = bbox[2] - (bbox[2] - bbox[0]) / 4
    y_low = bbox[1]
    y_high = bbox[3]
    y_head = y_low + (y_high - y_low) / 4
    y_leg = y_low + (y_high - y_low) / 2
    return x_left, x_right, y_head, y_leg

def get_state(img_path, bbox):   
    bbox_width = bbox[2] - bbox[0]
    bbox_height = bbox[3] - bbox[1]
    points = []
    patch_1 = []
    patch_2 = []
    w_step = int(bbox_width / 10)
    h_step = int(bbox_height / 10)
    bbox = list(map(int, bbox))
    x_left, x_right = bbox[0], bbox[2]
    y_up, y_below = bbox[1], bbox[3]

    px_1 = (y_up+2.5*h_step + y_up+3*h_step) / 2
    py_1 = (x_left+5*w_step + x_right-3*w_step) / 2

    px_2 = (y_up+4*h_step + y_up+6*h_step) / 2
    py_2 = (x_right-5*w_step + x_right-4*w_step) / 2

    a = 12
    # 锚点数量


    bbox_width = bbox[2] - bbox[0]
    bbox_height = bbox[3] - bbox[1]
    e = int(min(bbox_width, bbox_height) * 0.15)
    # e = 10
    # 补丁大小=》半径大小


    eq_points = []
    state = []
    # ---patch 1
    eq_points_1 = []
    points_1 = []
    for n in range(1,a+1):
        xx = px_1 + round(e*np.cos(2*np.pi*(n-1)/a),2)  #
        yy = py_1 + round(e*np.sin(2*np.pi*(n-1)/a),2)
        eq_points_1.append([xx,yy]) 
    eq_points_1.append([px_1 + round(e*np.cos(0),2), py_1 + round(e*np.sin(0),2)])
    for i in range(len(eq_points_1)-1):
        pre_x = eq_points_1[i][0]
        pre_y = eq_points_1[i][1]
        x = eq_points_1[i+1][0]
        y = eq_points_1[i+1][1]
        points_1.append([int(round((pre_x+x)/2,2)),int(round((pre_y+y)/2,2))])

    # ---patch 2
    eq_points_2 = []
    points_2 = []
    for n in range(1,a+1):
        xx = px_2 + round(e*np.cos(2*np.pi*(n-1)/a),2)  
        yy = py_2 + round(e*np.sin(2*np.pi*(n-1)/a),2)
        eq_points_2.append([xx,yy]) 
    eq_points_2.append([px_2 + round(e*np.cos(0),2), py_2 + round(e*np.sin(0),2)])
    for i in range(len(eq_points_2)-1):
        pre_x = eq_points_2[i][0]
        pre_y = eq_points_2[i][1]
        x = eq_points_2[i+1][0]
        y = eq_points_2[i+1][1]
        points_2.append([int(round((pre_x+x)/2,2)),int(round((pre_y+y)/2,2))])

    eq_points.append(eq_points_1)
    eq_points.append(eq_points_2)
    state.append(points_1)
    state.append(points_2)

    return px_1, py_1, px_2, py_2, eq_points, state
def numerical_sort(value):
    numbers = re.findall(r'\d+', value)  # 从文件名中提取数字
    return int(numbers[0]) if numbers else 0

if __name__ == "__main__":
    file_number = 1
    none_bobox_id = []
    image_files = sorted(os.listdir(infrared_dir), key=numerical_sort)
    for img_path in image_files:
        infrared_img = infrared_dir + '/' + img_path
        # visible_img = visible_dir + '/' + img_path
        infrared_sample = Image.open(infrared_img)
        # visible_sample = Image.open(visible_img)
        infrared_input = trans(infrared_sample)  # to tensor
        # visible_input = trans(visible_sample) # to tensor
        infrared_ori = torch.stack([infrared_input])  # N C H W
        # visible_ori = torch.stack([visible_input]) # N C H W
        infrared_det = F.interpolate(infrared_ori, (1280, 1280), mode='bilinear',
                                     align_corners=False)  # 采用双线性插值将不同大小图片上/下采样到统一大小
        # visible_det = F.interpolate(visible_ori, (416, 416), mode='bilinear', align_corners=False) # 采用双线性插值将不同大小图片上/下采样到统一大小
        H, W = infrared_sample.size[1], infrared_sample.size[0]  # 高与宽
        print("图片的高与宽: {}*{}".format(H, W))
        bbox, prob_infrared = detect_infrared(threat_infrared_model, infrared_det)#图片检测
        if (bbox == None or prob_infrared <= 0.4):
            none_bobox_id.append(img_path)
            print("已跳过文件{}".format(img_path))
            continue
        bbox[0], bbox[1], bbox[2], bbox[3] = int(bbox[0] * W / 1280), int(bbox[1] * H / 1280), int(
            bbox[2] * W / 1280), int(bbox[3] * H / 1280)
        for i in range(len(bbox)):
            print(bbox[i], '打印的bbox信息')
        print(img_path, '图片名称')
        # _, prob_visible = detect_visible(threat_visible_model, visible_det)
        # print('Origin infared score: {}\nOrigin visible score: {}'.format(prob_infrared, prob_visible))
        print('Origin infared score: {}'.format(prob_infrared)) #原始检测的置信度分数
        x_left, x_right, y_head, y_leg = limit_region(bbox)  # patch's limited region 补丁的区域位置限制
        print(limit_region(bbox))
        prob_ori_infrared = prob_infrared
        # prob_ori_visible = prob_visible
        px_1, py_1, px_2, py_2, eq_points, state = get_state(infrared_img, bbox)  # get the initial state 通过几何计算生成两个预设形状的补丁初始锚点的位置
        print("px_1 {},py_1 {},px_2 {},py_2 {},eq_points {},state {}".format(px_1, py_1, px_2, py_2, eq_points, state))
        points = list(chain.from_iterable(state[0])) + list(    
            chain.from_iterable(state[1]))  # change state from 2d to 1d for the input of network
        infrared_score_before = prob_infrared
        # visible_score_before = prob_visible
        min_infrared_score = prob_infrared
        # min_visible_score = prob_visible

        # dea = DifferentialEvolutionAlgorithm(20, 48, points, eq_points, [px_1, py_1, px_2, py_2], [y_head, y_leg, x_left, x_right],\
        #      infrared_ori, visible_ori, threat_infrared_model, threat_visible_model, prob_ori_infrared, prob_ori_visible, img_path, 200, [1,  0.6], H, W)

        #
        dea = DifferentialEvolutionAlgorithm(25, 48, points, eq_points, [px_1, py_1, px_2, py_2],
                                             [y_head, y_leg, x_left, x_right],
                                             infrared_ori, threat_infrared_model,
                                             prob_ori_infrared, img_path, 150, [1, 0.6], H, W)
        # 25一轮种子数、48维度不可调、150迭代次数、[1,0.6]前进化、后突变率
        dea.solve()
        dea.printResult(img_path)

        # dea.evaluate()
    