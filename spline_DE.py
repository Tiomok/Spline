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

	px_1 = (y_up + 2.5 * h_step + y_up + 3 * h_step) / 2
	py_1 = (x_left + 5 * w_step + x_right - 3 * w_step) / 2

	px_2 = (y_up + 4 * h_step + y_up + 6 * h_step) / 2
	py_2 = (x_right - 5 * w_step + x_right - 4 * w_step) / 2

	a = 12
	# 锚点数量

	e = 10
	# 补丁大小=》半径大小

	eq_points = []
	state = []
	# ---patch 1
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
		points_1.append([int(round((pre_x + x) / 2, 2)), int(round((pre_y + y) / 2, 2))])

	# ---patch 2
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
		points_2.append([int(round((pre_x + x) / 2, 2)), int(round((pre_y + y) / 2, 2))])

	eq_points.append(eq_points_1)
	eq_points.append(eq_points_2)
	state.append(points_1)
	state.append(points_2)

	return px_1, py_1, px_2, py_2, eq_points, state


def numerical_sort(value):
	numbers = re.findall(r'\d+', value)  # 从文件名中提取数字
	return int(numbers[0]) if numbers else 0


def process_batch_images(batch_images):
	for img_path in batch_images:
		try:
			infrared_img = infrared_dir + '/' + img_path
			if not os.path.exists(infrared_img):  # 检查文件是否存在
				print(f"File does not exist: {infrared_img}")
				continue
			infrared_sample = Image.open(infrared_img)

			infrared_input = trans(infrared_sample)
			infrared_ori = torch.stack([infrared_input])
			infrared_det = F.interpolate(infrared_ori, (1280, 1280), mode='bilinear', align_corners=False)
			H, W = infrared_sample.size[1], infrared_sample.size[0]
			bbox, prob_infrared = detect_infrared(threat_infrared_model, infrared_det)

			if bbox is None or prob_infrared <= 0.4:
				none_bobox_id.append(img_path)
				print("已跳过文件{}".format(img_path))
				continue

			bbox = [int(b * s) for b, s in zip(bbox, [W / 1280, H / 1280, W / 1280, H / 1280])]
			print(img_path, '图片名称')
			print('Origin infared score: {}'.format(prob_infrared))
			x_left, x_right, y_head, y_leg = limit_region(bbox)
			px_1, py_1, px_2, py_2, eq_points, state = get_state(infrared_img, bbox)
			points = list(chain.from_iterable(state[0])) + list(chain.from_iterable(state[1]))
			prob_ori_infrared = prob_infrared

			dea = DifferentialEvolutionAlgorithm(25, 48, points, eq_points, [px_1, py_1, px_2, py_2],
			                                     [y_head, y_leg, x_left, x_right],
			                                     infrared_ori, threat_infrared_model,
			                                     prob_ori_infrared, img_path, 150, [1, 0.6], H, W)

			dea.solve()
			dea.printResult(img_path)

		except IOError as e:  # 捕获图像读取错误
			print(f"An error occurred while reading image file {img_path}: {e}")
			continue  # 跳过当前图像，继续处理下一个图像
		except Exception as e:  # 捕获其他可能发生的异常
			print(f"An error occurred while processing {img_path}: {e}")
			continue  # 跳过当前图像，继续处理下一个图像

if __name__ == "__main__":
	file_number = 1
	none_bobox_id = []
	image_files = sorted(os.listdir(infrared_dir), key=numerical_sort)
	with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:  # max_workers 可以根据你的系统资源进行调整
		# 将图像文件分成批次
		batches = [image_files[i:i + 10] for i in range(0, len(image_files), 20)]

		# 创建一个用于存储 future 对象的列表
		futures = []

		# 对于每个批次，提交一个任务到线程池
		for batch_images in batches:
			future = executor.submit(process_batch_images, batch_images)
			futures.append(future)

		# 等待所有线程完成
		for future in futures:
			try:
				future.result()  # 等待线程完成
			except Exception as e:
				print(f"An error occurred in a batch: {e}")

	# 加入一个位置测试
	# px_1, py_1, px_2, py_2, eq_points, state = get_state(infrared_img, bbox)
	m = np.array(none_bobox_id)
	np.save('none_bobox_id_name.txt', m)
