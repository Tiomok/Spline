"""
Differential Evolution Algorithm - Path Safe Version
Author: Liu
Description:
This version ensures all file operations are cross-platform safe
and all image/mask arrays are consistently handled as float32 [0,1] in memory,
and uint8 [0,255] for image I/O.
"""

import os
import numpy as np
import random
import copy
import math
import torch
import torch.nn.functional as F
from PIL import Image
import cv2
import matplotlib.pyplot as plt
from torchvision import transforms
from attack_utils.spline import spline_multi_mask
from yolov5.detect_infrared import detect_infrared

# --- Directory paths (cross-platform safe) ---
BASE_DIR = r'D:/MyWork/Python_project/DL/yolov/Cross-modal_Patch_Attack-main/Cross-modal_Patch_Attack-main/result/INRIA'
mask_dir = os.path.join(BASE_DIR, 'mask_save')
final_dir = os.path.join(BASE_DIR, 'final')
tmp_dir_inf = os.path.join(BASE_DIR, 'test_infrared_folderNir')
optimical_dir = os.path.join(BASE_DIR, 'optimical')
plot_dir = os.path.join(BASE_DIR, 'run_process')
# plot_dir = r'D:/Python/attack/Cross-modal_Patch_Attack/result/NIR_run_process_轴代次'

# --- Create all directories if they do not exist ---
for path in [mask_dir, final_dir, tmp_dir_inf, optimical_dir, plot_dir]:
    os.makedirs(path, exist_ok=True)

trans = transforms.Compose([transforms.ToTensor()])
content_inf = 1

# --- Utility ---
def ensure_path(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path

def save_mask_as_img(mask, path):
    """
    mask: float32 array [0,1], shape (H,W)
    Save as uint8 PNG.
    """
    mask = mask.astype(np.float32)    # 保证一定为float32
    mask_img = (mask * 255).round().clip(0,255).astype(np.uint8)
    pil_mask = Image.fromarray(mask_img)
    pil_mask.save(path, quality=99)

def read_mask_as_float32(path):
    """
    Load mask from path (PNG), always as float32 [0,1], shape (H,W)
    """
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f'Mask not found: {path}')
    return mask.astype(np.float32) / 255.0

def postprocess_mask_and_save(mask_path):
    """
    Apply morphological post-processing on mask file in-place (remove border etc).
    """
    mask_img = cv2.imread(mask_path)
    if mask_img is None:
        raise FileNotFoundError(f'Mask not found: {mask_path}')
    gray = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(mask_img, contours, -1, (0, 0, 0), thickness=-1)
    cv2.imwrite(mask_path, mask_img)

def mask_to_tensor(mask, h, w):
    """
    mask: float32 np.array [0,1], shape (H,W)
    Output: torch.Tensor, shape (1,3,h,w), float32, device=cpu
    """
    # 保证mask是2D
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask.squeeze(-1)
    t = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    t = t.expand(1, 3, h, w)
    return t.float()


def GrieFunc(vardim, x, infrared_ori, threat_infrared_model, prob_ori_infrared, img_name, step_number, h, w):
    p1, p2 = [], []
    length = int(len(x) / 2)
    for i in range(length):
        if i % 2 == 0:
            p1.append([x[i], x[i+1]])
    for i in range(length, 2 * length):
        if i % 2 == 0:
            p2.append([x[i], x[i+1]])
    state = [p1, p2]

    # --- Generate mask as float32 [0,1], save as image ---
    mask = spline_multi_mask(state, h, w)
    mask = trans(mask)[0].cpu().numpy()
    if mask.max() > 1:
        mask = mask / 255.0
    mask_path = ensure_path(os.path.join(mask_dir, f'{step_number}.png'))
    save_mask_as_img(mask, mask_path)
    postprocess_mask_and_save(mask_path)
    mask = read_mask_as_float32(mask_path)  # Now float32 [0,1], shape (h,w)
    mask_tensor = mask_to_tensor(mask, h, w)  # (1,3,h,w)

    # --- Generate adversarial image ---
    x_adv = infrared_ori * (1 - mask_tensor) + mask_tensor * content_inf
    adv_np = (x_adv[0].cpu().numpy() * 255).round().astype(np.uint8)
    adv_np = np.transpose(adv_np, (1, 2, 0))  # (H,W,3)
    adv_img = Image.fromarray(adv_np)
    adv_path = ensure_path(os.path.join(tmp_dir_inf, f'{step_number}.png'))
    adv_img.save(adv_path, quality=99)

    # --- Inference ---
    with open(adv_path, 'rb') as fig:
        sample = Image.open(fig)
        infrared_input = trans(sample)
        infrared_ori_ = torch.stack([infrared_input])
        infrared_det = F.interpolate(infrared_ori_, (1280, 1280), mode='bilinear', align_corners=False)
        _, prob_infrared = detect_infrared(threat_infrared_model, infrared_det)

    # --- Metrics ---
    r_inf = math.exp((prob_ori_infrared - prob_infrared) / (prob_ori_infrared / 2))
    dis_inf = float((prob_ori_infrared - prob_infrared) / (prob_ori_infrared - 0.5))
    dis_to_success = dis_inf if prob_ori_infrared > prob_infrared else 0
    r_attack = r_inf if prob_ori_infrared > prob_infrared else 0

    print(f"\n[Step {step_number}] 原始信度: {prob_ori_infrared:.4f} | 扰动后: {prob_infrared:.4f}")
    print(f"选择值: {r_attack:.4f} | 成功距离: {dis_to_success:.4f} | 差异: {dis_inf:.4f}")

    return r_attack, dis_to_success, dis_inf

class DEIndividual:
    def __init__(self, vardim, points):
        self.vardim = vardim
        self.points = points
        self.fitness = 0.
        self.distance = 0.
        self.dis_inf = 0.

    def generate(self):
        self.chrom = np.array([self.points[i] + np.random.randint(-3, 3) for i in range(self.vardim)])

    def calculateFitness(self, infrared_ori, threat_infrared_model, prob_ori_infrared, img_name, step_number, h, w):
        self.fitness, self.distance, self.dis_inf = GrieFunc(
            self.vardim, self.chrom, infrared_ori, threat_infrared_model, prob_ori_infrared, img_name, step_number, h, w)

class DifferentialEvolutionAlgorithm:
    def __init__(self, sizepop, vardim, points, eq_points, circle, region, infrared_ori,
                 threat_infrared_model, prob_ori_infrared, img_name, MAXGEN, params, h, w):
        self.sizepop = sizepop
        self.MAXGEN = MAXGEN
        self.vardim = vardim
        self.points = points
        self.population = []
        self.fitness = np.zeros((self.sizepop, 1))
        self.trace = np.zeros((self.MAXGEN, 2))
        self.params = params
        self.circle = circle
        self.eq_points = eq_points
        self.region = region
        self.infrared_ori = infrared_ori
        self.threat_infrared_model = threat_infrared_model
        self.prob_ori_infrared = prob_ori_infrared
        self.img_name = img_name
        self.step_number = 0
        self.h = h
        self.w = w

    def initialize(self):
        self.population = [self._create_individual() for _ in range(self.sizepop)]

    def _create_individual(self):
        ind = DEIndividual(self.vardim, self.points)
        ind.generate()
        return ind

    def evaluate(self, x):
        x.calculateFitness(self.infrared_ori, self.threat_infrared_model,
                           self.prob_ori_infrared, self.img_name, self.step_number, self.h, self.w)

    def solve(self):
        self.step_number = 0
        self.t = 0
        self.initialize()
        for i in range(self.sizepop):
            self.evaluate(self.population[i])
            self.step_number += 1
            self.fitness[i] = self.population[i].fitness

        best_idx = np.argmax(self.fitness)
        self.best = copy.deepcopy(self.population[best_idx])
        self.avefitness = np.mean(self.fitness)
        self.trace[self.t] = [self.best.fitness, self.avefitness]

        print(f"Generation {self.t}: best={self.best.fitness:.4f}, distance={self.best.distance:.4f}")

        while self.t < self.MAXGEN - 1:
            self.t += 1
            for i in range(self.sizepop):
                vi = self.mutationOperation(i)
                ui = self.crossoverOperation(i, vi)
                self.population[i] = self.selectionOperation(i, ui)

            for i in range(self.sizepop):
                self.fitness[i] = self.population[i].fitness

            best_idx = np.argmax(self.fitness)
            if self.fitness[best_idx] > self.best.fitness:
                self.best = copy.deepcopy(self.population[best_idx])

            self.avefitness = np.mean(self.fitness)
            self.trace[self.t] = [self.best.fitness, self.avefitness]

            print(f"Generation {self.t}: best={self.best.fitness:.4f}, distance={self.best.distance:.4f}, avg={self.avefitness:.4f}")

            if self.best.fitness >= math.exp(2) or self.t == self.MAXGEN - 1:
                self.save_result()
                break

    def save_result(self):
        x = self.best.chrom
        p1, p2 = [], []
        for i in range(int(len(x) / 2)):
            if i % 2 == 0:
                p1.append([x[i], x[i+1]])
        for i in range(int(len(x) / 2), len(x)):
            if i % 2 == 0:
                p2.append([x[i], x[i+1]])
        state = [p1, p2]

        # --- 生成最终mask（float32，0~1），保存PNG ---
        mask = spline_multi_mask(state, self.h, self.w)
        mask = trans(mask)[0].cpu().numpy()
        if mask.max() > 1:
            mask = mask / 255.0
        final_mask_path = ensure_path(os.path.join(mask_dir, f'{self.img_name}.png'))
        save_mask_as_img(mask, final_mask_path)
        postprocess_mask_and_save(final_mask_path)

        # --- 读取mask为float32，转为tensor ---
        mask = read_mask_as_float32(final_mask_path)
        mask_tensor = mask_to_tensor(mask, self.h, self.w)

        # --- 生成最终对抗图 ---
        x_adv = self.infrared_ori * (1 - mask_tensor) + mask_tensor * content_inf
        adv_np = (x_adv[0].cpu().numpy() * 255).round().astype(np.uint8)
        adv_np = np.transpose(adv_np, (1, 2, 0))
        adv_img = Image.fromarray(adv_np)
        final_img_path = ensure_path(os.path.join(final_dir, f'infrared_{self.img_name}_{self.best.fitness:.4f}.png'))
        adv_img.save(final_img_path, quality=99)

        # --- 再检测一次，用于重命名 ---
        with open(final_img_path, 'rb') as fig:
            sample = Image.open(fig)
            infrared_input = trans(sample)
            infrared_ori = torch.stack([infrared_input])
            infrared_det = F.interpolate(infrared_ori, (1280, 1280), mode='bilinear', align_corners=False)
            _, prob_infrared = detect_infrared(self.threat_infrared_model, infrared_det)

        renamed_path = ensure_path(os.path.join(final_dir, f'infrared_{self.img_name}_{self.t}_{prob_infrared:.4f}.png'))
        os.rename(final_img_path, renamed_path)

    def mutationOperation(self, i):
        a, b, c = random.sample([j for j in range(self.sizepop) if j != i], 3)
        return self.population[c].chrom + self.params[1] * (self.population[a].chrom - self.population[b].chrom)

    def crossoverOperation(self, i, vi):
        ui = np.copy(self.population[i].chrom)
        k = random.randint(0, self.vardim - 1)
        for j in range(self.vardim):
            if random.random() < self.params[0] or j == k:
                ui[j] = vi[j]
        return ui

    def selectionOperation(self, i, ui):
        xi_next = copy.deepcopy(self.population[i])
        xi_next.chrom = ui
        self.evaluate(xi_next)
        self.step_number += 1
        return xi_next if xi_next.fitness > self.population[i].fitness else self.population[i]

    def printResult(self, file_number):
        x = np.arange(0, self.MAXGEN)
        y1 = self.trace[:, 0]
        y2 = self.trace[:, 1]
        plt.plot(x, y1, 'r', label='optimal value')
        plt.plot(x, y2, 'g', label='average value')
        plt.xlabel("Iteration")
        plt.ylabel("Function Value")
        plt.title("Differential Evolution Optimisation")
        plt.legend()
        save_path = ensure_path(os.path.join(plot_dir, f'{file_number}_plot.png'))
        plt.savefig(save_path)
        plt.clf()
