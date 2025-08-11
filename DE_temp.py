##
##
import csv
import os
import numpy as np
import random
import copy
import matplotlib
import pandas as pd

matplotlib.use('TkAgg')  # 渲染后端（保留你现有设置）

import matplotlib.pyplot as plt
import math
from attack_utils.spline import spline_multi_mask, get_multi_mask, CatmullRomChain
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from yolov5.detect_infrared import detect_infrared
from patch_color_generator import generate_striped_patch, apply_patch_on_image

# ===== 日志控制：0=最简  1=按代  2=详细 =====
VERBOSE = 0

# 你的工程路径配置
mask_dir = r'D:\Python\attack\Cross-modal_Patch_Attack\result\INRIA\mask_save'
final_dir = r'D:\Python\attack\Cross-modal_Patch_Attack\result\INRIA\final'
tmp_dir_inf = r'D:\Python\attack\Cross-modal_Patch_Attack\result\INRIA\test_infrared_folderNir'
optimical_dir = r'D:\Python\attack\Cross-modal_Patch_Attack\result\INRIA\optimical'

trans = transforms.Compose([transforms.ToTensor(), ])
content_inf = 1
content_vis = 1


def ifcross(p1, p2, p, px, py):
    d1 = (p1[0] - px) * (p[1] - py) - (p1[1] - py) * (p[0] - px)
    d2 = (p2[0] - px) * (p[1] - py) - (p2[1] - py) * (p[0] - px)
    if d1 * d2 < 0:
        return False
    else:
        return True

def compute_dis(p, px, py):
    dis = math.sqrt( (p[0] - px) ** 2 + (p[1] - py) ** 2 )
    return dis


# ======== 数值稳定封装 ========
def _safe_scores(prob_ori, prob_adv):
    prob_ori = float(prob_ori)
    prob_adv = float(prob_adv)
    base = max(prob_ori, 1e-6)
    den = max(prob_ori - 0.5, 1e-6)
    delta = float(np.clip(prob_ori - prob_adv, -1.0, 1.0))
    r = math.exp(np.clip(delta / (base / 2.0), -10.0, 10.0))
    d = delta / den
    if delta < 0:
        r = 0.0
        d = 0.0
    return r, d, delta


# ======== 内存内评估 ========
_to_tensor = transforms.Compose([transforms.ToTensor()])


def _clip(v, lo, hi):
    return max(lo, min(hi, v))


def _crop_with_margin(arr_uint8, bbox_xyxy, pad_ratio=0.15):
    """从整图裁剪 bbox 区域，四周留一点余量。bbox: [xmin, ymin, xmax, ymax]"""
    H, W = arr_uint8.shape[0], arr_uint8.shape[1]
    x1, y1, x2, y2 = map(float, bbox_xyxy)
    w = x2 - x1
    h = y2 - y1
    pad_x = w * pad_ratio
    pad_y = h * pad_ratio
    cx1 = int(round(_clip(x1 - pad_x, 0, W - 1)))
    cy1 = int(round(_clip(y1 - pad_y, 0, H - 1)))
    cx2 = int(round(_clip(x2 + pad_x, 0, W - 1)))
    cy2 = int(round(_clip(y2 + pad_y, 0, H - 1)))
    crop = arr_uint8[cy1:cy2, cx1:cx2]
    if crop.size == 0:  # 兜底
        return arr_uint8
    return crop

def _infer_prob_for_bbox_from_uint8(arr_uint8_full, model, bbox_xyxy, pad_ratio=0.3):
    """
    对指定 bbox(带边距)裁剪 → letterbox 到 INPUT_SZ → YOLOv5 推理，返回置信度
    """
    crop = _crop_with_margin(arr_uint8_full, bbox_xyxy, pad_ratio=pad_ratio)
    img = Image.fromarray(crop)
    tensor = _to_tensor(img).unsqueeze(0)
    with torch.no_grad():
        _, prob = detect_infrared(model, tensor)
    return float(prob)


# ======== 形状 → uint8 的应用（与 GrieFunc 的 mask 处理一致） ========
def _apply_shape_to_uint8(chrom, H, W, infrared_ori):
    # 还原两条曲线控制点
    length = int(len(chrom) / 2)
    p1, p2 = [], []
    for i in range(length):
        if i % 2 == 0:
            p1.append([chrom[i], chrom[i + 1]])
    for i in range(length, 2 * length):
        if i % 2 == 0:
            p2.append([chrom[i], chrom[i + 1]])
    state = [p1, p2]

    # 样条 → 灰度
    mask_img = spline_multi_mask(state, H, W)
    mask_arr = trans(mask_img)[0].cpu().detach().numpy().astype(np.float32)
    mask_u8 = (mask_arr * 255).astype(np.uint8)

    # 反阈值 + 外轮廓填充 → 内部=1 的二值 mask
    mask_cv = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(mask_cv, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY_INV)
    found = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = found[0] if len(found) == 2 else found[1]
    cv2.drawContours(mask_cv, contours, -1, (0, 0, 0), thickness=-1)
    gray2 = cv2.cvtColor(mask_cv, cv2.COLOR_BGR2GRAY)
    mask_bin = (gray2 > 0).astype(np.uint8)
    mask_bin = 1 - mask_bin

    # 融合
    mask_tensor = torch.tensor(mask_bin, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    mask_tensor = mask_tensor.repeat(1, 3, 1, 1).to(infrared_ori.device)
    x_adv = infrared_ori * (1 - mask_tensor) + mask_tensor * content_inf
    adv_uint8 = (x_adv[0].cpu().detach().numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
    return adv_uint8

def save_patch_outline_svg(state, H, W, out_svg, alpha=0.5, nP=1024, line_width=3):
    """
    将补丁曲线保存为 SVG（白底 + 黑色边线，无内部填充）。
    state: [points_1, points_2]，每个为 [[y, x], ...] 控制点
    H, W: 画布尺寸（与图像分辨率一致）
    out_svg: 输出 SVG 路径
    """
    # 生成曲线上的离散点（按 Catmull-Rom）
    polylines_xy = []
    for ctrl in state:
        curve = CatmullRomChain(alpha, ctrl, nP=nP)  # -> [(m, n)] = (y, x)
        pts = []
        for m, n in curve:
            if not np.isnan(m) and not np.isnan(n):
                x = int(round(n))
                y = int(round(m))
                if 0 <= x < W and 0 <= y < H:
                    pts.append((x, y))  # (x, y)
        if pts:
            polylines_xy.append(pts)

    # 组织 SVG
    def pts_to_svg_polyline(pts):
        return " ".join([f"{x},{y}" for x, y in pts])

    svg_paths = []
    for pts in polylines_xy:
        svg_paths.append(
            f'<polyline points="{pts_to_svg_polyline(pts)}" '
            f'style="fill:none;stroke:black;stroke-width:{line_width}"/>'
        )

    svg_content = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="white"/>',  # 白色背景
        *svg_paths,
        '</svg>'
    ]

    os.makedirs(os.path.dirname(out_svg), exist_ok=True)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write("\n".join(svg_content))

def GrieFunc(vardim, x, infrared_ori, threat_infrared_model, prob_ori_infrared,
             img_name, step_number, h, w, target_bbox):
    # 还原两条曲线控制点
    state = []
    p1 = []
    p2 = []
    length = int(len(x) / 2)
    for i in range(length):
        if i % 2 == 0:
            p1.append([x[i], x[i + 1]])
    for i in range(length, 2 * length):
        if i % 2 == 0:
            p2.append([x[i], x[i + 1]])
    state.append(p1)
    state.append(p2)

    # 样条 -> mask（与 _apply_shape_to_uint8 一致）
    mask_img = spline_multi_mask(state, h, w)
    mask_arr = trans(mask_img)[0].cpu().detach().numpy().astype(np.float32)
    mask_u8 = (mask_arr * 255).astype(np.uint8)

    mask_cv = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(mask_cv, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY_INV)
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(mask_cv, contours, -1, (0, 0, 0), thickness=-1)
    gray2 = cv2.cvtColor(mask_cv, cv2.COLOR_BGR2GRAY)
    mask_bin = (gray2 > 0).astype(np.uint8)
    mask_bin = 1 - mask_bin

    # resize 到原图大小并融合
    H, W = infrared_ori.shape[2], infrared_ori.shape[3]
    mask_bin = cv2.resize(mask_bin.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    mask_tensor = torch.tensor(mask_bin, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    mask_tensor = mask_tensor.repeat(1, 3, 1, 1).to(infrared_ori.device)
    x_adv = infrared_ori * (1 - mask_tensor) + mask_tensor * content_inf
    adv_final = x_adv[0].cpu().detach().numpy()
    adv_uint8 = (adv_final * 255).astype(np.uint8).transpose(1, 2, 0)

    # 基于 bbox 的置信度
    prob_infrared = _infer_prob_for_bbox_from_uint8(adv_uint8, threat_infrared_model, target_bbox)

    if VERBOSE >= 2:
        print(f"[Eval] p0={prob_ori_infrared:.4f} → p={prob_infrared:.4f}")

    r_attack, dis_to_success, dis_inf_raw = _safe_scores(prob_ori_infrared, prob_infrared)
    if VERBOSE >= 2:
        print(f"[Eval] r={r_attack:.6f}, d={dis_to_success:.6f}, Δ={dis_inf_raw:.6f}")
    return r_attack, dis_to_success, dis_inf_raw


class DEIndividual:
    """差分进化算法的个体"""

    def __init__(self, vardim, points):
        self.vardim = vardim
        self.points = points
        self.fitness = 0.
        self.distance = 0.
        self.dis_inf = 0.
        self.dis_vis = 0.

    def generate(self):
        L = self.vardim
        self.chrom = np.zeros(L)
        for i in range(L):
            self.chrom[i] = self.points[i] + np.random.randint(-3, 3)

    def calculateFitness(self, infrared_ori, threat_infrared_model, prob_ori_infrared,
                         img_name, step_number, h, w, target_bbox):
        self.fitness, self.distance, self.dis_inf = GrieFunc(
            self.vardim, self.chrom, infrared_ori, threat_infrared_model,
            prob_ori_infrared, img_name, step_number, h, w, target_bbox)


class DifferentialEvolutionAlgorithm:
    """
    形状阶段的 DE：
    - 按 bbox 评估
    - 自适应早停（patience + ε）
    - 下降上限 cap + 档案回退（为颜色阶段留空间）
    """

    def __init__(self, sizepop, vardim, points, eq_points, circle, region, infrared_ori,
                 threat_infrared_model, prob_ori_infrared, img_name, MAXGEN, params, h, w, target_bbox,
                 # ---- 新增：早停与上限参数（可由主程序传入）----
                 shape_drop_cap=0.50,   # 相对下降上限（例如 0.50 即最多下降 50%）
                 min_gens=5,            # 至少跑这么多代后才考虑早停/封顶
                 patience=3,            # 连续停滞检查次数
                 eps_drop=0.01,         # ε：一次检查的绝对下降阈值（~1 pt）
                 check_every=1):        # 每多少代检查一次 best 的真实 p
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
        self.target_bbox = target_bbox

        # 早停 + 上限
        self.shape_drop_cap = float(shape_drop_cap)
        self.min_gens = int(min_gens)
        self.patience = int(patience)
        self.eps_drop = float(eps_drop)
        self.check_every = max(1, int(check_every))

        # 内部状态
        self._no_improve = 0
        self._archive = []  # [(chrom_copy, p_curr), ...]

    def initialize(self):
        for i in range(self.sizepop):
            ind = DEIndividual(self.vardim, self.points)
            ind.generate()
            self.population.append(ind)

    def evaluate(self, x):
        x.calculateFitness(self.infrared_ori, self.threat_infrared_model,
                           self.prob_ori_infrared, self.img_name,
                           self.step_number, self.h, self.w, self.target_bbox)
        self.step_number += 1

    # —— 小工具：评估给定染色体在 bbox 上的真实置信度 —— #
    def _prob_of_chrom_for_bbox(self, chrom):
        adv_uint8 = _apply_shape_to_uint8(chrom, self.h, self.w, self.infrared_ori)
        return _infer_prob_for_bbox_from_uint8(adv_uint8, self.threat_infrared_model, self.target_bbox)

    # —— 档案回退：挑选不过 cap 的最优个体 —— #
    @staticmethod
    def _select_capped(archive, p0, cap):
        ok = []
        for chrom, p in archive:
            rd = (p0 - p) / max(p0, 1e-6)
            if rd <= cap + 1e-6:  # 容忍极小浮动
                ok.append((rd, chrom, p))
        if not ok:
            # 没有不过 cap 的，就选离 cap 最近的一条
            allc = [((p0 - p) / max(p0, 1e-6), chrom, p) for chrom, p in archive]
            rd, chrom, p = min(allc, key=lambda t: abs(t[0] - cap))
            return chrom, p
        # 在不过 cap 的候选中选 rd 最大的
        rd, chrom, p = max(ok, key=lambda t: t[0])
        return chrom, p

    def solve(self):
        # —— 初始化 —— #
        self.step_number = 0
        self.t = 0
        self.initialize()
        for i in range(self.sizepop):
            self.evaluate(self.population[i])
            self.fitness[i] = self.population[i].fitness

        best = np.max(self.fitness)
        bestIndex = np.argmax(self.fitness)
        self.best = copy.deepcopy(self.population[bestIndex])
        self.avefitness = np.mean(self.fitness)
        self.trace[self.t, 0] = self.best.fitness
        self.trace[self.t, 1] = self.avefitness

        # 形状阶段原始置信度
        p0 = float(self.prob_ori_infrared)

        # 记录当前 best 的“真实 p”进档案
        p_best_now = self._prob_of_chrom_for_bbox(self.best.chrom)
        self._archive.append((copy.deepcopy(self.best.chrom), float(p_best_now)))
        last_checked = p_best_now

        if VERBOSE >= 1:
            print(f"[Shape] Gen {self.t:02d} | best={self.trace[self.t,0]:.4f} "
                  f"avg={self.trace[self.t,1]:.4f} dist={self.best.distance:.4f}")

        # —— 进化 —— #
        while (self.t < self.MAXGEN - 1):
            self.t += 1
            for i in range(self.sizepop):
                vi = self.mutationOperation(i)
                ui = self.crossoverOperation(i, vi)
                xi_next = self.selectionOperation(i, ui)
                self.population[i] = xi_next

            for i in range(self.sizepop):
                self.fitness[i] = self.population[i].fitness

            best = np.max(self.fitness)
            bestIndex = np.argmax(self.fitness)
            if best > self.best.fitness:
                self.best = copy.deepcopy(self.population[bestIndex])

                # 新 best 入档（计算真实 p）
                p_best_now = self._prob_of_chrom_for_bbox(self.best.chrom)
                self._archive.append((copy.deepcopy(self.best.chrom), float(p_best_now)))

            self.avefitness = np.mean(self.fitness)
            self.trace[self.t, 0] = self.best.fitness
            self.trace[self.t, 1] = self.avefitness

            if VERBOSE >= 1:
                print(f"[Shape] Gen {self.t:02d} | best={self.trace[self.t,0]:.4f} "
                      f"avg={self.trace[self.t,1]:.4f} dist={self.best.distance:.4f}")

            # —— 自适应早停（patience + ε） —— #
            if (self.t % self.check_every) == 0:
                p_curr = self._prob_of_chrom_for_bbox(self.best.chrom)
                improved = (last_checked - p_curr) > self.eps_drop
                if improved:
                    self._no_improve = 0
                    last_checked = p_curr
                else:
                    self._no_improve += 1

                if (self.t + 1) >= self.min_gens and self._no_improve >= self.patience:
                    if VERBOSE >= 1:
                        print(f"[Shape] Early stop: no improve ≥{self.patience} checks (Δ<{self.eps_drop:.3f})")
                    break

            # —— 相对下降上限 cap（为颜色阶段留空间） —— #
            # 使用最近一次真实 p（last_checked）估计当前相对下降
            rel_drop = (p0 - last_checked) / max(p0, 1e-6)
            if (self.t + 1) >= self.min_gens and rel_drop >= self.shape_drop_cap:
                if VERBOSE >= 1:
                    print(f"[Shape] Stop at cap: relative drop {rel_drop*100:.1f}% ≥ {self.shape_drop_cap*100:.0f}%")
                break

        # —— 结束：从档案回退到不过 cap 的最佳形状 —— #
        chrom_final, p_chosen = self._select_capped(self._archive, p0, self.shape_drop_cap)
        self.best.chrom = chrom_final
        self.p_after_shape = float(p_chosen)

        # 打印收尾（基于 bbox）
        adv_uint8_best = _apply_shape_to_uint8(self.best.chrom, self.h, self.w, self.infrared_ori)
        p1_raw = _infer_prob_for_bbox_from_uint8(adv_uint8_best, self.threat_infrared_model, self.target_bbox)
        no_det = (not np.isfinite(p1_raw)) or (p1_raw <= 0.0)
        p1_show = 1e-6 if no_det else float(p1_raw)
        delta_p = (p1_show - p0) / max(p0, 1e-6) * 100.0
        p1_str = "ND" if no_det else f"{p1_raw:.4f}"
        print(f"[Shape] Done | Δp = {delta_p:+.2f}% (p0={p0:.4f}→p1={p1_str}) | gen={self.t}")

        # ——（可选）保存 mask 与最终图（文件名内的概率改为 bbox 口径）—— #
        # 保留你的原保存逻辑，这里仅统一口径
        # mask = trans(spline_multi_mask(
        #     [[self.best.chrom[i], self.best.chrom[i + 1]] for i in range(0, self.vardim // 2, 2)],
        #     self.h, self.w))  # 此处仅为示意；强烈建议沿用你现有保存段落

        # —— 正确地还原两条样条曲线并保存 mask —— #
        x = self.best.chrom
        L = int(len(x) / 2)

        # p1 / p2 控制点（步长=2，点格式为 [y, x]）
        p1 = [[float(x[i]),     float(x[i + 1])] for i in range(0,   L,     2)]
        p2 = [[float(x[i]),     float(x[i + 1])] for i in range(L, 2 * L,   2)]
        state = [p1, p2]

        # 样条 → 灰度 mask（0~255）
        mask_img = spline_multi_mask(state, self.h, self.w)
        mask_arr = trans(mask_img)[0].cpu().detach().numpy().astype(np.float32)  # [H,W] in [0,1]
        mask_u8  = (mask_arr * 255).astype(np.uint8)

        # 轮廓填充：把外部涂黑，内部保持白（与你前面的 GrieFunc 口径一致）
        mask_bgr = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR)
        gray     = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2GRAY)
        _, th    = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY_INV)
        found    = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = found[0] if len(found) == 2 else found[1]
        cv2.drawContours(mask_bgr, contours, -1, (0, 0, 0), thickness=-1)
        final_u8 = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2GRAY)  # 内部=0，外部>0；后续用时再按需取反

        # 落盘（可选，仅作可视化/调试） 保存的是白色背景+黑色补丁
        save_path = os.path.join(mask_dir, f'{self.img_name}_{self.t}.png')
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, final_u8)

        svg_path = os.path.join(optimical_dir, f'{self.img_name}_{self.t}_outline.svg')
        save_patch_outline_svg(state, self.h, self.w, svg_path, alpha=0.5, nP=1024, line_width=3)


    def selectionOperation(self, i, ui):
        xi_next = copy.deepcopy(self.population[i])
        xi_next.chrom = ui
        self.evaluate(xi_next)
        if xi_next.fitness > self.population[i].fitness:
            return xi_next
        else:
            return self.population[i]

    def crossoverOperation(self, i, vi):
        px_1, py_1, px_2, py_2 = self.circle[0], self.circle[1], self.circle[2], self.circle[3]
        y_low, y_high, x_left, x_right = self.region[0], self.region[1], self.region[2], self.region[3]
        limit_line = (px_1 + px_2) / 2
        k = np.random.randint(0, self.vardim)
        ui = np.zeros(self.vardim)
        # 第一块
        for j in range(0, int(self.vardim / 2)):
            if j % 2 == 0:
                dis = compute_dis([vi[j], vi[j + 1]], px_1, py_1)
                pick = random.random()
                if (pick < self.params[0] or j == k) and (
                        ifcross(self.eq_points[0][j // 2], self.eq_points[0][j // 2 + 1],
                                [vi[j], vi[j + 1]], px_1, py_1) == False
                        and dis > 3 and y_low < vi[j] < limit_line and x_left < vi[j + 1] < x_right):
                    ui[j] = vi[j]
                    ui[j + 1] = vi[j + 1]
                else:
                    ui[j] = self.population[i].chrom[j]
                    ui[j + 1] = self.population[i].chrom[j + 1]
        # 第二块
        for j in range(int(self.vardim / 2), int(self.vardim)):
            if j % 2 == 0:
                dis = compute_dis([vi[j], vi[j + 1]], px_2, py_2)
                pick = random.random()
                idx = (j - self.vardim // 2) // 2
                if (pick < self.params[0] or j == k) and (
                        ifcross(self.eq_points[1][idx], self.eq_points[1][idx + 1],
                                [vi[j], vi[j + 1]], px_2, py_2) == False
                        and dis > 3 and limit_line < vi[j] < y_high and x_left < vi[j + 1] < x_right):
                    ui[j] = vi[j]
                    ui[j + 1] = vi[j + 1]
                else:
                    ui[j] = self.population[i].chrom[j]
                    ui[j + 1] = self.population[i].chrom[j + 1]
        return ui

    def mutationOperation(self, i):
        a = np.random.randint(0, self.sizepop)
        while a == i:
            a = np.random.randint(0, self.sizepop)
        b = np.random.randint(0, self.sizepop)
        while b == i or b == a:
            b = np.random.randint(0, self.sizepop)
        c = np.random.randint(0, self.sizepop)
        while c == i or c == b or c == a:
            c = np.random.randint(0, self.sizepop)
        vi = self.population[c].chrom + self.params[1] * (self.population[a].chrom - self.population[b].chrom)
        return vi

    def printResult(self, file_number):
        x = np.arange(0, self.MAXGEN)
        y1 = self.trace[:, 0]
        y2 = self.trace[:, 1]
        plt.plot(x, y1, 'r', label='optimal value')
        plt.plot(x, y2, 'g', label='average value')
        plt.xlabel("Iteration")
        plt.ylabel("function value")
        plt.title("Differential Evolution Algorithm for function optimization")
        plt.legend()
        save_path = fr'D:\Python\attack\Cross-modal_Patch_Attack\result\NIR_run_process_迭代次数'
        os.makedirs(save_path, exist_ok=True)
        save_path = os.path.join(save_path, f'{file_number}_plot.png')
        plt.savefig(save_path)
        plt.clf()


# ============== 样条采样 + 填充：构造实心 mask ==============
def build_filled_mask_from_state(state, H, W, alpha=0.5, nP=1024):
    """
    state: [points_1, points_2]，每个 points_i 是 [[y,x], ...]
    返回: mask (H,W) uint8，补丁内部为1，其他为0
    """
    mask = np.zeros((H, W), dtype=np.uint8)
    for ctrl in state:
        curve = CatmullRomChain(alpha, ctrl, nP=nP)  # 返回一串 [m, n] 点（m=y, n=x）
        pts = []
        for m, n in curve:
            if np.isnan(m) or np.isnan(n):
                continue
            mi = int(round(m))
            ni = int(round(n))
            if 0 <= mi < H and 0 <= ni < W:
                pts.append([ni, mi])  # OpenCV: (x,y)
        if len(pts) >= 3:
            pts = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts], 1)
    return mask


# ================================
# 两阶段封装
# ================================
class DE_ShapeStage:
    """形状优化阶段。返回最佳 patch 形状与 mask（实心）"""

    def __init__(self, *args, **kwargs):
        self.de = DifferentialEvolutionAlgorithm(*args, **kwargs)
        self.shape_effect_uint8 = None  # 供颜色阶段使用
        self.optimized_image_path = None

    def solve_and_save_mask(self, mask_save_path=None, png_debug_path=None, save_effect_png=True):
        # 运行 DE 得到最优形状
        self.de.solve()

        # 1) 还原两条样条 → 实心 mask（内部=1）
        best_x = self.de.best.chrom
        h, w = self.de.h, self.de.w
        L = int(len(best_x) / 2)
        p1 = [[float(best_x[i]),     float(best_x[i + 1])] for i in range(0,   L,   2)]
        p2 = [[float(best_x[i]),     float(best_x[i + 1])] for i in range(L, 2*L,   2)]
        state = [p1, p2]

        mask = build_filled_mask_from_state(state, h, w, alpha=0.5, nP=1024).astype(np.uint8)

        # 2) 可选：保存 mask
        if mask_save_path is not None:
            np.save(mask_save_path, mask)
        if png_debug_path is not None:
            os.makedirs(os.path.dirname(png_debug_path), exist_ok=True)
            cv2.imwrite(png_debug_path, (mask * 255).astype(np.uint8))

        # 3) 对外提供形状阶段的 p1（回退/封顶后的 p）
        self.shape_prob = float(getattr(self.de, "p_after_shape", np.nan))

        # 4) 生成并缓存“形状效果图”（与 GrieFunc 一致：mask 内用 content_inf 替换）
        mask_tensor = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        mask_tensor = mask_tensor.repeat(1, 3, 1, 1).to(self.de.infrared_ori.device)
        x_adv = self.de.infrared_ori * (1 - mask_tensor) + mask_tensor * content_inf
        self.shape_effect_uint8 = (x_adv[0].detach().cpu().numpy() * 255).astype(np.uint8).transpose(1, 2, 0)

        if save_effect_png:
            os.makedirs(final_dir, exist_ok=True)
            self.optimized_image_path = os.path.join(final_dir, f"{self.de.img_name}_shape_effect.png")
            Image.fromarray(self.shape_effect_uint8).save(self.optimized_image_path, quality=95)

        return mask


class DE_PatternStage:
    """
    条纹参数优化阶段：以固定 mask，仅优化条纹参数（颜色A、颜色B、宽度、方向）
    评估与日志均按 bbox 口径；基线 = 形状阶段后的 p1。
    """
    def __init__(self, mask, infrared_ori, threat_infrared_model, prob_ori_infrared,
                 img_name, h, w, maxgen=10, sizepop=10, target_bbox=None, base_img_uint8=None):
        self.mask = mask  # HxW, 0/1
        self.infrared_ori = infrared_ori  # (1, 3, H, W) tensor
        self.threat_infrared_model = threat_infrared_model
        self.prob_ori_infrared = prob_ori_infrared  # 这里约定：传入形状阶段 p1
        self.img_name = img_name
        self.h = h
        self.w = w
        self.MAXGEN = maxgen
        self.sizepop = sizepop
        self.vardim = 8  # [R1,G1,B1,R2,G2,B2,width,direction]
        self.population = []
        self.fitness = np.zeros((self.sizepop, 1))
        self.trace = np.zeros((self.MAXGEN, 2))
        self.CR = 1
        self.F = 0.6
        self.best = None
        self.final_dir = final_dir
        self.prob_baseline = float(prob_ori_infrared)  # 形状后的 p1
        self.target_bbox = target_bbox
        self.p0_full = None  # 可由主程注入：原始 p0（用于 Δp_total）
        self.p_final_bbox = None          # 对外可读的最终 bbox 置信度
        self.colour_improved = False      # 是否优于形状阶段

        # ★ 方案 B：颜色阶段以形状阶段的效果图作为底图
        self.base_img_uint8 = base_img_uint8  # HxWx3 uint8 或 None
        self.effective_gens = 1               # 实际代数统计（用于主程序记录）

    def _random_chrom(self):
        chrom = np.zeros(self.vardim)
        chrom[0:6] = np.random.randint(0, 256, 6)
        chrom[6] = np.random.randint(4, 32)
        chrom[7] = np.random.randint(0, 2)  # 0=vertical, 1=horizontal
        return chrom

    def _pattern_fitness(self, chrom):
        color_a = tuple(int(np.clip(v, 0, 255)) for v in chrom[0:3])
        color_b = tuple(int(np.clip(v, 0, 255)) for v in chrom[3:6])
        stripe_width = int(np.clip(chrom[6], 2, 32))
        direction = 'vertical' if int(chrom[7]) % 2 == 0 else 'horizontal'

        pattern_patch = generate_striped_patch(self.mask, color_a, color_b, stripe_width, direction)

        # ★ 用形状效果图作为底图；若无则退回原图
        if self.base_img_uint8 is not None:
            base_img = self.base_img_uint8.copy()
        else:
            ori_img = self.infrared_ori[0].cpu().detach().numpy()
            base_img = (ori_img * 255).astype(np.uint8).transpose(1, 2, 0)

        adv_x_255 = apply_patch_on_image(base_img, pattern_patch, self.mask)

        prob_infrared = _infer_prob_for_bbox_from_uint8(adv_x_255, self.threat_infrared_model, self.target_bbox)
        r_attack, _, _ = _safe_scores(self.prob_baseline, prob_infrared)
        return r_attack

    def initialize(self):
        self.population = []
        for _ in range(self.sizepop):
            self.population.append(self._random_chrom())

    def evaluate(self, chrom):
        return self._pattern_fitness(chrom)

    def mutationOperation(self, i):
        a = np.random.randint(0, self.sizepop)
        while a == i:
            a = np.random.randint(0, self.sizepop)
        b = np.random.randint(0, self.sizepop)
        while b == i or b == a:
            b = np.random.randint(0, self.sizepop)
        c = np.random.randint(0, self.sizepop)
        while c == i or c == b or c == a:
            c = np.random.randint(0, self.sizepop)
        vi = self.population[c] + self.F * (self.population[a] - self.population[b])
        vi[0:6] = np.clip(vi[0:6], 0, 255)
        vi[6] = np.clip(vi[6], 2, 32)
        vi[7] = int(np.clip(vi[7], 0, 1))
        return vi

    def crossoverOperation(self, i, vi):
        k = np.random.randint(0, self.vardim)
        ui = np.zeros(self.vardim)
        for j in range(self.vardim):
            pick = np.random.rand()
            if pick < self.CR or j == k:
                ui[j] = vi[j]
            else:
                ui[j] = self.population[i][j]
        ui[0:6] = np.clip(ui[0:6], 0, 255)
        ui[6] = np.clip(ui[6], 2, 32)
        ui[7] = int(np.clip(ui[7], 0, 1))
        return ui

    def selectionOperation(self, i, ui):
        fit_new = self.evaluate(ui)
        fit_old = self.fitness[i, 0]
        if fit_new > fit_old:
            return ui, fit_new
        else:
            return self.population[i], fit_old

    def solve(self):
        # 初始化
        self.population = []
        for _ in range(self.sizepop):
            self.population.append(self._random_chrom())

        for i in range(self.sizepop):
            self.fitness[i] = self.evaluate(self.population[i])

        best_idx = np.argmax(self.fitness)
        self.best = self.population[best_idx].copy()
        self.trace[0, 0] = float(self.fitness[best_idx, 0])
        self.trace[0, 1] = float(np.mean(self.fitness))

        # 进化
        for t in range(1, self.MAXGEN):
            elite = self.population[np.argmax(self.fitness)].copy()
            for i in range(self.sizepop):
                vi = self.mutationOperation(i)
                ui = self.crossoverOperation(i, vi)
                self.population[i], self.fitness[i, 0] = self.selectionOperation(i, ui)

            self.population[0] = elite
            self.fitness[0] = self.evaluate(self.population[0])

            best_idx = np.argmax(self.fitness)
            cur_best = self.population[best_idx].copy()
            cur_fit = float(self.fitness[best_idx, 0])
            if cur_fit > self.trace[t - 1, 0]:
                self.best = cur_best.copy()

            self.trace[t, 0] = cur_fit
            self.trace[t, 1] = float(np.mean(self.fitness))

            self.effective_gens = t + 1  # ★ 记录实际代数

        # ===== 生成最优条纹图，用“形状效果图”为底图 =====
        color_a = tuple(int(np.clip(v, 0, 255)) for v in self.best[0:3])
        color_b = tuple(int(np.clip(v, 0, 255)) for v in self.best[3:6])
        stripe_width = int(np.clip(self.best[6], 2, 32))
        direction = 'vertical' if int(self.best[7]) % 2 == 0 else 'horizontal'

        pattern_patch = generate_striped_patch(self.mask, color_a, color_b, stripe_width, direction)

        if self.base_img_uint8 is not None:
            base_img = self.base_img_uint8.copy()
        else:
            ori_img = self.infrared_ori[0].cpu().detach().numpy()
            base_img = (ori_img * 255).astype(np.uint8).transpose(1, 2, 0)

        adv_x_255 = apply_patch_on_image(base_img, pattern_patch, self.mask)

        # ===== bbox 口径评估（与主程序一致） =====
        p_shape  = float(self.prob_baseline)
        p0_full  = float(getattr(self, "p0_full", p_shape))
        p_final_raw = _infer_prob_for_bbox_from_uint8(
            adv_x_255, self.threat_infrared_model, self.target_bbox, pad_ratio=0.30
        )

        EPS = 1e-6
        no_det_final = (not np.isfinite(p_final_raw)) or (p_final_raw <= 0.0)
        p_final_show = EPS if no_det_final else float(p_final_raw)
        p_final_str  = "ND" if no_det_final else f"{p_final_raw:.4f}"

        # 单调保真：未优于形状 → 仅保存 try 图
        if (not no_det_final) and (p_final_show >= p_shape - 1e-6):
            try_path = os.path.join(self.final_dir, f'{self.img_name}_pattern_try.png')
            Image.fromarray(adv_x_255).save(try_path, quality=99)
            print(f"[Pattern] No improvement over shape; keep shape result. (p_shape={p_shape:.4f}, p_final={p_final_str})")
            print(f"[Pattern] Try saved: {try_path}")
            self.p_final_bbox = float(p_shape)
            self.colour_improved = False
            return

        # 优于形状 → 保存最终
        final_path = os.path.join(self.final_dir, f'{self.img_name}_final_pattern.png')
        Image.fromarray(adv_x_255).save(final_path, quality=99)
        self.p_final_bbox = float(p_final_show)
        self.colour_improved = True

        if p0_full > EPS:
            abs_delta = (p_final_show - p0_full) / p0_full * 100.0
            abs_txt = f"Δp_total={abs_delta:+.2f}% (vs p0)"
        else:
            abs_txt = "Δp_total=NA (p0≈0)"

        if p_shape > EPS:
            rel_delta = (p_final_show - p_shape) / p_shape * 100.0
            rel_txt = f"Δp_colour={rel_delta:+.2f}% (vs shape)"
        else:
            rel_txt = "Δp_colour=NA (p_shape≈0)"

        print(f"[Pattern] Result | p_shape={p_shape:.4f} → p_final={p_final_str} | {abs_txt}  {rel_txt}")
        print(f"[Pattern] Saved: {final_path}")