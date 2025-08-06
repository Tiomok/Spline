import csv
import os
import numpy as np
import random
import copy
import matplotlib
import pandas as pd

matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
import math
#from attack_utils.spline import spline_multi_mask, get_multi_mask,spline_multi_mask_three_curves
from attack_utils.spline import spline_multi_mask, get_multi_mask
import cv2
import torch
import torch.nn as nn 
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from yolov5.detect_infrared import detect_infrared
# from yolov3.detect_visible import detect_visible



#tmp_dir_vis = r'D:\Python\attack\Cross-modal_Patch_Attack\result\test_visible_folder'
mask_dir = r'D:\Python\attack\Cross-modal_Patch_Attack\result\INRIA\mask_save'
#生成掩码位置
final_dir = r'D:\Python\attack\Cross-modal_Patch_Attack\result\INRIA\final'
#输出结果目录
tmp_dir_inf = r'D:\Python\attack\Cross-modal_Patch_Attack\result\INRIA\test_infrared_folderNir'
# 中途迭代补丁的图片
optimical_dir = r'D:\Python\attack\Cross-modal_Patch_Attack\result\INRIA\optimical'
#中途迭代掩码mask的图片(单轮最佳)

trans = transforms.Compose([transforms.ToTensor(),])
content_inf = 1 #未使用作废
content_vis = 1 #控制掩膜颜色

def ifcross(p1, p2, p, px, py):
    d1 = (p1[0]-px)*(p[1]-py) - (p1[1]-py)*(p[0]-px)
    d2 = (p2[0]-px)*(p[1]-py) - (p2[1]-py)*(p[0]-px)
    if d1 * d2 < 0:
        return False
    else:
        return True

def compute_dis(p, px, py):
    dis = pow(pow(p[0]-px, 2) + pow(p[1]-py, 2), 0.5)
    return dis

def GrieFunc(vardim, x, infrared_ori, threat_infrared_model, prob_ori_infrared, img_name, step_number, h, w):
    state = []
    p1 = []
    p2 = []
    # p3 = []
    length = int(len(x)/2)
    for i in range(length):
        if i % 2 == 0:
            p1.append([x[i], x[i+1]])
    for i in range(length, 2*length):
        if i % 2 == 0:
            p2.append([x[i], x[i+1]])
    # for i in range(length, 2*length):
    #     if i % 2 == 0:
    #         p3.append([x[i], x[i+1]])
    state.append(p1)
    state.append(p2)
    # state.append(p3)
    mask = spline_multi_mask(state, h, w)
    # print(mask)
    len_x = len(mask)
    len_y = len(mask[0])

    # obtain the mask
    mask = trans(mask)
    mask = mask[0].cpu().detach().numpy()
    mask = (mask.astype(np.float32) * 255).astype(np.uint8)
    mask = Image.fromarray(mask)
    #mask_path = mask_dir + '/{}.png'.format(step_number)   #修改路径不匹配
    mask_path = os.path.join(mask_dir, f'{step_number}.png')
    os.makedirs(os.path.dirname(mask_path), exist_ok=True)
    mask.save(mask_path, quality = 99)
    mask = cv2.imread(mask_path)


    gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY_INV)
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(mask, contours, -1, (0, 0, 0), thickness=-1)
    #cv2.imwrite(mask_dir+'/{}.png'.format(step_number), mask)   #修改路径不匹配
    save_path = os.path.join(mask_dir, f'{step_number}.png')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, mask)

    # cast mask upon infrared images
    fig = mask_dir +'/{}.png'.format(step_number)
    mask = cv2.imread(fig, cv2.IMREAD_GRAYSCALE)  # (H, W)
    mask = (mask > 0).astype(np.uint8)  # 二值化，变为 0 和 1
    mask = 1 - mask                     # 反转 0 和 1

    # 调整维度：确保最终为 (1, 3, 640, 480)
    h, w = infrared_ori.shape[2], infrared_ori.shape[3]  # 获取原图尺寸
    mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)  # 强制 resize 保证一致

    # 转换为 PyTorch tensor
    mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    mask = mask.repeat(1, 3, 1, 1).to(infrared_ori.device)  # (1, 3, H, W)

    # 与原图融合
    x_adv = infrared_ori * (1 - mask) + mask * content_inf
    # print(x_adv)
    adv_final = x_adv[0].cpu().detach().numpy()#提取第一个通道并转化为numpy数组
    adv_final = (adv_final * 255).astype(np.uint8)#调整维度数组
    adv_x_255 = np.transpose(adv_final, (1, 2, 0))
    adv_sample = Image.fromarray(adv_x_255) #创建PIL image对象进行后续保存
    #save_path = tmp_dir_inf + '/{}.png'.format(step_number) #修改路径不匹配
    # save_path = os.path.join(tmp_dir_inf, f'{step_number}.png')
    save_path = os.path.join(tmp_dir_inf, f'{img_name}_step{step_number}.png')  #避免重复
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    adv_sample.save(save_path, quality=99)

    # r_attack
    intermediate_path = os.path.join(tmp_dir_inf, f'{img_name}_step{step_number}.png')
    with open(intermediate_path, 'rb') as fig:
        sample = Image.open(fig)
        infrared_input = trans(sample)
        infrared_ori = torch.stack([infrared_input]) # N C H W
        infrared_det = F.interpolate(infrared_ori, (1280, 1280), mode='bilinear', align_corners=False) # 采用双线性插值将不同大小图片上/下采样到统一大小
        bbox, prob_infrared = detect_infrared(threat_infrared_model, infrared_det)


    print("原始的检测置信度：{} 扰动后的置信度：{}".format(prob_ori_infrared,prob_infrared))


    r_inf = math.exp((prob_ori_infrared - prob_infrared)/(prob_ori_infrared/2))

    r_attack = r_inf
    # 添加之后的值：
    dis_inf = float((prob_ori_infrared - prob_infrared)/(prob_ori_infrared-0.5))
    # dis_vis = float((prob_ori_visible - prob_visible) / (prob_ori_visible - 0.7))
    dis_to_success = dis_inf
    if (prob_ori_infrared - prob_infrared < 0):
        r_attack = 0
        dis_to_success=0
    print('各个种子的值的：%f,%f,%f' %(r_attack,dis_to_success,dis_inf))
    return r_attack, dis_to_success, dis_inf


class DEIndividual:

    '''
    差分进化算法的个体
    '''

    def __init__(self,  vardim, points):
        '''
        vardim: dimension of variables
        bound: boundaries of variables
        '''
        self.vardim = vardim
        self.points = points
        self.fitness = 0.
        self.distance = 0.
        self.dis_inf = 0.
        self.dis_vis = 0.

    def generate(self):
        '''
        生成随机染色体进行差分进化算法
        '''
        len = self.vardim
        self.chrom = np.zeros(len)
        for i in range(0, len):
            self.chrom[i] = self.points[i] + np.random.randint(-3, 3)
        # print(self.chrom)
                        

    def calculateFitness(self, infrared_ori, threat_infrared_model, prob_ori_infrared, img_name, step_number, h, w):
        '''
        calculate the fitness of the chromsome
        '''
        self.fitness, self.distance, self.dis_inf, = GrieFunc(
            self.vardim, self.chrom, infrared_ori, threat_infrared_model, prob_ori_infrared, img_name, step_number, h, w)

class DifferentialEvolutionAlgorithm:

    '''

    The class for differential evolution algorithm
    '''

    # def __init__(self, sizepop, vardim, points, eq_points, circle, region, infrared_ori, visible_ori, threat_infrared_model, threat_visible_model, prob_ori_infrared,\
    #      prob_ori_visible, img_name, MAXGEN, params, h, w):

    # def __init__(self, sizepop, vardim, points, eq_points, circle, region, infrared_ori,
    #                  threat_infrared_model, threat_visible_model, prob_ori_infrared, img_name, MAXGEN, params, h, w):

    def __init__(self, sizepop, vardim, points, eq_points, circle, region, infrared_ori,
                 threat_infrared_model, prob_ori_infrared, img_name, MAXGEN, params, h, w):
        '''
        sizepop: population sizepop
        vardim: 变量的维度
        bound: boundaries of variables
        MAXGEN: termination condition
        param: algorithm required parameters, it is a list which is consisting of [crossover rate CR, scaling factor F]
        '''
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
        # self.visible_ori = visible_ori
        self.threat_infrared_model = threat_infrared_model
        # self.threat_visible_model = threat_visible_model
        self.prob_ori_infrared = prob_ori_infrared
        # self.prob_ori_visible = prob_ori_visible
        self.img_name = img_name
        self.step_number = 0
        self.h = h
        self.w = w

    def initialize(self):
        '''
        initialize the population
        '''
        for i in range(0, self.sizepop):
            ind = DEIndividual(self.vardim, self.points)
            ind.generate()
            self.population.append(ind)

    def evaluate(self, x):
        '''
        evaluation of the population fitnesses
        '''
        # x.calculateFitness(self.infrared_ori, self.visible_ori, self.threat_infrared_model, self.threat_visible_model, self.prob_ori_infrared,\
        #      self.prob_ori_visible, self.img_name, self.step_number, self.h, self.w)
        x.calculateFitness(self.infrared_ori, self.threat_infrared_model,
                           self.prob_ori_infrared, self.img_name, self.step_number, self.h, self.w)
    def solve(self):
        '''
        evolution process of differential evolution algorithm
        '''
        self.step_number = 0
        self.t = 0
        self.initialize()
        for i in range(0, self.sizepop):
            self.evaluate(self.population[i])
            self.step_number += 1
            self.fitness[i] = self.population[i].fitness

        best = np.max(self.fitness)
        bestIndex = np.argmax(self.fitness)
        self.best = copy.deepcopy(self.population[bestIndex])
        self.avefitness = np.mean(self.fitness)
        self.trace[self.t, 0] = self.best.fitness
        self.trace[self.t, 1] = self.avefitness
        # print("Generation %d: optimal function value is: %f; distance to success is %f; average function value is %f" % (
        #     self.t, self.trace[self.t, 0], self.best.distance, self.trace[self.t, 1]))# t迭代次数 trace 0，1  0是存储的是距离成功距离，1是平均适应度
        print("Generation %d: optimal function value is: %f; distance to success is %f" % (
            self.t, self.trace[self.t, 0], self.best.distance))# t迭代次数 trace 0，1  0是存储的是距离成功距离，1是平均适应度
        print("dis_inf:{}".format(self.best.dis_inf))

        x = self.best.chrom
        state = []
        p1 = []
        p2 = []
        # p3 = []
        length = int(len(x)/2)
        for i in range(length):
            if i % 2 == 0:
                p1.append([x[i], x[i+1]])
        for i in range(length, 2*length):
            if i % 2 == 0:
                p2.append([x[i], x[i+1]])
        # for i in range(length, 2*length):
        #     if i % 2 == 0:
        #         p3.append([x[i], x[i+1]])
        state.append(p1)
        state.append(p2)
        # state.append(p3)
        mask = spline_multi_mask(state, self.h, self.w)

        # obtain the mask
        mask = trans(mask)
        mask = mask[0].cpu().detach().numpy().astype(np.float32)
        mask = (mask * 255).astype(np.uint8)
        mask = Image.fromarray(mask)
        #mask_path = optimical_dir + '/{}_{}.png'.format(self.img_name, self.t) #修改路径不匹配
        mask_path = os.path.join(optimical_dir, f'{self.img_name}_{self.t}.png')
        os.makedirs(os.path.dirname(mask_path), exist_ok=True)
        mask.save(mask_path, quality = 99)
        mask = cv2.imread(mask_path)
        gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        ret, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY_INV)
        contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(mask, contours, -1, (0, 0, 0), thickness=-1)
        
        while (self.t < self.MAXGEN - 1):
            self.t += 1
            for i in range(0, self.sizepop):
                vi = self.mutationOperation(i)                                                                                                                             
                ui = self.crossoverOperation(i, vi)
                xi_next = self.selectionOperation(i, ui)
                self.population[i] = xi_next
            for i in range(0, self.sizepop):
                self.fitness[i] = self.population[i].fitness
            best = np.max(self.fitness)
            bestIndex = np.argmax(self.fitness)
            if best > self.best.fitness:
                self.best = copy.deepcopy(self.population[bestIndex])
                # self.save_mask(self.best.chrom)
            self.avefitness = np.mean(self.fitness)
            self.trace[self.t, 0] = self.best.fitness
            self.trace[self.t, 1] = self.avefitness
            print("Generation %d: optimal function value is: %f; distance to success is %f; average function value is %f" % (
                self.t, self.trace[self.t, 0], self.best.distance, self.trace[self.t, 1]))
            print("dis_inf:{}".format(self.best.dis_inf))
            if self.best.fitness >= math.exp(2) or self.t == self.MAXGEN - 1:
                x = self.best.chrom
                state = []
                p1 = []
                p2 = []
                # p3 = []
                length = int(len(x)/2)
                for i in range(length):
                    if i % 2 == 0:
                        p1.append([x[i], x[i+1]])
                for i in range(length, 2*length):
                    if i % 2 == 0:
                        p2.append([x[i], x[i+1]])
                # for i in range(length, 2 * length):
                #     if i % 2 == 0:
                #         p3.append([x[i], x[i + 1]])
                state.append(p1)
                state.append(p2)
                # 最终值只与self.best.chrom有关联
                # state.append(p3)
                mask = spline_multi_mask(state, self.h, self.w)
                # obtain the mask
                mask = trans(mask)
                mask = mask[0].cpu().detach().numpy().astype(np.float32)
                mask = (mask * 255).astype(np.uint8)
                mask = Image.fromarray(mask)
                mask_path = mask_dir + '/{}.png'.format(self.img_name)
                mask.save(mask_path, quality = 99)

                mask = cv2.imread(mask_path)
                gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
                ret, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY_INV)
                contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(mask, contours, -1, (0, 0, 0), thickness=-1)
                cv2.imwrite(mask_dir+'/{}.png'.format(self.img_name), mask)

                # cast mask upon infrared images
                fig = mask_dir +'/{}.png'.format(self.img_name)
                mask = cv2.imread(fig, cv2.IMREAD_GRAYSCALE)
                mask = (mask > 0).astype(np.uint8)  # 二值化，变为 0 和 1
                mask = 1 - mask                     # 反转 0 和 1

                # 调整维度：确保最终为 (1, 3, 640, 480)
                h, w = self.infrared_ori.shape[2], self.infrared_ori.shape[3]  # 获取原图尺寸
                mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)  # 强制 resize 保证一致

                # 转换为 PyTorch tensor
                mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                mask = mask.repeat(1, 3, 1, 1).to(self.infrared_ori.device)  # (1, 3, H, W)

                # 与原图融合
                x_adv = self.infrared_ori * (1 - mask) + mask * content_inf
                adv_final = x_adv[0].cpu().detach().numpy()
                adv_final = (adv_final * 255).astype(np.uint8)
                adv_x_255 = np.transpose(adv_final, (1, 2, 0))
                adv_sample = Image.fromarray(adv_x_255)
                #save_path = final_dir + '/infrared_{}_{}.png'.format(self.img_name, self.best.fitness)  #修改路径不匹配
                save_path = os.path.join(final_dir, f'infrared_{self.img_name}_{self.best.fitness}.png')
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                adv_sample.save(save_path, quality=99)

                with open(final_dir + '/infrared_{}_{}.png'.format(self.img_name, self.best.fitness), 'rb') as fig:
                    sample = Image.open(fig)
                    infrared_input = trans(sample)
                    infrared_ori = torch.stack([infrared_input]) # N C H W
                    infrared_det = F.interpolate(infrared_ori, (1280, 1280), mode='bilinear', align_corners=False) # 采用双线性插值将不同大小图片上/下采样到统一大小
                    _, prob_infrared = detect_infrared(self.threat_infrared_model, infrared_det)  

                os.rename(final_dir + '/infrared_{}_{}.png'.format(self.img_name, self.best.fitness), final_dir + '/infrared_{}_{}_{}.png'.format(self.img_name, self.t, prob_infrared))
                break

        print("Optimal function value is: %f; " %\
              self.trace[self.t, 0])
        print ('Optimal solution is:')
        print (self.best.chrom)
        # self.printResult()

    def selectionOperation(self, i, ui):
        '''
        selection operation for differential evolution algorithm
        '''
        xi_next = copy.deepcopy(self.population[i])
        xi_next.chrom = ui
        self.evaluate(xi_next)
        self.step_number += 1
        if xi_next.fitness > self.population[i].fitness:
            # print("change")
            return xi_next
        else:
            # print("no change")
            return self.population[i]

    def crossoverOperation(self, i, vi):
        '''
        crossover operation for differential evolution algorithm
        '''
        px_1, py_1, px_2, py_2 = self.circle[0], self.circle[1], self.circle[2], self.circle[3]
        y_low, y_high, x_left, x_right = self.region[0], self.region[1], self.region[2], self.region[3]
        limit_line = (px_1 + px_2) / 2
        k = np.random.randint(0, self.vardim - 1)
        ui = np.zeros(self.vardim)
        for j in range(0, int(self.vardim/2)):
            if j % 2 == 0:
                dis = compute_dis([vi[j], vi[j + 1]], px_1, py_1)
                pick = random.random()
                if (pick < self.params[0] or j == k) and (ifcross(self.eq_points[0][j // 2], self.eq_points[0][j // 2 + 1], [vi[j], vi[j+1]], px_1, py_1) ==False \
                and dis > 3 and vi[j] >  y_low and vi[j] < limit_line and vi[j+1] > x_left and vi[j+1] < x_right):
                    ui[j] = vi[j]
                    ui[j + 1] = vi[j + 1]
                else:
                    ui[j] = self.population[i].chrom[j]
                    ui[j + 1] = self.population[i].chrom[j+1]
        for j in range(int(self.vardim/2) ,int(self.vardim)):
            if j % 2 == 0:
                dis = compute_dis([vi[j], vi[j + 1]], px_1, py_1)
                pick = random.random()
                if (pick < self.params[0] or j == k) and (ifcross(self.eq_points[1][(j - self.vardim // 2) // 2], self.eq_points[1][(j - self.vardim // 2) // 2 + 1], [vi[j], vi[j+1]], px_2, py_2) ==False \
                and dis > 3 and vi[j] >  limit_line and vi[j] < y_high and vi[j+1] > x_left and vi[j+1] < x_right):
                    ui[j] = vi[j]
                    ui[j + 1] = vi[j + 1]
                else:
                    ui[j] = self.population[i].chrom[j]
                    ui[j + 1] = self.population[i].chrom[j+1]
                    
        return ui

    def mutationOperation(self, i):
        '''
        mutation operation for differential evolution algorithm
        '''
        a = np.random.randint(0, self.sizepop - 1)
        while a == i:
            a = np.random.randint(0, self.sizepop - 1)
        b = np.random.randint(0, self.sizepop - 1)
        while b == i or b == a:
            b = np.random.randint(0, self.sizepop - 1)
        c = np.random.randint(0, self.sizepop - 1)
        while c == i or c == b or c == a:
            c = np.random.randint(0, self.sizepop - 1)
        vi = self.population[c].chrom + self.params[1] * \
            (self.population[a].chrom - self.population[b].chrom)
        return vi

    def printResult(self,file_number):
        '''
        plot the result of the differential evolution algorithm
        '''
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
        os.makedirs(save_path, exist_ok=True) #自动创建目录（如果不存在）
        save_path = os.path.join(save_path, f'{file_number}_plot.png')
        plt.savefig(save_path)
        plt.clf()

