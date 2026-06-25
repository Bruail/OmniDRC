# Copyright 2022 CircuitNet. All rights reserved.

import mmcv
import numpy as np
import torch
import cv2

class Flip:
    _directions = ['horizontal', 'vertical']

    def __init__(self, keys=['feature', 'label'], flip_ratio=0.5, direction='horizontal', **kwargs):
        if direction not in self._directions:
            raise ValueError(f'Direction {direction} is not supported.'
                             f'Currently support ones are {self._directions}')
        self.keys = keys
        self.flip_ratio = flip_ratio
        self.direction = direction

    def __call__(self, results):
        flip = np.random.random() < self.flip_ratio

        if flip:
            for key in self.keys:
                if isinstance(results[key], list):
                    for v in results[key]:
                        mmcv.imflip_(v, self.direction)
                else:
                    mmcv.imflip_(results[key], self.direction)

        return results


class Rotation:
    def __init__(self, keys=['feature', 'label'], axis=(0,1), rotate_ratio=0.5, **kwargs):
        self.keys = keys
        self.axis = {k:axis for k in keys} if isinstance(axis, tuple) else axis
        self.rotate_ratio = rotate_ratio
        self.direction = [0, -1, -2, -3]

    def __call__(self, results):
        rotate = np.random.random() < self.rotate_ratio

        if rotate:
            rotate_angle = self.direction[int(np.random.random()/(10.0/3.0))+1]
            for key in self.keys:
                if isinstance(results[key], list):
                    for v in results[key]:
                        results[key] = np.ascontiguousarray(np.rot90(v, rotate_angle, axes=self.axis[key]))
                else:
                    results[key] = np.ascontiguousarray(np.rot90(results[key], rotate_angle, axes=self.axis[key]))

        return results


class AddGaussianNoise:
    """在特征图上添加高斯噪声"""
    def __init__(self, keys=['feature'], mean=0., std=0.01, p=0.5, **kwargs):
        self.keys = keys
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, results):
        if np.random.rand() > self.p:
            return results

        for key in self.keys:
            # 确保数据是浮点类型以便于计算
            feature = results[key].astype(np.float32)
            # 生成与特征图同样形状的高斯噪声
            noise = np.random.normal(self.mean, self.std, feature.shape).astype(np.float32)
            # 添加噪声并确保结果在合理范围内 (例如 0-1)
            results[key] = np.clip(feature + noise, 0, 1)
        return results


class GaussianBlur:
    """对特征图进行高斯模糊"""
    def __init__(self, keys=['feature'], kernel_size_range=(3, 7), p=0.5, **kwargs):
        self.keys = keys
        # 确保核大小是奇数
        self.kernel_sizes = [i for i in range(kernel_size_range[0], kernel_size_range[1] + 1) if i % 2 != 0]
        self.p = p

    def __call__(self, results):
        if np.random.rand() > self.p or not self.kernel_sizes:
            return results

        kernel_size = np.random.choice(self.kernel_sizes)
        for key in self.keys:
            img = results[key]
            # cv2.GaussianBlur可以直接处理多通道图像，无需循环
            results[key] = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
        return results


class RandomErasing:
    """在特征图上随机擦除一个矩形区域"""
    def __init__(self, keys=['feature'], p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3), value=0, **kwargs):
        self.keys = keys
        self.p = p
        self.scale = scale
        self.ratio = ratio
        self.value = value

    def __call__(self, results):
        if np.random.rand() > self.p:
            return results

        for key in self.keys:
            img = results[key].copy()  # 使用副本以避免修改原始数据
            h, w, c = img.shape
            area = h * w

            for _ in range(10):  # 尝试10次找到合适的擦除区域
                erase_area = np.random.uniform(self.scale[0], self.scale[1]) * area
                aspect_ratio = np.random.uniform(self.ratio[0], self.ratio[1])

                erase_h = int(round(np.sqrt(erase_area * aspect_ratio)))
                erase_w = int(round(np.sqrt(erase_area / aspect_ratio)))

                if erase_w < w and erase_h < h:
                    x1 = np.random.randint(0, w - erase_w)
                    y1 = np.random.randint(0, h - erase_h)
                    img[y1:y1 + erase_h, x1:x1 + erase_w, :] = self.value
                    results[key] = img
                    break
        return results


class RandomBrightnessContrast:
    """随机调整特征图的亮度和对比度"""
    def __init__(self, keys=['feature'], brightness_limit=0.1, contrast_limit=0.1, p=0.5, **kwargs):
        self.keys = keys
        self.brightness_limit = brightness_limit
        self.contrast_limit = contrast_limit
        self.p = p

    def __call__(self, results):
        if np.random.rand() > self.p:
            return results

        alpha = 1.0 + np.random.uniform(-self.contrast_limit, self.contrast_limit)
        beta = np.random.uniform(-self.brightness_limit, self.brightness_limit)

        for key in self.keys:
            img = results[key].astype(np.float32)
            # 注意要clip，防止数值超出常用范围，例如 [0, 1]
            results[key] = np.clip(alpha * img + beta, 0, 1.0)
        return results