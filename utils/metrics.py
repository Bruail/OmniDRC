# Copyright 2022 CircuitNet. All rights reserved.

from functools import wraps
from inspect import getfullargspec

import os
import os.path as osp
import cv2
import numpy as np
import torch
import multiprocessing as mul
import uuid
import psutil
import time
import csv
from sklearn.metrics import accuracy_score, roc_curve, confusion_matrix
from scipy.interpolate import make_interp_spline
from functools import partial
from mmcv import scandir
import pandas as pd

from tqdm import tqdm

from scipy.stats import wasserstein_distance
from skimage.metrics import normalized_root_mse
import math
import utils.metrics as metrics

__all__ = ['psnr', 'ssim', 'nrms', 'emd', 'pearson', 'spearman', 'kendall', 'tpr_metric', 'fpr_metric', 'accuracy_metric']


def mkdir_or_exist(dir_name, mode=0o777):
    if dir_name == '':
        return
    dir_name = osp.expanduser(dir_name)
    os.makedirs(dir_name, mode=mode, exist_ok=True)


def input_converter(apply_to=None):
    def input_converter_wrapper(old_func):
        @wraps(old_func)
        def new_func(*args, **kwargs):
            args_info = getfullargspec(old_func)
            args_to_cast = args_info.args if apply_to is None else apply_to
            new_args = []
            if args:
                arg_names = args_info.args[:len(args)]
                for i, arg_name in enumerate(arg_names):
                    if arg_name in args_to_cast:
                        new_args.append(tensor2img(args[i]))
                    else:
                        new_args.append(args[i])
            return old_func(*new_args)
        return new_func
    return input_converter_wrapper


@input_converter(apply_to=('img1', 'img2'))
def psnr(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')
    img1, img2 = img1.astype(np.float32), img2.astype(np.float32)
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
    mse_value = np.mean((img1 - img2)**2)
    if mse_value == 0:
        return float('inf')
    return 20. * np.log10(255. / np.sqrt(mse_value))


def _ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) *
                (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                       (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


@input_converter(apply_to=('img1', 'img2'))
def ssim(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
    ssims = []
    for i in range(img1.shape[2]):
        ssims.append(_ssim(img1[..., i], img2[..., i]))
    return np.array(ssims).mean()


@input_converter(apply_to=('img1', 'img2'))
def nrms(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
    nrmse_value = normalized_root_mse(img1.flatten(), img2.flatten(), normalization='min-max')
    if math.isinf(nrmse_value):
        return 0.05
    return nrmse_value


def get_histogram(img):
    h, w = img.shape
    hist = [0.0] * 256
    for i in range(h):
        for j in range(w):
            hist[img[i, j]] += 1
    return np.array(hist) / float(h * w)


def normalize_exposure(img):
    img = img.astype(int)
    hist = get_histogram(img)
    cdf = np.array([sum(hist[:i+1]) for i in range(len(hist))])
    sk = np.uint8(255 * cdf)
    height, width = img.shape
    normalized = np.zeros_like(img)
    for i in range(0, height):
        for j in range(0, width):
            normalized[i, j] = sk[img[i, j]]
    return normalized.astype(int)


@input_converter(apply_to=('img1', 'img2'))
def emd(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
    # change here
    img1 = normalize_exposure(np.squeeze(img1, axis=2))
    img2 = normalize_exposure(np.squeeze(img2, axis=2))
    hist_1 = get_histogram(img1)
    hist_2 = get_histogram(img2)
    emd_value = wasserstein_distance(hist_1, hist_2)
    return emd_value


def tpr(tp, fn):
    return tp/(tp+fn)

def fpr(fp, tn):
    return fp/(fp+tn)

def precision(tp, fp):
    return tp/(tp+fp)

def calculate_all(csv_path):
    tpr_sum_List = []
    fpr_sum_List = []
    precision_sum_List = []
    threshold_remain_list = []
    num = 0
    tpr_sum = 0
    fpr_sum = 0
    precision_sum = 0
    csv_file = open(os.path.join(csv_path), 'r')
    first_flag = False
    for line in csv_file:
        threshold, idx, tn, fp, fn, tp = line.strip().split(',')
        if threshold not in threshold_remain_list:
            if first_flag:
                if num != 0:
                    tpr_sum_List.append(tpr_sum/num)
                    fpr_sum_List.append(fpr_sum/num)
                    precision_sum_List.append(precision_sum/num)
            threshold_remain_list.append(threshold)
            tpr_sum = 0
            fpr_sum = 0
            precision_sum = 0
            num = 0
            first_flag = True
        if int(fp)==0 and int(tn)==0:
            continue
        elif int(tp)==0 and int(fn)==0:
            continue
        elif int(tp)==0 and int(fp)==0:
            continue
        else:
            tpr_sum += tpr(int(tp), int(fn))
            fpr_sum += fpr(int(fp), int(tn))
            precision_sum += precision(int(tp), int(fp))
            num += 1
    if num != 0:
        tpr_sum_List.append(tpr_sum/num)
        fpr_sum_List.append(fpr_sum/num)
        precision_sum_List.append(precision_sum/num)
    return tpr_sum_List, fpr_sum_List, precision_sum_List


def calculated_score(threshold_idx=None, temp_path=None, label_path=None, prediction_path=None, threshold_label=None,
                     preds=None):
    file = open(os.path.join(temp_path, f'tpr_fpr_{threshold_idx}.csv'), 'w')
    f_csv = csv.writer(file, delimiter=',')
    for idx, pred_filename in enumerate(tqdm(preds, desc=f"Threshold {threshold_idx:.2f}", leave=False)):
        try:
            target_test = np.load(os.path.join(label_path, pred_filename)).ravel()
            prediction_file_path = os.path.join(prediction_path, pred_filename)
            target_probabilities = np.load(prediction_file_path).ravel()
            target_test = (target_test >= threshold_label).astype(int)
            target_probabilities = (target_probabilities >= threshold_idx).astype(int)
            tn, fp, fn, tp = confusion_matrix(target_test, target_probabilities, labels=[0, 1]).ravel()
            f_csv.writerow([str(threshold_idx)] + [str(i) for i in [idx, tn, fp, fn, tp]])
        except Exception as e:
            print(f"Skipping {pred_filename} for threshold {threshold_idx} due to error: {e}")
    file.close()


def multi_process_score(out_name=None, threshold=0.0, label_path=None, save_path=None):
    prediction_path = save_path
    uid, temp_path = str(uuid.uuid4()).replace('-', ''), f'./{str(uuid.uuid4()).replace("-", "")}'
    os.makedirs(temp_path, exist_ok=True)

    with mul.Pool(os.cpu_count()) as pool:
        preds = scandir(prediction_path, suffix='npy', recursive=True)
        preds = [v for v in preds]
        threshold_list = np.linspace(0, 1, endpoint=False, num=200)

        parital_func = partial(calculated_score, temp_path=temp_path, label_path=label_path,
                               prediction_path=prediction_path, threshold_label=threshold, preds=preds)

        list(tqdm(pool.imap(parital_func, threshold_list), total=len(threshold_list), desc="Calculating ROC scores"))

    with open(os.path.join(temp_path, out_name), 'w') as outfile:
        for list_i in threshold_list:
            fname = os.path.join(temp_path, f'tpr_fpr_{list_i}.csv')
            if os.path.exists(fname):
                with open(fname, 'r') as infile:
                    outfile.write(infile.read())

    final_dest_path = os.path.dirname(prediction_path)
    if os.path.exists(os.path.join(final_dest_path, out_name)): os.remove(os.path.join(final_dest_path, out_name))
    os.system(f'mv {os.path.join(temp_path, out_name)} {final_dest_path}')
    os.system(f'rm -rf {temp_path}')

'''
def calculated_score(threshold_idx=None,
                     temp_path=None,
                     label_path=None,
                     save_path=None,
                     threshold_label=None,
                     preds=None):
    file = open(os.path.join(temp_path, f'tpr_fpr_{threshold_idx}.csv'),'w')
    f_csv = csv.writer(file, delimiter=',')
    for idx, pred in enumerate(preds):
        target_test = np.load(os.path.join(label_path, pred)).reshape(-1)
        target_probabilities = np.load(os.path.join(save_path, 'test_result', pred)).reshape(-1)
        target_test[target_test>=threshold_label] = 1
        target_test[target_test<threshold_label] = 0
        target_probabilities[target_probabilities>=threshold_idx] = 1
        target_probabilities[target_probabilities<threshold_idx] = 0
        if np.sum(target_probabilities == 0)==0 and np.sum(target_test == 0)==0:
            tp = 256*256
            tn, fn, fp = 0,0,0
        elif np.sum(target_probabilities == 1)==0 and np.sum(target_test == 1)==0:
            tn = 256*256
            tp, fn, fp = 0,0,0
        else:
            tn, fp, fn, tp = confusion_matrix(target_test, target_probabilities).ravel()
        f_csv.writerow([str(threshold_idx)]+[str(i) for i in [idx, tn, fp, fn, tp]])
    print(f'{threshold_idx}-done')

def multi_process_score(out_name=None, threshold=0.0, label_path=None, save_path=None):
    uid = str(uuid.uuid4())
    suid = ''.join(uid.split('-'))
    temp_path = f'./{suid}'
    psutil.cpu_percent(None)
    time.sleep(0.5)
    pool = mul.Pool(int(mul.cpu_count()*(1-psutil.cpu_percent(None)/100.0)))
    preds = scandir(os.path.join(save_path, 'test_result'), suffix='npy', recursive=True)
    preds = [v for v in preds]
    if not os.path.exists(temp_path):
        os.makedirs(temp_path)
    threshold_list = np.linspace(0, 1, endpoint=False, num=200)
    calculated_score_parital = partial(calculated_score, temp_path=temp_path,
                                        label_path=label_path, save_path=save_path, threshold_label=threshold, preds=preds)
    rel = pool.map(calculated_score_parital, threshold_list)
    print(f'{suid}')
    for list_i in threshold_list:
        fr = open(os.path.join(temp_path, f'tpr_fpr_{list_i}.csv'),'r').read()
        with open(os.path.join(temp_path, f'{out_name}'), 'a') as f:
            f.write(fr)
        f.close()
    print('copying')
    os.system('cp {} {}'.format(os.path.join(temp_path, f'{out_name}'), os.path.join(os.path.join(os.getcwd(), save_path), f'{out_name}')))
    print('remove temp files')
    os.system(f'rm -rf {temp_path}')
'''
def get_sorted_list(fpr_sum_List, tpr_sum_List):
    fpr_list = []
    tpr_list = []
    for i, j in zip(fpr_sum_List, tpr_sum_List):
        if i not in fpr_list:
            fpr_list.append(i)
            tpr_list.append(j)
    fpr_list.reverse()
    tpr_list.reverse()
    fpr_list, tpr_list = zip(*sorted(zip(fpr_list, tpr_list)))
    return fpr_list, tpr_list


def roc_prc(save_path):
    tpr_sum_List, fpr_sum_List, precision_sum_List = calculate_all(os.path.join(os.getcwd(), save_path, 'roc_prc.csv'))
    fpr_list, tpr_list = get_sorted_list(fpr_sum_List, tpr_sum_List)
    fpr_list = list(fpr_list)
    fpr_list.extend([1])
    tpr_list = list(tpr_list)
    tpr_list.extend([1])
    roc_numerator = 0
    for i in range(len(tpr_list)-1):
        roc_numerator += (tpr_list[i] + tpr_list[i+1]) * (fpr_list[i+1] - fpr_list[i]) / 2
    tpr_list, p_list = get_sorted_list(tpr_sum_List, precision_sum_List)
    x_smooth = np.linspace(0, 1, 25)
    y_smooth = make_interp_spline(tpr_list, p_list, k=3)(x_smooth)
    prc_numerator = 0
    for i in range(len(y_smooth)-1):
        prc_numerator += (y_smooth[i] + y_smooth[i+1]) * (x_smooth[i+1] - x_smooth[i]) / 2
    return roc_numerator, prc_numerator

def tensor2img(tensor, out_type=np.uint8, min_max=(0, 1)):
    if not (torch.is_tensor(tensor) or
            (isinstance(tensor, list)
             and all(torch.is_tensor(t) for t in tensor))):
        raise TypeError(
            f'tensor or list of tensors expected, got {type(tensor)}')
    if torch.is_tensor(tensor):
        tensor = [tensor]
    result = []
    for _tensor in tensor:
        _tensor = _tensor.squeeze(0).squeeze(0)
        _tensor = _tensor.float().detach().cpu().clamp_(*min_max)
        _tensor = (_tensor - min_max[0]) / (min_max[1] - min_max[0])
        n_dim = _tensor.dim()
        if n_dim == 3:
            img_np = _tensor.numpy()
            img_np = np.transpose(img_np[:, :, :], (2, 0, 1))
        elif n_dim == 2:
            img_np = _tensor.numpy()[..., None]
        else:
            raise ValueError('Only support 4D, 3D or 2D tensor. '
                             f'But received with dimension: {n_dim}')
        if out_type == np.uint8:
            img_np = (img_np * 255.0).round()
        img_np = img_np.astype(out_type)
        result.append(img_np)
    result = result[0] if len(result) == 1 else result
    return result


def build_metric(metric_name):
    return metrics.__dict__[metric_name.lower()]


def build_roc_prc_metric(threshold=None, dataroot=None, ann_file=None, save_path=None, result_save_path=None, **kwargs):
    """
    构建并计算ROC/PRC指标。
    这个修改版会优先使用由inference.py传递过来的'result_save_path'。
    """
    if not ann_file:
        raise ValueError("'ann_file' is required for ROC calculation.")

    # 获取标签文件夹路径
    with open(ann_file, 'r') as fin:
        label_rel_path = fin.readline().strip().split(',')[-1]
    label_folder_name = os.path.dirname(label_rel_path)  # 获取 'label' 目录
    full_label_path = os.path.join(dataroot, label_folder_name)

    # --- 关键逻辑修正 ---
    # 如果 test.py 传递了 'result_save_path'，就使用它作为预测结果的路径。
    # 否则，才使用旧的回退逻辑。
    prediction_path_to_use = result_save_path
    if prediction_path_to_use is None:
        # 备用逻辑，以防万一
        print("Warning: 'result_save_path' not found in config, falling back to default 'test_result' folder.")
        prediction_path_to_use = os.path.join(save_path, 'test_result')

    print(f"Label path for ROC: {full_label_path}")
    print(f"Prediction path for ROC: {prediction_path_to_use}")

    if not os.path.exists(prediction_path_to_use):
        print(f"Error: Prediction path does not exist: {prediction_path_to_use}")
        return 0.0, 0.0  # 或者 raise FileNotFoundError

    # 将正确的预测路径传递给 multi_process_score
    multi_process_score(
        out_name='roc_prc.csv',
        threshold=threshold,
        label_path=full_label_path,
        # 这里的save_path现在应该是包含.npy文件的目录
        save_path=prediction_path_to_use
    )

    # ROC结果文件会被保存在与预测结果相同的目录的父目录中
    # multi_process_score 会将 roc_prc.csv 复制到 save_path 的父目录
    final_roc_path = os.path.dirname(prediction_path_to_use)
    return roc_prc(final_roc_path)

'''
def build_roc_prc_metric(threshold=None, dataroot=None, ann_file=None, save_path=None, **kwargs):
    if ann_file:
        with open(ann_file, 'r') as fin:
            for line in fin:
                if len(line.strip().split(',')) == 2:
                    feature, label = line.strip().split(',')
                else:
                    label = line.strip().split(',')[-1]
                break
        label_name = label.split('/')[0]
    else:
        raise FileExistsError
    print(os.path.join(dataroot, label_name))
    multi_process_score(out_name='roc_prc.csv', threshold=threshold, label_path=os.path.join(dataroot, label_name), save_path=os.path.join(
        '', save_path))
    return roc_prc(save_path)
'''

# ----------------------- 添加相关指标 -----------------------

# @input_converter(apply_to=('img1', 'img2'))
# def pearson(img1, img2, crop_border=0):
#     """计算 Pearson 相关系数，并将其映射到 [0, 1] 范围内"""
#     assert img1.shape == img2.shape, (
#         f'Image shapes are different: {img1.shape}, {img2.shape}.')
#     if crop_border != 0:
#         img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
#         img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
#     s1 = pd.Series(img1.flatten())
#     s2 = pd.Series(img2.flatten())
#     corr = s1.corr(s2, method="pearson")
#     return corr  # 映射到 [0, 1]


# @input_converter(apply_to=('img1', 'img2'))
# def spearman(img1, img2, crop_border=0):
#     """计算 Spearman 相关系数，并将其映射到 [0, 1] 范围内"""
#     assert img1.shape == img2.shape, (
#         f'Image shapes are different: {img1.shape}, {img2.shape}.')
#     if crop_border != 0:
#         img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
#         img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
#     s1 = pd.Series(img1.flatten())
#     s2 = pd.Series(img2.flatten())
#     corr = s1.corr(s2, method="spearman")
#     return corr


# @input_converter(apply_to=('img1', 'img2'))
# def kendall(img1, img2, crop_border=0):
#     """计算 Kendall 的 Tau 相关系数，并将其映射到 [0, 1] 范围内"""
#     assert img1.shape == img2.shape, (
#         f'Image shapes are different: {img1.shape}, {img2.shape}.')
#     if crop_border != 0:
#         img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
#         img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
#     s1 = pd.Series(img1.flatten())
#     s2 = pd.Series(img2.flatten())
#     corr = s1.corr(s2, method="kendall")
#     return corr

# --------------------------------------------------------------------------------------------------------------------------------------------

# # 在文件头部添加scipy的导入
# from scipy.stats import pearsonr, spearmanr, kendalltau


# # 添加三个相关系数函数
# @input_converter(apply_to=('img1', 'img2'))
# def pearson(img1, img2, crop_border=0):
#     """计算多通道特征图与单通道标签的Pearson相关系数（通道平均）"""
#     assert img1.shape[:2] == img2.shape[:2], f"Shape mismatch: {img1.shape}, {img2.shape}"

#     # 裁剪边缘
#     if crop_border != 0:
#         img1 = img1[crop_border:-crop_border, crop_border:-crop_border, :]
#         img2 = img2[crop_border:-crop_border, crop_border:-crop_border, :]

#     # 标签展平为一维数组
#     img2 = img2.squeeze(axis=-1).reshape(-1)  # (H*W,)

#     # 遍历特征图的每个通道计算相关系数
#     coeffs = []
#     for c in range(img1.shape[-1]):
#         channel = img1[..., c].reshape(-1)
#         coeff, _ = pearsonr(channel, img2)
#         coeffs.append(coeff)

#     return np.max(coeffs)


# @input_converter(apply_to=('img1', 'img2'))
# def spearman(img1, img2, crop_border=0):
#     """计算Spearman秩相关系数（通道平均）"""
#     assert img1.shape[:2] == img2.shape[:2], f"Shape mismatch: {img1.shape}, {img2.shape}"

#     if crop_border != 0:
#         img1 = img1[crop_border:-crop_border, crop_border:-crop_border, :]
#         img2 = img2[crop_border:-crop_border, crop_border:-crop_border, :]

#     img2 = img2.squeeze(axis=-1).reshape(-1)

#     coeffs = []
#     for c in range(img1.shape[-1]):
#         channel = img1[..., c].reshape(-1)
#         coeff, _ = spearmanr(channel, img2)
#         coeffs.append(coeff)

#     return np.max(coeffs)


# @input_converter(apply_to=('img1', 'img2'))
# def kendall(img1, img2, crop_border=0):
#     """计算Kendall秩相关系数（通道平均）"""
#     assert img1.shape[:2] == img2.shape[:2], f"Shape mismatch: {img1.shape}, {img2.shape}"

#     if crop_border != 0:
#         img1 = img1[crop_border:-crop_border, crop_border:-crop_border, :]
#         img2 = img2[crop_border:-crop_border, crop_border:-crop_border, :]

#     img2 = img2.squeeze(axis=-1).reshape(-1)

#     coeffs = []
#     for c in range(img1.shape[-1]):
#         channel = img1[..., c].reshape(-1)
#         coeff, _ = kendalltau(channel, img2)
#         coeffs.append(coeff)

#     return np.max(coeffs)


# --------------------------------------------------------------------------------------------------------------------------------------------

# from scipy.stats import pearsonr, spearmanr, kendalltau

# @input_converter(apply_to=('img1', 'img2'))
# def pearson(img1, img2, crop_border=0):
#     """计算多通道特征图与单通道标签的Pearson相关系数（通道平均）"""
#     assert img1.shape[:2] == img2.shape[:2], f"Shape mismatch: {img1.shape}, {img2.shape}"

#     # 裁剪边缘
#     if crop_border != 0:
#         img1 = img1[crop_border:-crop_border, crop_border:-crop_border, :]
#         img2 = img2[crop_border:-crop_border, crop_border:-crop_border, :]

#     # 展平为 (H*W, C) 和 (H*W, 1)
#     h, w, c = img1.shape
#     img1_flat = img1.reshape(-1, c)  # (H*W, 9)
#     img2_flat = img2.reshape(-1, 1).squeeze()  # (H*W,)

#     # 标准化数据（避免量纲差异）
#     img1_flat = (img1_flat - np.mean(img1_flat, axis=0)) / (np.std(img1_flat, axis=0) + 1e-8)
#     img2_flat = (img2_flat - np.mean(img2_flat)) / (np.std(img2_flat) + 1e-8)

#     coeffs = []
#     for channel in range(img1_flat.shape[1]):
#         feat_channel = img1_flat[:, channel]
        
#         # 检查方差是否为0（避免NaN）
#         if np.std(feat_channel) < 1e-6 or np.std(img2_flat) < 1e-6:
#             coeffs.append(0.0)
#             continue
        
#         # 计算相关系数
#         coeff, _ = pearsonr(feat_channel, img2_flat)
#         coeffs.append(coeff)

#     # 使用均值（若全为NaN则返回0）
#     avg_coeff = np.nanmean(coeffs) if len(coeffs) > 0 else 0.0
#     return avg_coeff


# from scipy.stats import pearsonr

# @input_converter(apply_to=('img1', 'img2'))
# def spearman(img1, img2, crop_border=0):
#     """计算多通道特征图与单通道标签的Pearson相关系数（通道平均）"""
#     assert img1.shape[:2] == img2.shape[:2], f"Shape mismatch: {img1.shape}, {img2.shape}"

#     # 裁剪边缘
#     if crop_border != 0:
#         img1 = img1[crop_border:-crop_border, crop_border:-crop_border, :]
#         img2 = img2[crop_border:-crop_border, crop_border:-crop_border, :]

#     # 展平为 (H*W, C) 和 (H*W, 1)
#     h, w, c = img1.shape
#     img1_flat = img1.reshape(-1, c)  # (H*W, 9)
#     img2_flat = img2.reshape(-1, 1).squeeze()  # (H*W,)

#     # 标准化数据（避免量纲差异）
#     img1_flat = (img1_flat - np.mean(img1_flat, axis=0)) / (np.std(img1_flat, axis=0) + 1e-8)
#     img2_flat = (img2_flat - np.mean(img2_flat)) / (np.std(img2_flat) + 1e-8)

#     coeffs = []
#     for channel in range(img1_flat.shape[1]):
#         feat_channel = img1_flat[:, channel]
        
#         # 检查方差是否为0（避免NaN）
#         if np.std(feat_channel) < 1e-6 or np.std(img2_flat) < 1e-6:
#             coeffs.append(0.0)
#             continue
        
#         # 计算相关系数
#         coeff, _ = spearmanr(feat_channel, img2_flat)
#         coeffs.append(coeff)

#     # 使用均值（若全为NaN则返回0）
#     avg_coeff = np.nanmean(coeffs) if len(coeffs) > 0 else 0.0
#     return avg_coeff


# from scipy.stats import pearsonr

# @input_converter(apply_to=('img1', 'img2'))
# def kendall(img1, img2, crop_border=0):
#     """计算多通道特征图与单通道标签的Pearson相关系数（通道平均）"""
#     assert img1.shape[:2] == img2.shape[:2], f"Shape mismatch: {img1.shape}, {img2.shape}"

#     # 裁剪边缘
#     if crop_border != 0:
#         img1 = img1[crop_border:-crop_border, crop_border:-crop_border, :]
#         img2 = img2[crop_border:-crop_border, crop_border:-crop_border, :]

#     # 展平为 (H*W, C) 和 (H*W, 1)
#     h, w, c = img1.shape
#     img1_flat = img1.reshape(-1, c)  # (H*W, 9)
#     img2_flat = img2.reshape(-1, 1).squeeze()  # (H*W,)

#     # 标准化数据（避免量纲差异）
#     img1_flat = (img1_flat - np.mean(img1_flat, axis=0)) / (np.std(img1_flat, axis=0) + 1e-8)
#     img2_flat = (img2_flat - np.mean(img2_flat)) / (np.std(img2_flat) + 1e-8)

#     coeffs = []
#     for channel in range(img1_flat.shape[1]):
#         feat_channel = img1_flat[:, channel]
        
#         # 检查方差是否为0（避免NaN）
#         if np.std(feat_channel) < 1e-6 or np.std(img2_flat) < 1e-6:
#             coeffs.append(0.0)
#             continue
        
#         # 计算相关系数
#         coeff, _ = kendalltau(feat_channel, img2_flat)
#         coeffs.append(coeff)

#     # 使用均值（若全为NaN则返回0）
#     avg_coeff = np.nanmean(coeffs) if len(coeffs) > 0 else 0.0
#     return avg_coeff


# --------------------------------------------------------------------------------------------------------------------------------------------

from scipy.stats import pearsonr, spearmanr, kendalltau
@input_converter(apply_to=('img1', 'img2'))
def pearson(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
    s1 = pd.Series(img1.flatten())
    s2 = pd.Series(img2.flatten())
    # 检查是否为常数值
    if s1.nunique() == 1 or s2.nunique() == 1:
        return 0.0, 0  # 无效样本，num=0
    try:
        corr = s1.corr(s2, method="pearson")
    except:
        corr = 0.0
        return 0.0, 0
    return corr, 1  # 有效样本，num=1

@input_converter(apply_to=('img1', 'img2'))
def spearman(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    s1 = pd.Series(img1.flatten())
    s2 = pd.Series(img2.flatten())
    if s1.nunique() == 1 or s2.nunique() == 1:
        return 0.0, 0
    try:
        corr = s1.corr(s2, method="spearman")
    except:
        corr = 0.0
        return 0.0, 0
    # if corr <= 0.1:
    #     return 0.0, 0
    return corr, 1

@input_converter(apply_to=('img1', 'img2'))
def kendall(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
    s1 = pd.Series(img1.flatten())
    s2 = pd.Series(img2.flatten())
    if s1.nunique() == 1 or s2.nunique() == 1:
        return 0.0, 0
    try:
        corr = s1.corr(s2, method="kendall")
    except:
        corr = 0.0
        return 0.0, 0
    return corr, 1

# ----------------------- 添加分类指标 -----------------------
# 这部分指标用于评估二分类结果的性能，参考博客中对 TPR、FPR 和 Accuracy 的说明
def _prepare_img(img, crop_border):
   
    if crop_border:
        return img[crop_border:-crop_border, crop_border:-crop_border, None]
    return img

@input_converter(apply_to=('pred', 'label'))
def tpr_metric(pred, label, crop_border=0):
    """
    计算 TPR（True Positive Rate），即召回率：
    TPR = TP / (TP + FN)
    """
    # assert pred.shape == label.shape, (
    #     f'Prediction shape {pred.shape} and label shape {label.shape} differ.')
    # if crop_border != 0:
    #     pred = pred[crop_border:-crop_border, crop_border:-crop_border, None]
    #     label = label[crop_border:-crop_border, crop_border:-crop_border, None]
    # pred = pred.astype(np.uint8)
    # label = label.astype(np.uint8)
    # # 将 255 转换回 1，以保证二分类标签和预测正确
    # pred[pred == 255] = 1
    # label[label == 255] = 1
    # pred = pred.flatten()
    # label = label.flatten()
    # TP = np.sum((pred == 1) & (label == 1))
    # FN = np.sum((pred == 0) & (label == 1))
    # return TP / (TP + FN) if (TP + FN) != 0 else 0.0
    threshold = 0.5
    assert pred.shape == label.shape, f'Prediction shape {pred.shape} and label shape {label.shape} differ.'
    pred = _prepare_img(pred, crop_border).astype(np.float32)
    label = _prepare_img(label, crop_border).astype(np.float32)
    max_val = np.max(label)
    if max_val > 0:
        pred_norm = pred / max_val
        label_norm = label / max_val
    else:
        pred_norm = pred
        label_norm = label
    pred_bin = (pred_norm >= threshold).astype(np.uint8)
    label_bin = (label_norm >= threshold).astype(np.uint8)
    TP = np.sum((pred_bin == 1) & (label_bin == 1))
    FN = np.sum((pred_bin == 0) & (label_bin == 1))
    return TP / (TP + FN) if (TP + FN) != 0 else 0.0



@input_converter(apply_to=('pred', 'label'))
def fpr_metric(pred, label, crop_border=0):
    """
    计算 FPR（False Positive Rate）：
    FPR = FP / (FP + TN)
    """
    # assert pred.shape == label.shape, (
    #     f'Prediction shape {pred.shape} and label shape {label.shape} differ.')
    # if crop_border != 0:
    #     pred = pred[crop_border:-crop_border, crop_border:-crop_border, None]
    #     label = label[crop_border:-crop_border, crop_border:-crop_border, None]
    # pred = pred.astype(np.uint8)
    # label = label.astype(np.uint8)
    # pred[pred == 255] = 1
    # label[label == 255] = 1
    # pred = pred.flatten()
    # label = label.flatten()
    # FP = np.sum((pred == 1) & (label == 0))
    # TN = np.sum((pred == 0) & (label == 0))
    # return FP / (FP + TN) if (FP + TN) != 0 else 0.0
    threshold = 0.5
    assert pred.shape == label.shape, f'Prediction shape {pred.shape} and label shape {label.shape} differ.'
    pred = _prepare_img(pred, crop_border).astype(np.float32)
    label = _prepare_img(label, crop_border).astype(np.float32)
    max_val = np.max(label)
    if max_val > 0:
        pred_norm = pred / max_val
        label_norm = label / max_val
    else:
        pred_norm = pred
        label_norm = label
    pred_bin = (pred_norm >= threshold).astype(np.uint8)
    label_bin = (label_norm >= threshold).astype(np.uint8)
    FP = np.sum((pred_bin == 1) & (label_bin == 0))
    TN = np.sum((pred_bin == 0) & (label_bin == 0))
    return FP / (FP + TN) if (FP + TN) != 0 else 0.0


@input_converter(apply_to=('pred', 'label'))
def accuracy_metric(pred, label, crop_border=0):
    """
    计算 Accuracy（准确率）：
    Accuracy = (TP + TN) / (TP + FP + FN + TN)
    """
    assert pred.shape == label.shape, (
        f'Prediction shape {pred.shape} and label shape {label.shape} differ.')
    if crop_border != 0:
        pred = pred[crop_border:-crop_border, crop_border:-crop_border, None]
        label = label[crop_border:-crop_border, crop_border:-crop_border, None]
    pred = pred.astype(np.uint8)
    label = label.astype(np.uint8)
    pred[pred == 255] = 1
    label[label == 255] = 1
    pred = pred.flatten()
    label = label.flatten()
    TP = np.sum((pred == 1) & (label == 1))
    TN = np.sum((pred == 0) & (label == 0))
    FP = np.sum((pred == 1) & (label == 0))
    FN = np.sum((pred == 0) & (label == 1))
    total = TP + TN + FP + FN
    return (TP + TN) / total if total != 0 else 0.0


# 在metrics.py中添加以下函数
@input_converter(apply_to=('pred', 'label'))
def confusion_matrix_metric(pred, label, crop_border=0):
    """
    计算混淆矩阵的四个元素：TP, FP, TN, FN
    """
    assert pred.shape == label.shape, (
        f'Prediction shape {pred.shape} and label shape {label.shape} differ.')
    if crop_border != 0:
        pred = pred[crop_border:-crop_border, crop_border:-crop_border, None]
        label = label[crop_border:-crop_border, crop_border:-crop_border, None]

    # 确保数据为整数类型
    pred = pred.astype(np.uint8)
    label = label.astype(np.uint8)

    # 处理255标签值
    pred[pred == 255] = 1
    label[label == 255] = 1

    # 展平数组
    pred_flat = pred.flatten()
    label_flat = label.flatten()

    # 计算混淆矩阵元素
    TP = np.sum((pred_flat == 1) & (label_flat == 1))
    FP = np.sum((pred_flat == 1) & (label_flat == 0))
    TN = np.sum((pred_flat == 0) & (label_flat == 0))
    FN = np.sum((pred_flat == 0) & (label_flat == 1))

    return TP, FP, TN, FN

# Fixed-FPR reporting helper.
def report_tpr_at_fixed_fpr(save_path, target_fpr=0.05):
    """Read roc_prc.csv and report TPR under a fixed FPR constraint."""
    csv_file_path = os.path.join(save_path, 'roc_prc.csv')
    if not os.path.exists(csv_file_path):
        print(f"Error: roc_prc.csv not found in {save_path}")
        return 0.0

    data = []
    with open(csv_file_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 6:
                continue
            try:
                data.append([float(x) for x in parts[:6]])
            except ValueError:
                continue

    if not data:
        print(f"Error: no valid ROC rows found in {csv_file_path}")
        return 0.0

    df = pd.DataFrame(data, columns=['threshold', 'idx', 'tn', 'fp', 'fn', 'tp'])
    grouped = df.groupby('threshold')[['tn', 'fp', 'fn', 'tp']].sum()
    grouped['tpr'] = grouped['tp'] / (grouped['tp'] + grouped['fn'] + 1e-8)
    grouped['fpr'] = grouped['fp'] / (grouped['fp'] + grouped['tn'] + 1e-8)
    grouped = grouped.sort_values('fpr')

    valid_points = grouped[grouped['fpr'] <= target_fpr]
    if len(valid_points) == 0:
        print("No threshold satisfies the target FPR constraint.")
        return 0.0

    best_point = valid_points.iloc[-1]
    print("\n" + "=" * 40)
    print(f"TPR at FPR <= {target_fpr * 100:.2f}%")
    print("-" * 40)
    print(f"Selected threshold: {best_point.name:.4f}")
    print(f"FPR: {best_point['fpr'] * 100:.2f}%")
    print(f"TPR: {best_point['tpr'] * 100:.2f}%")
    print("=" * 40 + "\n")
    return float(best_point['tpr'])
