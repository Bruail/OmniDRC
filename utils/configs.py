# Copyright 2022 CircuitNet. All rights reserved.

import argparse
import os
import sys

sys.path.append(os.getcwd())


class Parser(object):
    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument('--task', default='drc_mamba_unet')
        self.parser.add_argument('--save_path', help='Root directory to save models and logs.')
        self.parser.add_argument('--pretrained', default=None)
        self.parser.add_argument('--max_iters', default=200000, type=int)
        self.parser.add_argument('--plot_roc', action='store_true')
        self.parser.add_argument('--arg_file', default=None)
        self.parser.add_argument('--cpu', action='store_true')
        self.get_remainder()


    def get_remainder(self):
        if self.parser.parse_known_args()[0].task == 'congestion_gpdl':
            self.parser.add_argument('--dataroot', default='../../training_set/congestion')
            self.parser.add_argument('--ann_file_train', default='./files/train_N28.csv')
            self.parser.add_argument('--ann_file_test', default='./files/test_N28.csv')
            self.parser.add_argument('--dataset_type', default='CongestionDataset')
            self.parser.add_argument('--batch_size', default=16)
            self.parser.add_argument('--aug_pipeline', default=['Flip'])
            
            self.parser.add_argument('--model_type', default='GPDL')
            self.parser.add_argument('--in_channels', default=3)
            self.parser.add_argument('--out_channels', default=1)
            self.parser.add_argument('--lr', default=2e-4)
            self.parser.add_argument('--weight_decay', default=0)
            self.parser.add_argument('--loss_type', default='MSELoss')
            self.parser.add_argument('--eval-metric', default=['NRMS', 'SSIM', 'EMD'])

        elif self.parser.parse_known_args()[0].task == 'drc_routenet':

            self.parser.add_argument('--dataroot', default='data/CircuitNet/N28/DRC')
            self.parser.add_argument('--ann_file_train', default='./files/train_N28.csv')
            self.parser.add_argument('--ann_file_test', default='./files/test_N28.csv')
            self.parser.add_argument('--dataset_type', default='DRCDataset')
            self.parser.add_argument('--batch_size', default=8)
            self.parser.add_argument('--aug_pipeline', default=['Flip'])

            self.parser.add_argument('--model_type', default='RouteNet')
            self.parser.add_argument('--in_channels', default=9)
            self.parser.add_argument('--out_channels', default=1)
            self.parser.add_argument('--lr', default=2e-4)
            self.parser.add_argument('--weight_decay', default=1e-4)
            self.parser.add_argument('--loss_type', default='MSELoss')
            self.parser.add_argument('--eval-metric', default=['NRMS', 'SSIM'])
            self.parser.add_argument('--threshold', default=0.1)

        elif self.parser.parse_known_args()[0].task == 'drc_mamba_unet':
            self.parser.add_argument('--dataroot', default='data/CircuitNet/N28/DRC')
            self.parser.add_argument('--ann_file_train', default='./files/train_N28.csv')
            self.parser.add_argument('--ann_file_test', default='./files/test_N28.csv')
            self.parser.add_argument('--dataset_type', default='DRCDataset')
            self.parser.add_argument('--batch_size', default=8, type=int)

            self.parser.add_argument('--model_type', default='MambaUnet')
            self.parser.add_argument('--in_channels', default=9, type=int)
            self.parser.add_argument('--out_channels', default=1, type=int)
            self.parser.add_argument('--img_size', default=256, type=int)
            self.parser.add_argument('--embed_dim', default=96, type=int)
            self.parser.add_argument('--depths', default=[2, 2, 9, 2], nargs='+')
            self.parser.add_argument('--drop_path_rate', default=0.1, type=float)
            self.parser.add_argument('--load_ckpt_path', default='pretrained_weights/vmamba_tiny_e292.pth')
            self.parser.add_argument('--scan_mode', default='4dir',
                                     choices=['noscan', '1dir', 'bi1d', 'rowcol', '4dir'],
                                     help='SS2D scan ablation mode.')

            self.parser.add_argument('--lr', default=1e-4, type=float)
            self.parser.add_argument('--weight_decay', default=0.05, type=float)
            self.parser.add_argument('--loss_type', default='CombinedLoss')

            self.parser.add_argument('--l1_loss_weight', type=float, default=1.0,
                                     help='Weight for L1 component in HybridLoss')

            # 2. Dice 部分的权重
            self.parser.add_argument('--dice_loss_weight', type=float, default=1.0,
                                     help='Weight for Dice component in HybridLoss')

            # 3. SmoothL1 的 Beta 参数
            self.parser.add_argument('--smooth_l1_beta', type=float, default=1.0,
                                     help='Beta threshold for SmoothL1Loss')

            self.parser.add_argument('--eval-metric', nargs='+',
                                     default=['psnr', 'ssim', 'nrms', 'emd', 'pearson', 'spearman', 'kendall',
                                              'tpr_metric', 'fpr_metric', 'accuracy_metric'])
            self.parser.add_argument('--threshold', default=0.1, type=float)

            self.parser.add_argument('--aug_pipeline', nargs='+', default=[],
                                     help='List of augmentation methods to apply.')

            # AddGaussianNoise 参数
            self.parser.add_argument('--p_gaussian_noise', type=float, default=0.5,
                                     help='Probability of applying Gaussian noise.')
            self.parser.add_argument('--noise_std', type=float, default=0.01,  # 将默认噪声强度调小一点作为起点
                                     help='Standard deviation of Gaussian noise.')

            # GaussianBlur 参数
            self.parser.add_argument('--p_gaussian_blur', type=float, default=0.5,
                                     help='Probability of applying Gaussian blur.')

            # RandomErasing 参数
            self.parser.add_argument('--p_random_erasing', type=float, default=0.5,
                                     help='Probability of applying Random Erasing.')

            # RandomBrightnessContrast 参数
            self.parser.add_argument('--p_brightness_contrast', type=float, default=0.5,
                                     help='Probability of applying brightness/contrast adjustment.')
            self.parser.add_argument('--brightness_limit', type=float, default=0.1, help='Brightness adjustment limit.')
            self.parser.add_argument('--contrast_limit', type=float, default=0.1, help='Contrast adjustment limit.')

        elif self.parser.parse_args().task == 'irdrop_mavi':
            self.parser.add_argument('--dataroot', default='../../training_set/IR_drop')
            self.parser.add_argument('--ann_file_train', default='./files/train_N28.csv')
            self.parser.add_argument('--ann_file_test', default='./files/test_N28.csv')
            self.parser.add_argument('--dataset_type', default='IRDropDataset')
            self.parser.add_argument('--batch_size', default=2)

            self.parser.add_argument('--model_type', default='MAVI')
            self.parser.add_argument('--in_channels', default=1)
            self.parser.add_argument('--out_channels', default=4)
            self.parser.add_argument('--lr', default=2e-4)
            self.parser.add_argument('--weight_decay', default=1e-2)
            self.parser.add_argument('--loss_type', default='L1Loss')
            self.parser.add_argument('--eval_metric', default=['NRMS', 'SSIM'])
            self.parser.add_argument('--threshold', default=0.9885) # 5% after log

        else:
            raise ValueError

