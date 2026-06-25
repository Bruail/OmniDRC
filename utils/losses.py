# Copyright 2022 CircuitNet. All rights reserved.

import functools
import torch
import torch.nn as nn
import torch.nn.functional as F

# 保留原有引用方式以支持动态查找
import utils.losses as losses

__all__ = ['L1Loss', 'MSELoss', 'CombinedLoss', 'WeightedSmoothL1Loss', 'DiceLoss', 'HybridLoss']


# ==================================================================
#                       辅助函数 (Helper Functions)
# ==================================================================

def reduce_loss(loss, reduction):
    reduction_enum = F._Reduction.get_enum(reduction)
    if reduction_enum == 0:
        return loss
    if reduction_enum == 1:
        return loss.mean()
    return loss.sum()


def mask_reduce_loss(loss, weight=None, reduction='mean', sample_wise=False):
    if weight is not None:
        assert weight.dim() == loss.dim()
        assert weight.size(1) == 1 or weight.size(1) == loss.size(1)
        loss = loss * weight

    if weight is None or reduction == 'sum':
        loss = reduce_loss(loss, reduction)
    elif reduction == 'mean':
        if weight.size(1) == 1:
            weight = weight.expand_as(loss)
        eps = 1e-12

        if sample_wise:
            weight = weight.sum(dim=[1, 2, 3], keepdim=True)
            loss = (loss / (weight + eps)).sum() / weight.size(0)
        else:
            loss = loss.sum() / (weight.sum() + eps)

    return loss


def masked_loss(loss_func):
    @functools.wraps(loss_func)
    def wrapper(pred, target, weight=None, reduction='mean', sample_wise=False, **kwargs):
        loss = loss_func(pred, target, **kwargs)
        loss = mask_reduce_loss(loss, weight, reduction, sample_wise)
        return loss

    return wrapper


@masked_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction='none')


@masked_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction='none')


# ==================================================================
#                       损失函数类定义 (Classes)
# ==================================================================

# 1. 基础 L1 Loss
class L1Loss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction='mean', sample_wise=False):
        super().__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction
        self.sample_wise = sample_wise

    def forward(self, pred, target, weight=None, **kwargs):
        return self.loss_weight * l1_loss(
            pred, target, weight, reduction=self.reduction, sample_wise=self.sample_wise)


# 2. 基础 MSE Loss
class MSELoss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction='mean', sample_wise=False):
        super().__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction
        self.sample_wise = sample_wise

    def forward(self, pred, target, weight=None, **kwargs):
        return self.loss_weight * mse_loss(
            pred, target, weight, reduction=self.reduction, sample_wise=self.sample_wise)


# 3. 组合损失 (原Baseline)
class CombinedLoss(nn.Module):
    def __init__(self, l1_weight=1.0, mse_weight=1.0):
        super().__init__()
        self.l1_weight = l1_weight
        self.mse_weight = mse_weight
        self.l1_loss = L1Loss(loss_weight=1.0)
        self.mse_loss = MSELoss(loss_weight=1.0)
        print(f"Initialized CombinedLoss with L1 weight: {self.l1_weight} and MSE weight: {self.mse_weight}")

    def forward(self, pred, target, weight=None, **kwargs):
        l1 = self.l1_loss(pred, target, weight, **kwargs)
        mse = self.mse_loss(pred, target, weight, **kwargs)
        combined_loss = self.l1_weight * l1 + self.mse_weight * mse
        return combined_loss


# 4. 加权平滑 L1 Loss (阶段二尝试方案)
class WeightedSmoothL1Loss(nn.Module):
    def __init__(self, loss_weight=1.0, beta=1.0, positive_weight=10.0, threshold=0.1, **kwargs):
        super().__init__()
        self.loss_weight = loss_weight
        self.beta = beta
        self.positive_weight = positive_weight
        self.threshold = threshold
        print(
            f"Initialized WeightedSmoothL1Loss with: positive_weight={self.positive_weight}, threshold={self.threshold}, beta={self.beta}")

    def forward(self, pred, target, weight=None, **kwargs):
        loss = F.smooth_l1_loss(pred, target, beta=self.beta, reduction='none')

        # 创建权重掩码，对正样本施加更大惩罚
        weight_mask = torch.ones_like(target)
        positive_pixels_mask = (target >= self.threshold)
        weight_mask[positive_pixels_mask] = self.positive_weight

        weighted_loss = loss * weight_mask
        final_loss = weighted_loss.mean()
        return self.loss_weight * final_loss


# 5. Dice Loss (新方案：用于解决类别不平衡)
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target, weight=None, **kwargs):
        # 展平
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        # 将预测值映射到 [0, 1] (Soft Dice)
        pred_prob = torch.sigmoid(pred_flat)

        # 计算交集
        intersection = (pred_prob * target_flat).sum()

        # 计算 Dice 系数
        dice_score = (2. * intersection + self.smooth) / (pred_prob.sum() + target_flat.sum() + self.smooth)

        return 1 - dice_score


# 6. 混合损失 (新方案：SmoothL1 + Dice)
class HybridLoss(nn.Module):
    """
    结合 SmoothL1Loss (回归) 和 DiceLoss (分割/重叠)
    Total Loss = l1_weight * SmoothL1 + dice_weight * Dice
    """

    def __init__(self, l1_weight=1.0, dice_weight=1.0, beta=1.0, **kwargs):
        super().__init__()
        self.l1_weight = l1_weight
        self.dice_weight = dice_weight

        # 回归部分：使用 SmoothL1 对抗异常值
        self.smooth_l1 = nn.SmoothL1Loss(beta=beta)
        # 分割部分：使用 Dice Loss 提升 TPR
        self.dice = DiceLoss()

        print(f"Initialized HybridLoss: L1_Weight={l1_weight}, Dice_Weight={dice_weight}, Beta={beta}")

    def forward(self, pred, target, weight=None, **kwargs):
        l1_loss = self.smooth_l1(pred, target)
        dice_loss = self.dice(pred, target)
        return self.l1_weight * l1_loss + self.dice_weight * dice_loss


# ==================================================================
#                       构建工厂 (Factory)
# ==================================================================

def build_loss(opt):
    loss_type = opt.get('loss_type')

    # --- 新推荐方案 ---
    if loss_type == 'HybridLoss':
        return HybridLoss(
            l1_weight=opt.get('l1_loss_weight', 1.0),
            dice_weight=opt.get('dice_loss_weight', 1.0),
            beta=opt.get('smooth_l1_beta', 1.0)
        )

    # --- 之前的加权方案 ---
    elif loss_type == 'WeightedSmoothL1Loss':
        return WeightedSmoothL1Loss(
            loss_weight=opt.get('loss_weight', 1.0),
            beta=opt.get('smooth_l1_beta', 1.0),
            positive_weight=opt.get('positive_weight', 10.0),
            threshold=opt.get('threshold', 0.1)
        )

    # --- 原始方案 ---
    elif loss_type == 'CombinedLoss':
        return CombinedLoss(
            l1_weight=opt.get('l1_loss_weight', 1.0),
            mse_weight=opt.get('mse_loss_weight', 1.0)
        )
    elif loss_type == 'L1Loss':
        return L1Loss(loss_weight=opt.get('loss_weight', 100.0))
    elif loss_type == 'MSELoss':
        return MSELoss(loss_weight=opt.get('loss_weight', 100.0))

    else:
        # 尝试从模块中直接查找
        if loss_type in losses.__dict__:
            return losses.__dict__[loss_type]()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")