import os.path as osp
import copy
import numpy as np
import torch  # <-- 1. 新增导入 torch


class DRCDataset(object):
    def __init__(self, ann_file, dataroot, test_mode=None, pipeline=None, **kwargs):
        super().__init__()
        self.ann_file = ann_file
        self.dataroot = dataroot
        self.test_mode = test_mode
        self.pipeline = pipeline  # 2. 增加对pipeline的支持
        self.data_infos = self.load_annotations()

    def load_annotations(self):
        data_infos = []
        with open(self.ann_file, 'r') as fin:
            for line in fin:
                feature, label = line.strip().split(',')
                if self.dataroot is not None:
                    feature_path = osp.join(self.dataroot, feature)
                    label_path = osp.join(self.dataroot, label)
                data_infos.append(dict(feature_path=feature_path, label_path=label_path))
        return data_infos

    def prepare_data(self, idx):
        results = copy.deepcopy(self.data_infos[idx])

        # 加载Numpy数组
        feature_np = np.load(results['feature_path'])
        label_np = np.load(results['label_path'])

        # (可选) 应用数据增强 - 兼容augmentation.py
        if self.pipeline:
            # augmentation.py中的Flip/Rotation作用于字典
            aug_results = {'feature': feature_np, 'label': label_np}
            for transform in self.pipeline:
                aug_results = transform(aug_results)
            feature_np = aug_results['feature']
            label_np = aug_results['label']

        # --- 核心修改：从Numpy转换为PyTorch张量 ---
        # a. 特征: (H, W, 9) -> (9, H, W), float32
        feature_tensor = torch.from_numpy(feature_np.transpose(2, 0, 1).astype(np.float32))

        # b. 标签: (H, W) or (H, W, 1) -> (1, H, W), float32
        if label_np.ndim == 3:
            label_np = label_np.squeeze(axis=-1)
        label_tensor = torch.from_numpy(label_np.astype(np.float32)).unsqueeze(0)

        return feature_tensor, label_tensor, results['label_path']

    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, idx):
        return self.prepare_data(idx)