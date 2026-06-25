from torch.utils.data import DataLoader
import datasets
import time

from .augmentation import Flip, Rotation, AddGaussianNoise, GaussianBlur, RandomErasing, RandomBrightnessContrast


class IterLoader:
    def __init__(self, dataloader):
        self._dataloader = dataloader
        self.iter_loader = iter(self._dataloader)

    def __next__(self):
        try:
            data = next(self.iter_loader)
        except StopIteration:
            time.sleep(2)
            self.iter_loader = iter(self._dataloader)
            data = next(self.iter_loader)
        return data

    def __len__(self):
        return len(self._dataloader)

    def __iter__(self):
        return self


def build_dataset(opt):

    aug_method_classes = {
        'Flip': Flip,
        'Rotation': Rotation,
        'AddGaussianNoise': AddGaussianNoise,
        'GaussianBlur': GaussianBlur,
        'RandomErasing': RandomErasing,
        'RandomBrightnessContrast': RandomBrightnessContrast,
    }

    pipeline = []

    if 'aug_pipeline' in opt and not opt.get('test_mode', False):
        aug_pipeline_names = opt.get('aug_pipeline', [])
        print(f"Building augmentation pipeline: {aug_pipeline_names}")
        for aug_name in aug_pipeline_names:
            if aug_name in aug_method_classes:
                # Pass all options so each transform can read its own parameters.
                pipeline.append(aug_method_classes[aug_name](**opt))
                print(f"  - Added: {aug_name}")
            else:
                print(f"Warning: augmentation method '{aug_name}' was not found and will be skipped.")


    pipeline = pipeline if pipeline else None


    dataset = datasets.__dict__[opt.pop('dataset_type')](**opt, pipeline=pipeline)

    if opt.get('test_mode', False):
        return DataLoader(dataset=dataset, num_workers=1, batch_size=1, shuffle=False)
    else:
        return IterLoader(
            DataLoader(dataset=dataset, num_workers=16, batch_size=opt.pop('batch_size'), shuffle=True, drop_last=True,
                       pin_memory=True))

