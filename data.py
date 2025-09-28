import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import datasets
from torch.utils.data import DataLoader
from functools import partial

# CIFAR-10 stats (0..1 scale)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

def _to_numpy(img):
    # torchvision gives PIL Image; Albumentations expects HWC numpy
    return np.array(img)

class AlbumentationsWrapper:
    def __init__(self, aug):
        self.aug = aug

    def __call__(self, img):
        img = _to_numpy(img)
        out = self.aug(image=img)
        return out["image"]

def get_transforms():
    mean = CIFAR10_MEAN
    std  = CIFAR10_STD

    # Albumentations CoarseDropout fill_value expects 0..255 if input is uint8 prior to Normalize
    mean_255 = tuple(int(m * 255) for m in mean)

    train_tfms = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=10, p=0.5,
                           border_mode=0),  # 0=constant
        A.CoarseDropout(max_holes=1, max_height=16, max_width=16,
                        min_holes=1, min_height=16, min_width=16,
                        fill_value=mean_255, mask_fill_value=None, p=0.5),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])

    test_tfms = A.Compose([
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])

    return AlbumentationsWrapper(train_tfms), AlbumentationsWrapper(test_tfms)


def get_loaders(data_dir: str, batch_size: int, num_workers: int):
    train_tfms, test_tfms = get_transforms()

    train_ds = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tfms)
    test_ds  = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tfms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader
