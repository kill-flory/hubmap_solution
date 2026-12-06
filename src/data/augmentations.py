"""
Аугментации на базе albumentations (v2.x API).
Отдельные пайплайны для train и для валидации/инференса.

Акцент на устойчивость к доменному сдвигу FF/FFPE и артефактам PAS-окраски
(заметка 01, п.5): сильные цветовые/яркостные возмущения + размытие,
геометрия — умеренная (гломерулы почти изотропны, флипы покрывают всё).
"""
from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_augmentations(
    tile_size: int = 512,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
) -> A.Compose:
    return A.Compose(
        [
            # геометрия
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.OneOf(
                [
                    A.ElasticTransform(alpha=1.0, sigma=50.0, p=1.0),
                    A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
                ],
                p=0.25,
            ),
            # «окраска» и скан-артефакты — главный блок против FF/FFPE-сдвига
            A.OneOf(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=1.0),
                    A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=35, val_shift_limit=20, p=1.0),
                    A.CLAHE(clip_limit=3.0, p=1.0),
                    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.3, hue=0.1, p=1.0),
                ],
                p=0.7,
            ),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                    A.MotionBlur(blur_limit=(3, 7), p=1.0),
                    A.Sharpen(alpha=(0.2, 0.5), lightness=(0.1, 0.4), p=1.0),
                ],
                p=0.2,
            ),
            A.RandomShadow(p=0.15),
            A.OneOf(
                [
                    A.GaussNoise(std_range=(0.01, 0.08), p=1.0),  # API albumentations>=2.0
                    A.GlassBlur(sigma=0.8, max_delta=2, iterations=1, p=1.0),
                ],
                p=0.15,
            ),
            A.CoarseDropout(
                num_holes_range=(1, 6),
                hole_height_range=(tile_size // 24, tile_size // 8),
                hole_width_range=(tile_size // 24, tile_size // 8),
                p=0.15,
            ),
            A.Resize(height=tile_size, width=tile_size, p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


def get_valid_augmentations(
    tile_size: int = 512,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
) -> A.Compose:
    return A.Compose(
        [
            A.Resize(height=tile_size, width=tile_size, p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


if __name__ == "__main__":
    import numpy as np

    img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    msk = (np.random.rand(512, 512) > 0.9).astype(np.float32)
    out = get_train_augmentations()(image=img, mask=msk)
    print("train aug:", out["image"].shape, out["mask"].shape)
    out = get_valid_augmentations()(image=img, mask=msk)
    print("valid aug:", out["image"].shape, out["mask"].shape)
