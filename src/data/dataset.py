"""
torch.utils.data.Dataset для тайлов HuBMAP.

Формат на диске создаётся скриптом src/data.prepare (python -m src.data.prepare):

    data/tiles/
        images/  <tile_id>.png        # RGB 512x512
        masks/   <tile_id>.png        # 0/255
        meta.csv # tile_id, wsi_id, patient_id, domain, has_gt, gt_frac, fold

Дополнительно к базовой версии:
- явная защита от отсутствующих/битых PNG (пропуск при конструировании),
- колонки has_gt/domain доступны для взвешивания и доменной валидации.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


class HubmapTileDataset(Dataset):
    def __init__(
        self,
        tiles_dir: str | Path,
        meta_csv: str | Path,
        fold: int,
        n_folds: int,
        mode: str = "train",  # "train" | "valid"
        transforms=None,
        only_with_gt: bool = False,
    ):
        if cv2 is None:
            raise ImportError("Нужен пакет opencv-python(-headless): pip install opencv-python-headless")

        self.tiles_dir = Path(tiles_dir)
        self.images_dir = self.tiles_dir / "images"
        self.masks_dir = self.tiles_dir / "masks"
        self.transforms = transforms
        self.mode = mode

        meta = pd.read_csv(meta_csv)
        if "fold" not in meta.columns:
            raise ValueError("В meta.csv должна быть колонка 'fold' (создаётся src/data/prepare.py)")

        if mode == "train":
            meta = meta[meta["fold"] != fold]
        elif mode == "valid":
            meta = meta[meta["fold"] == fold]
        else:
            raise ValueError("mode должен быть 'train' или 'valid'")

        if only_with_gt and "has_gt" in meta.columns:
            meta = meta[meta["has_gt"] == 1]

        # отсекаем тайлы, чьи файлы потерялись (например, после обрыва prepare)
        mask_col = "masks" if "masks" in meta.columns else None
        ok = []
        for _, row in meta.iterrows():
            tid = row["tile_id"]
            if mask_col and pd.notna(row[mask_col]):
                tid = row[mask_col]
            if (self.images_dir / f"{tid}.png").exists() and (self.masks_dir / f"{tid}.png").exists():
                ok.append(row)
        if len(ok) != len(meta):
            print(f"[HubmapTileDataset] {mode}: пропущено {len(meta) - len(ok)} файлов, "
                  f"рабочих: {len(ok)}")
        self.meta = pd.DataFrame(ok).reset_index(drop=True) if ok else meta.iloc[0:0]

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int):
        row = self.meta.iloc[idx]
        tile_id = row["tile_id"]

        image = cv2.imread(str(self.images_dir / f"{tile_id}.png"), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Не читается тайл: {self.images_dir / f'{tile_id}.png'}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(self.masks_dir / f"{tile_id}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Не читается маска: {self.masks_dir / f'{tile_id}.png'}")
        mask = (mask > 127).astype(np.float32)

        if self.transforms is not None:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask.unsqueeze(0) if hasattr(mask, "unsqueeze") else mask[None, ...]
