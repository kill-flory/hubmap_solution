"""
Оценка предсказания уровня WSI (то, что считает Kaggle в этом соревновании):
Dice по всему срезу + object-level recall (доля гломерул из GT, найденных >=30%).

Запуск:
    python scripts/score_slide.py --image-id 0486052bb \
        --pred outputs/preds/0486052bb_rle.txt  # файл со строкой RLE
или (быстрее) — импорт submission.csv:
    python scripts/score_slide.py --image-id 0486052bb --submission outputs/submission.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-id", required=True)
    ap.add_argument("--pred", default=None, help="текстовый файл с RLE-строкой")
    ap.add_argument("--submission", default=None, help="submission.csv (id,predicted)")
    ap.add_argument("--train-csv", default="data/raw/train.csv")
    ap.add_argument("--info-csv", default="data/raw/HuBMAP-20-dataset_information.csv")
    args = ap.parse_args()

    csv.field_size_limit(1 << 30)
    import sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # корень проекта для импорта src/
    import pandas as pd
    from scipy import ndimage
    from src.utils.rle import rle_decode

    gt_enc = ""
    tr = pd.read_csv(args.train_csv)
    row = tr[tr.id == args.image_id]
    if len(row):
        gt_enc = str(row.encoding.iloc[0])

    info = pd.read_csv(args.info_csv)
    irow = info[info.image_file.str.startswith(args.image_id)]
    H, W = int(irow.height_pixels.iloc[0]), int(irow.width_pixels.iloc[0])

    if args.pred:
        pred_enc = Path(args.pred).read_text(encoding="utf-8").strip()
    elif args.submission:
        sub = pd.read_csv(args.submission)
        pred_enc = str(sub.loc[sub.id == args.image_id, "predicted"].iloc[0])
    else:
        ap.error("нужно --pred или --submission")

    gt = rle_decode(gt_enc, (H, W))
    pr = rle_decode(pred_enc, (H, W))

    inter = float((gt & pr).sum())
    dice = (2 * inter) / (gt.sum() + pr.sum() + 1e-9)

    lab, n = ndimage.label(gt)
    found = 0
    if n:
        sums = ndimage.sum(pr > 0, lab, index=np.arange(1, n + 1))
        sizes = ndimage.sum(np.ones_like(lab, dtype=np.int8), lab, index=np.arange(1, n + 1))
        found = int((sums / np.maximum(sizes, 1) >= 0.30).sum())
    obj_recall = found / max(n, 1)

    print(f"слайд {args.image_id}: GT объектов={n}, найдено>=30%={found}")
    print(f"SLIDE-LEVEL Dice = {dice:.4f} | Object-level recall = {obj_recall:.4f}")


if __name__ == "__main__":
    main()
