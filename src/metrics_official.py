"""
Официальная метрика соревнования HuBMAP - Hacking the Kidney (2021).

Формат сабмита (из sample_submission.csv в датасете):
    id,predicted
    <test_image_id>,<RLE-строка бинарной маски всего среза>

Метрика — НЕ попиксельный Dice, а модифицированный Object-level F0.5
(эталонная реализация — ноутбук организаторов "HubMAP sample scoring code"):

 1. В GT и в предсказании находятся связные компоненты (гломерулы).
 2. GT-компонента считается "найденной" (matched), если найдётся
    pred-компонента с попарным Dice >= 0.5 к ней.
 3. По пикселям считаются:
      TP = пиксели matched-GT ∩ предсказание  (корректно накрыто)
      FN = пиксели unmatched-GT               (пропущенные гломерулы)
           + неиспользованная area matched-GT (недонакрытие)
      FP = пиксели unmatched-pred             (ложные объекты)
 4. На уровне изображения — F-мера с beta=0.5 (precision весит в 5 раз
    больше recall — штраф за ложные срабатывания жёстче, чем за пропуски):
        F = (1+b²)·TP / ((1+b²)·TP + b²·FN + FP),  b = 0.5
 5. Итог соревнования — среднее F0.5 по изображениям, ВЗВЕШЕННОЕ
    по площади GT-гломерул на изображении (слайды без гломерул в GT
    дают 1.0 при пустом предсказании, иначе 0.0).

Реализация ниже — восстановление этой логики (та же, что в открытых
копиях скоринга организаторов). Запуск:

    python -m src.metrics_official --image-id 0486052bb \
        --submission outputs/preds/0486052bb_submission.csv
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

BETA = 0.5


def _component_arrays(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Возвращает (labels HxW int32, sizes, n) связных компонент бинарной маски."""
    from scipy import ndimage

    labels, n = ndimage.label(mask)
    if n == 0:
        return labels, np.zeros(0, dtype=np.int64), 0
    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    return labels, sizes.astype(np.int64), n


def _pairwise_dice(gt_labels: np.ndarray, n_gt: int,
                   pr_labels: np.ndarray, n_pr: int,
                   gt_sizes: np.ndarray, pr_sizes: np.ndarray) -> np.ndarray:
    """Dice(n,n) между каждой GT- и pred-компонентой (реализовано через
    разреженные пересечения, без O(n²·H·W))."""
    inter = np.zeros((n_gt, n_pr), dtype=np.int64)
    flat_gt = gt_labels.ravel()
    flat_pr = pr_labels.ravel()
    for g in range(1, n_gt + 1):
        pidx = np.flatnonzero(flat_gt == g)
        pj = flat_pr[pidx]
        pj = pj[pj > 0]
        if pj.size:
            cnt = np.bincount(pj, minlength=n_pr + 1)
            inter[g - 1] = cnt[1:]
    union = gt_sizes[:, None] + pr_sizes[None, :]
    return 2 * inter / np.maximum(union, 1)


def object_f05(gt_mask: np.ndarray, pred_mask: np.ndarray) -> float:
    """F0.5 уровня объектов для ОДНОГО изображения по правилам соревнования."""
    gt_labels, gt_sizes, n_gt = _component_arrays(gt_mask)
    pr_labels, pr_sizes, n_pr = _component_arrays(pred_mask)

    if n_gt == 0:
        return 1.0 if n_pr == 0 else 0.0

    dice = _pairwise_dice(gt_labels, n_gt, pr_labels, n_pr, gt_sizes, pr_sizes)
    gt_matched = (dice >= 0.5).any(axis=1)
    pr_matched = (dice >= 0.5).any(axis=0)

    # TP: пиксели предсказания, лежащие внутри matched-GT компонент
    matched_gt_ids = np.flatnonzero(gt_matched) + 1
    pred_in_matched = np.isin(pr_labels, matched_gt_ids) & (pr_labels > 0)
    tp = int(pred_in_matched.sum())
    # FN: площадь matched-GT минус TP + вся площадь unmatched-GT
    matched_gt_area = int(gt_sizes[matched_gt_ids - 1].sum()) if matched_gt_ids.size else 0
    unmatched_gt_area = int(gt_sizes[~gt_matched].sum()) if n_gt else 0
    fn = (matched_gt_area - tp) + unmatched_gt_area
    # FP: пиксели unmatched-pred компонент
    unmatched_pred_area = int(pr_sizes[~pr_matched].sum()) if n_pr else 0
    fp = unmatched_pred_area

    b2 = BETA * BETA
    denom = (1 + b2) * tp + b2 * fn + fp
    if denom == 0:
        return 0.0
    return (1 + b2) * tp / denom


def weighted_leaderboard(scores: list[float], weights: list[float]) -> float:
    """Итоговый скор: среднее F0.5, взвешенное по площади GT на слайде."""
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.sum() == 0:
        return float(s.mean())
    return float((s * w).sum() / w.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-id", required=True)
    ap.add_argument("--submission", default="outputs/submission.csv")
    ap.add_argument("--train-csv", default="data/raw/train.csv")
    ap.add_argument("--info-csv", default="data/raw/HuBMAP-20-dataset_information.csv")
    args = ap.parse_args()

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import pandas as pd
    from src.utils.rle import rle_decode

    csv.field_size_limit(1 << 30)
    tr = pd.read_csv(args.train_csv)
    gt_enc = str(tr.loc[tr.id == args.image_id, "encoding"].iloc[0])
    info = pd.read_csv(args.info_csv)
    irow = info[info.image_file.str.startswith(args.image_id)]
    H, W = int(irow.height_pixels.iloc[0]), int(irow.width_pixels.iloc[0])

    sub = pd.read_csv(args.submission)
    pred_enc = str(sub.loc[sub.id == args.image_id, "predicted"].iloc[0])

    gt = rle_decode(gt_enc, (H, W))
    pr = rle_decode(pred_enc, (H, W))
    score = object_f05(gt, pr)
    print(f"{args.image_id}: official F0.5 = {score:.4f} (вес = площадь GT {int(gt.sum())} px)")


if __name__ == "__main__":
    main()
