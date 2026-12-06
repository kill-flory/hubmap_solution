"""
Метрики оценки качества сегментации: Dice, IoU, Precision/Recall (попиксельно),
а также object-level recall (сколько отдельных гломерул найдено хотя бы частично).
"""
from __future__ import annotations

import numpy as np
import torch

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover
    ndimage = None


@torch.no_grad()
def dice_coefficient(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> float:
    preds = (torch.sigmoid(preds) > threshold).float()
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1)
    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean().item()


@torch.no_grad()
def iou_score(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> float:
    preds = (torch.sigmoid(preds) > threshold).float()
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1) - intersection
    iou = (intersection + eps) / (union + eps)
    return iou.mean().item()


@torch.no_grad()
def precision_recall(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7):
    preds = (torch.sigmoid(preds) > threshold).float()
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    tp = (preds * targets).sum(dim=1)
    fp = (preds * (1 - targets)).sum(dim=1)
    fn = ((1 - preds) * targets).sum(dim=1)

    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    return precision.mean().item(), recall.mean().item()


@torch.no_grad()
def dice_per_sample(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> torch.Tensor:
    """Dice по каждому образцу батча -> tensor (B,). Позволяет агрегировать
    метрику по группам (домен FF/FFPE, наличие GT) вне training loop."""
    p = (torch.sigmoid(preds) > threshold).float().flatten(1)
    t = targets.flatten(1)
    inter = (p * t).sum(1)
    dice = (2 * inter + eps) / (p.sum(1) + t.sum(1) + eps)
    return dice


@torch.no_grad()
def iou_per_sample(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> torch.Tensor:
    p = (torch.sigmoid(preds) > threshold).float().flatten(1)
    t = targets.flatten(1)
    inter = (p * t).sum(1)
    union = p.sum(1) + t.sum(1) - inter
    return (inter + eps) / (union + eps)


def object_level_recall(pred_mask: np.ndarray, gt_mask: np.ndarray, min_overlap: float = 0.1) -> float:
    """Доля отдельных объектов (гломерул) из GT-маски, для которых найдено
    хотя бы min_overlap доли пересечения с предсказанием.
    pred_mask, gt_mask — 2D бинарные numpy-массивы (H, W) для ОДНОГО изображения."""
    if ndimage is None:
        raise ImportError("Нужен пакет scipy: pip install scipy")

    gt_labeled, n_objects = ndimage.label(gt_mask)
    if n_objects == 0:
        return float("nan")  # нет объектов в GT — метрика не определена

    found = 0
    for obj_id in range(1, n_objects + 1):
        obj_mask = gt_labeled == obj_id
        obj_area = obj_mask.sum()
        overlap = (obj_mask & pred_mask.astype(bool)).sum()
        if obj_area > 0 and (overlap / obj_area) >= min_overlap:
            found += 1

    return found / n_objects


if __name__ == "__main__":
    logits = torch.randn(4, 1, 64, 64)
    targets = (torch.rand(4, 1, 64, 64) > 0.8).float()

    print("Dice:", dice_coefficient(logits, targets))
    print("IoU:", iou_score(logits, targets))
    print("Precision/Recall:", precision_recall(logits, targets))
