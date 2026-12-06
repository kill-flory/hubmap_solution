"""
Визуализация: наложение маски (GT или предсказанной) на изображение.
Полезно для отчёта/презентации и для визуальной отладки качества модели.
"""
from __future__ import annotations

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (255, 0, 0),
    alpha: float = 0.4,
) -> np.ndarray:
    """
    image: (H, W, 3), uint8, RGB
    mask:  (H, W), значения 0/1
    Возвращает изображение с полупрозрачной цветной маской поверх.
    """
    image = image.astype(np.float32)
    overlay = image.copy()
    color_arr = np.array(color, dtype=np.float32)

    mask_bool = mask.astype(bool)
    overlay[mask_bool] = (1 - alpha) * image[mask_bool] + alpha * color_arr

    return overlay.astype(np.uint8)


def save_comparison_figure(
    image: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    out_path: str,
    dice_score: float | None = None,
) -> None:
    """Сохраняет фигуру из 3 панелей: исходное изображение, GT-маска, предсказанная маска.
    Удобно для доклада: показывает конкретные примеры удачных/неудачных предсказаний."""
    if plt is None:
        raise ImportError("Для save_comparison_figure нужен matplotlib: pip install matplotlib")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image)
    axes[0].set_title("Исходный тайл")
    axes[0].axis("off")

    axes[1].imshow(overlay_mask(image, gt_mask, color=(0, 255, 0)))
    axes[1].set_title("Ground truth маска")
    axes[1].axis("off")

    title_pred = "Предсказание модели"
    if dice_score is not None:
        title_pred += f" (Dice={dice_score:.3f})"
    axes[2].imshow(overlay_mask(image, pred_mask, color=(255, 0, 0)))
    axes[2].set_title(title_pred)
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
