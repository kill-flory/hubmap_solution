"""
Визуализация архитектуры модели HuBMAP (EfficientNet-B2 + ASPP + U-Net-декодер)
и карт признаков, которые она строит на реальном тайле.

Запуск:
    python scripts/visualize_model.py                    # схема + summary
    python scripts/visualize_model.py --tile data/tiles/images/xxx.png \
        --mask data/tiles/masks/xxx.png                  # + карты активаций

Выход:
    outputs/model_architecture.png  — схема сети с размерами тензоров
    outputs/model_summary.txt       — число параметров по модулям
    outputs/feature_maps.png        — что «видит» сеть на каждом уровне
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.models.unet import HubmapUNet

OUT = ROOT / "outputs"


# ---------------------------------------------------------------------------
# 1. Числа: параметры и формы тензоров
# ---------------------------------------------------------------------------
def collect_summary(model: HubmapUNet, device: str = "cpu") -> tuple[str, list]:
    model.eval().to(device)
    x = torch.randn(1, 3, 512, 512, device=device)
    feats = [f.detach().cpu() for f in model.encoder(x)]
    dec_outs: list[tuple[str, torch.Tensor]] = []

    def hook(name):
        def _h(_m, _i, out):
            dec_outs.append((name, out.detach().cpu()))

        return _h

    handles = [model.decoder.aspp.register_forward_hook(hook("ASPP"))]
    handles += [
        b.register_forward_hook(hook(f"Decoder {i + 1}"))
        for i, b in enumerate(model.decoder.blocks)
    ]
    with torch.no_grad():
        logits = model(x)
    for h in handles:
        h.remove()

    def n(mod):
        return sum(p.numel() for p in mod.parameters())

    lines = [
        "HuBMAP UNet: EfficientNet-B2 (ImageNet) + ASPP + U-Net decoder",
        "=" * 66,
        f"{'всего параметров':38s}{n(model):>14,}",
        f"{'  энкодер (EfficientNet-B2)':38s}{n(model.encoder):>14,}",
        f"{'  декодер (ASPP + блоки)':38s}{n(model.decoder):>14,}",
        f"{'    ASPP':38s}{n(model.decoder.aspp):>14,}",
    ]
    for i, b in enumerate(model.decoder.blocks):
        lines.append(f"{f'    DecoderBlock {i + 1}':38s}{n(b):>14,}")
    lines += [f"{'  голова 1x1':38s}{n(model.head):>14,}", ""]
    lines.append("Формы тензоров для входа 1x3x512x512:")
    lines.append(f"  {'input':22s} -> (1, 3, 512, 512)")
    for i, f in enumerate(feats):
        lines.append(f"  {'encoder feature ' + str(i + 1):22s} -> {tuple(f.shape)}")
    for name, t in dec_outs:
        lines.append(f"  {name:22s} -> {tuple(t.shape)}")
    lines.append(f"  {'logits':22s} -> {tuple(logits.shape)}")
    lines.append(f"  {'sigmoid(prob)':22s} -> {tuple(logits.shape)}  (тот же размер, что вход)")
    lines.append("")
    lines.append("Поток данных: 512 -> 128 -> 64 -> 32 -> 16 (энкодер), "
                 "ASPP, затем 32 -> 64 -> 128 -> 256 -> 512 (декодер).")
    lines.append("Skip-connections: 120@32, 48@64, 24@128 — конкатенация с upsampled картами.")
    lines.append("Голова даёт 256x256, финальный bilinear upsample x2 -> 512x512.")
    return "\n".join(lines), [tuple(f.shape) for f in feats]


# ---------------------------------------------------------------------------
# 2. Схема архитектуры
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, color, fontsize=9, text_color="black"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.015",
            linewidth=1.1, edgecolor="#444444", facecolor=color,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=text_color, linespacing=1.25)


def _arrow(ax, p0, p1, dashed=False, color="#444444", lw=1.2):
    ax.add_patch(
        FancyArrowPatch(
            p0, p1, arrowstyle="-|>", mutation_scale=11,
            linewidth=lw, color=color,
            linestyle=(0, (4, 3)) if dashed else "solid",
            shrinkA=1, shrinkB=1,
        )
    )


def draw_architecture(out_png: Path):
    fig, ax = plt.subplots(figsize=(16, 9.4))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.4)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    fig.text(0.5, 0.972, "HuBMAP: EfficientNet-B2 + ASPP + U-Net-декодер",
             ha="center", va="center", fontsize=17, fontweight="bold")
    fig.text(0.5, 0.935, "вход 512×512 RGB → маска гломерул 512×512 (1 канал, sigmoid)",
             ha="center", va="center", fontsize=10.5, color="#555555")

    blue, yellow, green, red = "#dbeafe", "#fef3c7", "#dcfce7", "#fecaca"

    # ------------------------- энкодер (слева, вниз) -------------------------
    _box(ax, 0.5, 8.35, 2.9, 0.55, "вход: 3×512×512", "#f3f4f6", 10)
    enc = [
        ("Stem + MBConv (×N)\n24×128×128  (/4)", 7.15),
        ("MBConv блоки\n48×64×64  (/8)", 6.0),
        ("MBConv + SE\n120×32×32  (/16)", 4.85),
        ("MBConv + SE\n352×16×16  (/32)", 3.7),
    ]
    for label, y in enc:
        _box(ax, 0.5, y, 2.9, 0.85, label, blue, 9.2)
    ax.text(1.95, 3.2, "EfficientNet-B2, ImageNet\n7.2 млн параметров",
            ha="center", va="center", fontsize=8.8, color="#1e40af", style="italic")

    for y0, y1 in [(8.35, 8.0), (7.15, 6.85), (6.0, 5.7), (4.85, 4.55)]:
        _arrow(ax, (1.95, y0), (1.95, y1))

    # --------------------------- ASPP (дно U) --------------------------------
    ax.text(7.0, 3.35, "ASPP — контекст 4 масштабов", ha="center",
            fontsize=11, fontweight="bold")
    for i, (x, d) in enumerate(zip([4.6, 5.85, 7.1, 8.35], [1, 6, 12, 18])):
        _box(ax, x, 2.35, 1.05, 0.62, f"3×3 conv\nd={d}", yellow, 8.5)
        _arrow(ax, (x + 0.525, 2.35), (7.0, 1.95), color="#b45309", lw=1.0)
    _box(ax, 4.6, 1.25, 4.8, 0.58,
         "concat 4×256 → 1×1 conv\n→ 256×16×16", "#fde68a", 9.2)

    # энкодер -> ASPP (диагональ в пустой зоне)
    _arrow(ax, (3.4, 4.05), (4.85, 2.5), lw=1.6, color="#1d4ed8")

    # ------------------------- декодер (справа, вверх) ----------------------
    dec = [
        ("up ×2 + concat 120\n→ 256×32×32", 3.7),
        ("up ×2 + concat 48\n→ 128×64×64", 4.85),
        ("up ×2 + concat 24\n→ 64×128×128", 6.0),
        ("up ×2 (без skip)\n→ 32×256×256", 7.15),
    ]
    for label, y in dec:
        _box(ax, 11.4, y, 3.0, 0.85, label, green, 9.2)
    _box(ax, 11.4, 8.28, 3.0, 0.62,
         "1×1 conv → 1 канал · bilinear ×2\nмаска 1×512×512", red, 8.8)

    # ASPP -> первый блок декодера (заходим справа-снизу)
    _arrow(ax, (9.4, 1.54), (12.0, 3.7), lw=1.6, color="#15803d")
    for y0, y1 in [(3.7, 4.85), (4.85, 6.0), (6.0, 7.15), (7.15, 8.28)]:
        _arrow(ax, (12.9, y0 + 0.85), (12.9, y1))

    # ---------------------- skip-connections (пунктир) -----------------------
    skips = [
        ((3.4, 5.28), (11.4, 4.12), "skip 120×32×32  (/16)", "#9333ea"),
        ((3.4, 6.43), (11.4, 5.27), "skip 48×64×64  (/8)", "#7c3aed"),
        ((3.4, 7.58), (11.4, 6.42), "skip 24×128×128  (/4)", "#6d28d9"),
    ]
    for p0, p1, lab, col in skips:
        _arrow(ax, p0, p1, dashed=True, color=col, lw=1.4)
        mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        ax.text(mx, my + 0.16, lab, ha="center", fontsize=8, color=col,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2))

    fig.text(0.5, 0.012,
             "Потери: BCE(0.5) + Dice(0.5) · AMP · аугментации (flip/rotate/scale/color) · "
             "групповой k-fold по пациентам",
             ha="center", fontsize=9, color="#666666")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Схема сохранена: {out_png}")


# ---------------------------------------------------------------------------
# 3. Карты признаков на реальном тайле
# ---------------------------------------------------------------------------
def _norm(t: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(t, 1), np.percentile(t, 99)
    return np.clip((t - lo) / max(hi - lo, 1e-6), 0, 1)


@torch.no_grad()
def visualize_features(tile_png: Path, mask_png: Path | None, out_png: Path, device: str):
    import cv2

    model = HubmapUNet(pretrained=False).eval().to(device)
    ckpt = OUT / "checkpoints" / "best_epoch19_dice0.9176_fold0.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        print(f"Веса загружены из {ckpt.name}")
    else:
        print("ВНИМАНИЕ: чекпоинт не найден, веса случайные")

    rgb = cv2.cvtColor(cv2.imread(str(tile_png)), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).float().permute(2, 0, 1)[None] / 255.0
    x = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False).to(device)

    enc_feats = [f.detach().float().cpu().numpy() for f in model.encoder(x)]

    stages: list[tuple[str, np.ndarray]] = []

    def hook(name):
        def _h(_m, _i, out):
            t = out.detach().float().cpu().numpy()
            stages.append((name, t))

        return _h

    handles = [model.decoder.aspp.register_forward_hook(hook("ASPP"))]
    handles += [
        b.register_forward_hook(hook(f"декодер {i + 1}"))
        for i, b in enumerate(model.decoder.blocks)
    ]
    logits = model(x)
    prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    for h in handles:
        h.remove()

    rows: list[tuple[str, list[np.ndarray]]] = []
    for i, f in enumerate(enc_feats):
        rows.append((f"энкодер {i + 1}: {f.shape[1]}×{f.shape[2]}×{f.shape[3]}",
                     [f[0, c] for c in range(min(4, f.shape[1]))]))
    for name, t in stages:
        rows.append((f"{name}: {t.shape[1]}×{t.shape[2]}×{t.shape[3]}",
                     [t[0, c] for c in range(min(4, t.shape[1]))]))
    # финальный ряд: вход / GT / вероятность / наложение
    rgb_f = rgb.astype(np.float32) / 255.0
    pred = (prob > 0.5).astype(np.float32)
    if mask_png is not None and Path(mask_png).exists():
        gt_raw = cv2.imread(str(mask_png), cv2.IMREAD_GRAYSCALE)
        gt = (gt_raw > 127).astype(np.float32)
        if gt.shape != (512, 512):
            gt = cv2.resize(gt, (512, 512), interpolation=cv2.INTER_NEAREST)
        gt_vis = gt
    else:
        gt_vis = np.zeros((512, 512), np.float32)

    overlay = rgb_f.copy()
    overlay[pred > 0.5] = overlay[pred > 0.5] * 0.45 + np.array([1.0, 0.1, 0.1]) * 0.55
    if gt_vis.any():
        contours, _ = cv2.findContours(gt_vis.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0.1, 1.0, 0.1), 2)

    rows.append(("итог: вход / GT врача / P(гломерула) / наложение",
                 [rgb_f, gt_vis, prob, overlay]))
    labels4 = ["вход (RGB)", "GT-разметка", "вероятность (sigmoid)", "наложение: красное=pred, зелёный контур=GT"]

    ncols = 4
    nrows = len(rows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 2.05 * nrows))
    fig.suptitle("Что видит сеть: активации по уровням (первые 4 канала)\n"
                 f"тайл {Path(tile_png).name}", fontsize=13, y=0.999)
    for r, (label, maps) in enumerate(rows):
        for c in range(ncols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(maps):
                m = maps[c]
                if m.shape != (512, 512):
                    m = cv2.resize(m, (512, 512), interpolation=cv2.INTER_AREA)
                if m.ndim == 3:
                    ax.imshow(np.clip(m, 0, 1))
                else:
                    is_out = r == nrows - 1
                    cmap = "gray" if is_out else "inferno"
                    ax.imshow(_norm(m) if m.max() > 1.0 else m, cmap=cmap,
                              vmin=0, vmax=1)
                if c == 0:
                    ax.set_title(label, loc="left", fontsize=8.5, pad=3)
                if r == nrows - 1:
                    ax.set_title(labels4[c], loc="left", fontsize=8, pad=3,
                                 color="#555555")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Карты признаков сохранены: {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", type=str, default=None, help="PNG тайла для карт активаций")
    ap.add_argument("--mask", type=str, default=None, help="PNG GT-маски к тайлу")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = HubmapUNet(pretrained=False)
    summary, _ = collect_summary(model, "cpu")
    OUT.mkdir(exist_ok=True)
    (OUT / "model_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"\nSummary сохранён: {OUT / 'model_summary.txt'}")

    draw_architecture(OUT / "model_architecture.png")

    if args.tile:
        visualize_features(Path(args.tile), Path(args.mask) if args.mask else None,
                           OUT / "feature_maps.png", args.device)


if __name__ == "__main__":
    main()
