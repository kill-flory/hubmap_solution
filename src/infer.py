"""
Инференс на WSI: потоковая нарезка тайлов с диска -> предсказание модели ->
сшивка карты вероятностей (окно Ханна — мягкое усреднение в перекрытиях,
без видимых «швов» box-усреднения) -> постобработка -> RLE.

Запуск:
    # один файл:
    python -m src.infer --config configs/baseline.yaml \
        --checkpoint outputs/checkpoints/best_epoch12_dice0.8700_fold0.pt \
        --image data/raw/train/xxx.tif --image-id xxx --overlay outputs/xxx.png

    # весь датасет из папки + submission.csv:
    python -m src.infer --config configs/baseline.yaml \
        --checkpoint ... --images-dir data/raw/test --out outputs/submission.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from src.utils.config import load_config
from src.utils.rle import rle_encode
from src.data.tiling import WSIReader, generate_tile_coords
from src.data.augmentations import get_valid_augmentations
from src.models.unet import build_model_from_config

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def load_model(cfg, checkpoint_path: str, device: str) -> torch.nn.Module:
    # веса всё равно перезаписываются чекпоинтом: не тянем ImageNet из HF
    pretrained = cfg.model.pretrained
    cfg.model.pretrained = False
    model = build_model_from_config(cfg)
    cfg.model.pretrained = pretrained
    ck = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"Чекпоинт: epoch={ck.get('epoch')} val_dice={ck.get('val_dice')}")
    return model


def hann_window_2d(size: int, min_value: float = 0.1) -> np.ndarray:
    """2D окно Ханна: веса затухают к краям тайла — артефакты границ подавляются."""
    w1d = np.hanning(size + 2)[1:-1].astype(np.float32)
    w = np.outer(w1d, w1d)
    return np.clip(w, min_value, None)


# Слайды крупнее этого числа пикселей не помещаются в RAM как float32-карта
# (1e9 px -> 4 ГБ), поэтому карты вероятностей/веса пишутся в memmap на диск.
BIG_SLIDE_PX = 1_000_000_000
# с какого размера включать полосовую постобработку (int32-метки cv2 = 4 байта/px)
BIG_MASK_PX = 300_000_000


def _scratch_array(shape: tuple[int, int], dtype, prefix: str) -> np.memmap:
    """Временный memmap-массив на диске (outputs/tmp), чтобы не держать
    многогигабайтные карты в оперативной памяти."""
    tmpdir = Path("outputs/tmp")
    tmpdir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=prefix, suffix=".mmap", dir=tmpdir)
    os.close(fd)
    return np.memmap(name, dtype=dtype, mode="w+", shape=shape)


@torch.no_grad()
def predict_tile(model, tile: np.ndarray, transforms, device: str, tta: bool = True) -> np.ndarray:
    augmented = transforms(image=tile)
    tensor = augmented["image"].unsqueeze(0).to(device)
    probs = model.predict_proba(tensor)[0, 0].float().cpu().numpy()

    if tta:  # флипы: предсказания усредняются после обратного отражения
        for flip in (np.fliplr, np.flipud):
            t = transforms(image=flip(tile).copy())["image"].unsqueeze(0).to(device)
            p = model.predict_proba(t)[0, 0].float().cpu().numpy()
            probs = np.stack([probs, flip(p)]).mean(0)
    return probs


def _thumb_scale(height: int, width: int, max_side: int = 4096) -> int:
    """Степень двойки s, при которой слайд уменьшается до <= max_side px
    (s делит tile_size=512 -> тайловая сетка ложится ровно)."""
    import math

    s = 1
    while max(height, width) // s > max_side and s < 512:
        s *= 2
    return s


@torch.no_grad()
def predict_wsi(model, image_path: str | Path, cfg, device: str,
                thumb: bool = False) -> "np.ndarray | tuple[np.ndarray, np.ndarray]":
    """Карту вероятностей (H, W) float32 по всему срезу, читая его по тайлам.
    При thumb=True дополнительно возвращает RGB-превью всего слайда (1/s масштаба),
    собранное из тех же тайлов — без повторного чтения файла."""
    with WSIReader(image_path) as reader:
        height, width = reader.shape
        tile_size = cfg.data.tile_size
        coords = generate_tile_coords(height, width, tile_size, cfg.data.overlap)
        transforms = get_valid_augmentations(tile_size)
        window = hann_window_2d(tile_size)

        prob_map = np.zeros((height, width), dtype=np.float32)
        # весовая карта: float16 достаточно (окна 0.1..1, сумма ~1.3) — экономит
        # ~1.8 ГБ RAM на гигантских canvas (40000x60000)
        weight_map = np.zeros((height, width), dtype=np.float16)
        if height * width > BIG_SLIDE_PX:
            stem = Path(image_path).stem
            prob_map = _scratch_array((height, width), np.float32, f"prob_{stem}_")
            weight_map = _scratch_array((height, width), np.float16, f"weight_{stem}_")
            print(f"  слайд {height}×{width}: карты выгружены в memmap (RAM-friendly)",
                  flush=True)

        s = _thumb_scale(height, width) if thumb else 1
        thumb_canvas = (
            np.zeros(((height + s - 1) // s, (width + s - 1) // s, 3), dtype=np.uint8)
            if thumb else None
        )

        for i, (y, x) in enumerate(coords):
            tile = reader.read_region(y, x, tile_size, tile_size)
            if tile.ndim == 2:
                tile = tile[..., None]
            if tile.shape[2] == 1:
                # часть тестовых WSI — одноканальные (grayscale): сеть ждёт RGB
                tile = np.repeat(tile, 3, axis=-1)
            elif tile.shape[2] == 2:
                tile = np.repeat(tile[..., :1], 3, axis=-1)
            elif tile.shape[2] >= 3:
                tile = tile[..., :3]
            tile = np.ascontiguousarray(tile)
            if thumb:
                th = cv2.resize(np.ascontiguousarray(tile),
                                (tile_size // s, tile_size // s), interpolation=cv2.INTER_AREA)
                ty, tx = y // s, x // s
                thumb_canvas[ty: ty + th.shape[0], tx: tx + th.shape[1]] = th
            probs = predict_tile(model, tile, transforms, device, tta=cfg.inference.tta)
            prob_map[y : y + tile_size, x : x + tile_size] += probs * window
            weight_map[y : y + tile_size, x : x + tile_size] += window
            if (i + 1) % 100 == 0 or i == len(coords) - 1:
                print(f"  тайлов обработано: {i + 1}/{len(coords)}", flush=True)

        weight_map[weight_map == 0] = 1.0
        np.divide(prob_map, weight_map, out=prob_map)
        if isinstance(weight_map, np.memmap):
            wname = weight_map.filename
            weight_map.flush()
            del weight_map
            try:
                os.unlink(wname)
            except OSError:
                pass
        if thumb:
            return prob_map, thumb_canvas
        return prob_map


def postprocess(prob_map: np.ndarray, threshold: float, min_area_px: int = 0) -> np.ndarray:
    """Порог + удаление мелких связных компонент (< min_area_px) — основной
    подавитель ложных срабатываний на капиллярах/артефактах окраски.

    Для больших слайдов (> BIG_MASK_PX) обработка идёт полосами с перекрытием
    halo: cv2-метки int32 на весь срез заняли бы 4 байта × H × W (до 5.4 ГБ),
    поэтому компоненты ищутся в окне с запасом, а в результат пишутся только
    «свои» строки полосы. Компонента у шва полностью видна в обоих окнах,
    так что решение о фильтрации согласовано.
    """
    if cv2 is None or min_area_px <= 1 or prob_map.size <= BIG_MASK_PX:
        binary = (prob_map > threshold).astype(np.uint8)
        if min_area_px > 1 and cv2 is not None:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            if n > 1:
                keep = np.zeros(n, dtype=bool)
                keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area_px
                binary = keep[labels].astype(np.uint8)
        return binary

    h, w = prob_map.shape
    stem = Path(getattr(prob_map, "filename", "mask")).stem[:24]
    out = _scratch_array((h, w), np.uint8, f"binary_{stem}_")
    band, halo = 2048, 512
    for y0 in range(0, h, band):
        y1 = min(h, y0 + band)
        wy0, wy1 = max(0, y0 - halo), min(h, y1 + halo)
        sub = np.asarray(prob_map[wy0:wy1]) > threshold
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            sub.astype(np.uint8), connectivity=8)
        if n > 1:
            keep = np.zeros(n, dtype=bool)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area_px
            sub = keep[labels]
        out[y0:y1] = sub[y0 - wy0: y0 - wy0 + (y1 - y0)]
        del sub, labels
    out.flush()
    return out


def _downsample_mask(binary: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Уменьшает бинарную маску всего среза до (out_h, out_w) полосами по строкам:
    полный uint8-слепок (0.9 ГБ для слайда 35k×26k) в память не создаётся."""
    h, w = binary.shape
    out = np.zeros((out_h, out_w), dtype=np.uint8)
    band_out = 64
    for ty0 in range(0, out_h, band_out):
        ty1 = min(out_h, ty0 + band_out)
        y0 = min(h, int(ty0 * h / out_h))
        y1 = max(y0 + 1, min(h, int(np.ceil(ty1 * h / out_h))))
        band = binary[y0:y1].astype(np.uint8) * 255
        out[ty0:ty1] = cv2.resize(band, (out_w, ty1 - ty0), interpolation=cv2.INTER_AREA)
    return out


def save_overlay(thumb: np.ndarray, binary_mask: np.ndarray, out_png: str | Path):
    """PNG-превью ВСЕГО среза: полупрозрачная красная маска поверх ткани.

    thumb — RGB-превью, собранное в predict_wsi из тех же тайлов (без повторного
    чтения TIFF). Маска уменьшается полосами, поэтому памяти нужно мало.
    """
    if cv2 is None:
        return
    thumb = np.ascontiguousarray(thumb[..., :3])
    th, tw = thumb.shape[:2]
    mask_small = _downsample_mask(binary_mask, th, tw)

    overlay = thumb.copy()
    sel = mask_small > 127
    overlay[sel] = (overlay[sel] * 0.45 + np.array([255, 0, 0]) * 0.55).astype(np.uint8)

    # ограничиваем итоговый PNG разумным размером (длинная сторона <= 4096)
    scale = min(1.0, 4096 / max(overlay.shape[:2]))
    if scale < 1.0:
        overlay = cv2.resize(
            overlay,
            (max(1, int(overlay.shape[1] * scale)), max(1, int(overlay.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"Оверлей сохранён: {out_png} ({overlay.shape[1]}×{overlay.shape[0]})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--image-id", type=str, default=None)
    parser.add_argument("--images-dir", type=str, default=None, help="пакетный режим: папка *.tif")
    parser.add_argument("--out", type=str, default=None, help="куда писать submission.csv")
    parser.add_argument("--overlay", type=str, default=None, help="PNG превью (одиночный режим)")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--no-tta", action="store_true", help="выключить флипы (инференс ~в 3 раза быстрее)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.no_tta:
        cfg.inference.tta = False
    device = cfg.train.device if torch.cuda.is_available() else "cpu"
    threshold = args.threshold if args.threshold is not None else cfg.inference.threshold
    min_area = getattr(cfg.inference, "min_component_area", 0)

    model = load_model(cfg, args.checkpoint, device)

    jobs: list[tuple[str, str]] = []
    if args.image:
        jobs.append((args.image, args.image_id or Path(args.image).stem))
    elif args.images_dir:
        for p in sorted(Path(args.images_dir).glob("*.tif")) + sorted(Path(args.images_dir).glob("*.tiff")):
            jobs.append((str(p), p.stem))
    else:
        parser.error("Нужно указать --image или --images-dir")

    rows = []
    tmp_files: list[str] = []
    for path, image_id in jobs:
        print(f"Инференс {image_id} ({path}) ...")
        want_overlay = bool(args.overlay and len(jobs) == 1)
        result = predict_wsi(model, path, cfg, device, thumb=want_overlay)
        prob_map, thumb = result if want_overlay else (result, None)
        binary = postprocess(prob_map, threshold, min_area)
        rows.append((image_id, rle_encode(binary)))
        if want_overlay:
            save_overlay(thumb, binary, args.overlay)
        for arr in (prob_map, binary):
            if isinstance(arr, np.memmap):
                tmp_files.append(arr.filename)
        del prob_map, binary, thumb

    for name in tmp_files:
        try:
            os.unlink(name)
        except OSError:
            pass

    out_path = Path(args.out or "outputs/submission.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "predicted"])
        writer.writerows(rows)
    print(f"Записано {len(rows)} строк -> {out_path}")


if __name__ == "__main__":
    main()
