"""
Проверка, что окружение настроено верно и все модули импортируются/работают,
БЕЗ реальных данных датасета: генерируется крошечный синтетический «датасет»
(два tiled-TIFF + train_rle.csv) и прогоняется весь путь:
prepare -> dataset -> forward/loss -> metrics -> infer (1 тайл) -> RLE.

Запуск:
    python sanity_check.py
"""
import tempfile
from pathlib import Path

import numpy as np
import torch


def check_config():
    from src.utils.config import load_config

    cfg = load_config("configs/baseline.yaml")
    assert cfg.data.tile_size == 512
    assert cfg.data.min_gt_frac > 0
    print("[OK] Конфиг загружается корректно.")


def check_rle():
    from src.utils.rle import rle_decode, rle_decode_region, rle_encode

    rng = np.random.default_rng(1)
    mask = (rng.random((33, 47)) > 0.8).astype(np.uint8)
    encoded = rle_encode(mask)
    assert np.array_equal(mask, rle_decode(encoded, mask.shape))
    region = rle_decode_region(encoded, mask.shape, 5, 20, 7, 30)
    assert np.array_equal(region, mask[5:20, 7:30])
    print("[OK] RLE encode / decode / decode_region работают.")


def check_mini_dataset(tmp: str):
    """Синтетический raw-датасет: tiled TIFF (чтобы WSIReader читал областями) + RLE."""
    import tifffile

    from src.data.prepare import prepare_tiles
    from src.utils.rle import rle_encode

    raw, out = Path(tmp) / "raw", Path(tmp) / "tiles"
    (raw / "train").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    encodings = []
    for name in ("slideA", "slideB"):
        img = np.full((1100, 1300, 3), 245, dtype=np.uint8)  # белый фон
        img[100:900, 100:1100] = rng.integers(60, 200, (800, 1000, 3), dtype=np.uint8)  # ткань
        gt = np.zeros((1100, 1300), dtype=np.uint8)
        gt[200:400, 200:400] = 1
        gt[600:750, 700:900] = 1
        # tile=True -> internally tiled TIFF, который можно читать областями
        tifffile.imwrite(raw / "train" / f"{name}.tif", img, tile=(128, 128), photometric="rgb")
        encodings.append((name, rle_encode(gt)))

    with open(raw / "train_rle.csv", "w", encoding="utf-8") as fh:
        fh.write("id,encoding\n")
        for sid, enc in encodings:
            fh.write(f'{sid},"{enc}"\n')

    prepare_tiles(
        raw_dir=raw, out_dir=out, tile_size=256, overlap=32,
        tissue_threshold=0.05, min_gt_frac=0.001, bg_ratio=0.2, n_folds=2, seed=7,
    )
    import pandas as pd

    meta = pd.read_csv(out / "meta.csv")
    assert len(meta) > 0 and set(meta["fold"].unique()) <= {0, 1}
    gt_tiles = meta[meta["has_gt"] == 1]
    assert len(gt_tiles) >= 2, "тайлы с разметкой не найдены"
    print(f"[OK] prepare_tiles: {len(meta)} тайлов, {len(gt_tiles)} с GT, folds: {sorted(meta['fold'].unique())}")
    return out, meta


def check_dataset_and_forward(tiles_dir: Path):
    from src.data.augmentations import get_train_augmentations
    from src.data.dataset import HubmapTileDataset
    from src.losses import BCEDiceLoss
    from src.metrics import dice_per_sample
    from src.models.unet import HubmapUNet

    ds = HubmapTileDataset(
        tiles_dir=tiles_dir, meta_csv=tiles_dir / "meta.csv",
        fold=0, n_folds=2, mode="train",
        transforms=get_train_augmentations(256),
    )
    image, mask = ds[0]
    assert image.shape == (3, 256, 256) and mask.shape == (1, 256, 256)

    model = HubmapUNet(pretrained=False)  # без скачивания весов — быстрая проверка
    out = model(image.unsqueeze(0))
    assert out.shape[-2:] == (256, 256)
    loss = BCEDiceLoss()(out, mask.unsqueeze(0))
    d = dice_per_sample(out, mask.unsqueeze(0))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[OK] Dataset+forward+loss: out={tuple(out.shape)}, loss={loss.item():.4f}, "
          f"dice={d[0].item():.4f}, параметров={n_params:,}")

    # один шаг оптимизации, чтобы убедиться, что градиенты текут
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss.backward()
    optimizer.step()
    print("[OK] backward()/step() проходят без ошибок.")


def check_infer_stitching():
    from src.infer import hann_window_2d, postprocess
    from src.data.tiling import generate_tile_coords

    w = hann_window_2d(64)
    assert w.shape == (64, 64) and w.min() >= 0.1 - 1e-6
    H, W = 210, 190
    coords = generate_tile_coords(H, W, 64, 16)
    covered = np.zeros((H, W), bool)
    for y, x in coords:
        covered[y : y + 64, x : x + 64] = True
    assert covered.all(), "сетка тайлов не покрывает изображение целиком"

    prob = np.zeros((50, 50), np.float32)
    prob[10:14, 10:14] = 0.9   # объект 16 px
    prob[30:45, 30:45] = 0.9   # объект 225 px
    out = postprocess(prob, threshold=0.5, min_area_px=50)
    assert out.sum() == 225, f"min_component_area сработал неверно: {out.sum()}"
    print("[OK] Infer: ханнов.window, покрытие сетки, постобработка (удаление мелких компонент).")


def main():
    print("Запуск проверки окружения (синтетический мини-датасет)...\n")
    check_config()
    check_rle()
    with tempfile.TemporaryDirectory(prefix="hubmap_sanity_") as tmp:
        tiles_dir, _ = check_mini_dataset(tmp)
        check_dataset_and_forward(tiles_dir)
    check_infer_stitching()
    print("\nВсё в порядке — базовый проект готов к работе.")


if __name__ == "__main__":
    main()
