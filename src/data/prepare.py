"""
Подготовка тайлов из сырого датасета Kaggle (HuBMAP - Hacking the Kidney).

Ожидаемая структура после scripts/setup_data.py --all --extract:

    data/raw/
        train/*.tif                  # WSI (PAS-окраска)
        train_rle.csv                # id,encoding  (RLE-разметка гломерул)
        metadata.csv                 # case-level метаданные (пол, возраст, FF/FFPE...)

Результат (то, что читает HubmapTileDataset):

    data/tiles/
        images/<wsi>_<y>_<x>.png
        masks/<wsi>_<y>_<x>.png      # 0/255
        meta.csv                     # tile_id,wsi_id,patient_id,domain,has_gt,gt_frac,fold

Ключевые соображения (см. заметки 01/02/05):
- WSI и RLE-маска декодируются ПО ТАЙЛАМ (WSIReader + rle_decode_region),
  чтобы не грузить в память срезы размером 40 000×40 000 px (несколько ГБ).
- Тайлы одного WSI/пациента не пересекают fold'ы: group k-fold по patient_id.
- `bg_ratio` оставляет немного тайлов «ткань без гломерул», чтобы модель
  училась подавлять ложные срабатывания (иначе на чистом фоне FP разлетаются).
- `domain` (FF/FFPE) подхватывается из metadata.csv, если там есть колонка
  final_assay — для отдельной валидации по доменам (заметка 05).

Запуск:
    python -m src.data.prepare --config configs/baseline.yaml
    python -m src.data.prepare --raw data/raw --out data/tiles --tile-size 512 --overlap 64
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from src.data.tiling import WSIReader, generate_tile_coords, is_tissue_tile
from src.utils.rle import rle_decode_region

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


# ---------------------------------------------------------------------------
# Чтение файлов разметки/метаданных
# ---------------------------------------------------------------------------
def load_rle(csv_path: str | Path) -> dict[str, str]:
    """train.csv / train_rle.csv: колонки 'id', 'encoding'. -> {id: rle_string}."""
    # RLE одного среза — мегабайты текста: поднимаем лимит поля csv (по умолчанию 128КБ)
    try:
        csv.field_size_limit(2**31 - 1)
    except OverflowError:
        csv.field_size_limit(1 << 30)
    encodings: dict[str, str] = {}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rid = (row.get("id") or "").strip()
            enc = (row.get("encoding") or "").strip()
            if rid:
                encodings[rid] = enc
    return encodings


def load_metadata(csv_path: str | Path) -> dict[str, dict]:
    """HuBMAP-20-dataset_information.csv -> {stem(image_file): row}.
    Полезные колонки: image_file, width_pixels, height_pixels, patient_number,
    glomerulus_segmentation_file, anatomical_structures_segmention_file,
    percent_cortex/medulla, sex, age, ..."""
    meta: dict[str, dict] = {}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = row.get("image_file") or row.get("case_id") or row.get("sample_id") or row.get("id")
            if key:
                stem = str(key).rsplit(".", 1)[0]
                meta[stem] = row
    return meta


def find_train_images(raw_dir: Path) -> list[Path]:
    """TIFF-изображения лежат либо в raw/train/, либо прямо в raw/."""
    for sub in ("train", "."):
        imgs = sorted((raw_dir / sub).glob("*.tif")) + sorted((raw_dir / sub).glob("*.tiff"))
        if imgs:
            return imgs
    return []


def match_metadata(image_id: str, meta: dict[str, dict]) -> dict:
    """Пытаемся связать id изображения с метаданными: точное совпадение,
    совпадение с префиксом id (format 'case_01') или по подстроке sample_id."""
    if image_id in meta:
        return meta[image_id]
    prefix = image_id.split("_")[0]
    if prefix in meta:
        return meta[prefix]
    for key, row in meta.items():
        if key and (key in image_id or image_id.startswith(key)):
            return row
    return {}


def detect_domain(row: dict) -> str:
    """Группировочный признак снимка для отдельной валидации (заметка 01, п.1).

    В реальном HuBMAP-20-dataset_information.csv НЕТ колонки про подготовку
    ткани (FF/FFPE), поэтому сначала пробуем известные имена домена, а иначе
    группируем по laterality (Left/Right) — иначе метрика всё равно «пустая»."""
    assay = str(row.get("final_assay") or row.get("assay") or row.get("delay_type") or "").upper()
    if "FFPE" in assay:
        return "FFPE"
    if assay.startswith("FF") or "FRESH" in assay:
        return "FF"
    lat = str(row.get("laterality") or "").strip().title()
    if lat in ("Left", "Right"):
        return lat
    return "unknown"


# ---------------------------------------------------------------------------
# Основная подготовка
# ---------------------------------------------------------------------------
def prepare_tiles(
    raw_dir: str | Path,
    out_dir: str | Path,
    tile_size: int = 512,
    overlap: int = 64,
    tissue_threshold: float = 0.1,
    min_gt_frac: float = 0.005,
    bg_ratio: float = 0.15,
    n_folds: int = 5,
    seed: int = 42,
    max_images: int | None = None,
    only_ids: list[str] | None = None,
) -> Path:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    if cv2 is None:
        raise ImportError("Нужен пакет opencv-python: pip install opencv-python")

    rle_csv = raw_dir / "train.csv"
    if not rle_csv.exists():
        rle_csv = raw_dir / "train_rle.csv"  # старые имена/зеркала
    if not rle_csv.exists():
        raise FileNotFoundError(
            f"В {raw_dir} нет ни train.csv, ни train_rle.csv. Скачай: python scripts/setup_data.py --small"
        )
    encodings = load_rle(rle_csv)
    meta_csv = raw_dir / "HuBMAP-20-dataset_information.csv"
    if not meta_csv.exists():
        meta_csv = raw_dir / "metadata.csv"
    metadata = load_metadata(meta_csv) if meta_csv.exists() else {}

    images = find_train_images(raw_dir)
    # в этом датасете RLE-разметка есть только у части изображений (15 из 20) —
    # без неё тайлы годятся только в фон, по умолчанию берём размеченные
    unlabeled = [p for p in images if p.stem not in encodings]
    if unlabeled:
        print(f"[prepare] без RLE-разметки и исключены из подготовки: "
              f"{', '.join(p.stem for p in unlabeled)}")
    images = [p for p in images if p.stem in encodings]

    imgs_dir, masks_dir = out_dir / "images", out_dir / "masks"
    parts_dir = out_dir / "meta_parts"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    # group k-fold по ПАЦИЕНТУ: у одного patient_number может быть несколько WSI,
    # поэтому все его слайды принудительно попадают в один fold (заметка 05, п.1).
    # fold'ы считаем по ВСЕМ размеченным слайдам — тогда до/пере-подготовка
    # отдельного id (--ids) не меняет разбиение остальных.
    rng = np.random.default_rng(seed)

    def patient_of(stem: str) -> str:
        row = match_metadata(stem, metadata)
        return str(row.get("patient_number") or row.get("case_id") or stem)

    patients = sorted({patient_of(p.stem) for p in images})
    perm = rng.permutation(len(patients))
    patient_fold = {patients[int(i)]: int(k) % n_folds for k, i in enumerate(perm)}
    wsi_fold = {p.stem: patient_fold[patient_of(p.stem)] for p in images}

    # миграция единого meta.csv в per-WSI части, чтобы работал resume
    fieldnames = ["tile_id", "wsi_id", "patient_id", "domain", "has_gt", "gt_frac", "fold"]
    if not any(parts_dir.glob("meta_*.csv")):
        _migrate_legacy_meta(out_dir / "meta.csv", parts_dir, fieldnames)

    # какие id реально обрабатываем в этот запуск
    reprocess = set(only_ids) if only_ids else set()
    to_process = images
    if only_ids:
        to_process = [p for p in images if p.stem in reprocess]
    if max_images:
        to_process = to_process[:max_images]
    if not to_process and not any(parts_dir.glob("meta_*.csv")):
        raise FileNotFoundError(
            f"Нечего обрабатывать и нет закешированных частей в {parts_dir}. "
            "Проверь, что скачаны данные: python scripts/setup_data.py --all"
        )

    for n, img_path in enumerate(to_process, 1):
        wsi_id = img_path.stem
        part = parts_dir / f"meta_{wsi_id}.csv"
        if part.exists() and wsi_id not in reprocess:
            print(f"[skip] {wsi_id} — часть уже готова (--ids {wsi_id} для пересоздания)")
            continue

        rle = encodings.get(wsi_id, "")
        mrow = match_metadata(wsi_id, metadata)
        patient_id = str(mrow.get("patient_number") or mrow.get("case_id") or wsi_id)
        domain = detect_domain(mrow)
        print(f"[{n}/{len(to_process)}] {wsi_id}  (patient={patient_id}, domain={domain})", flush=True)

        rows: list[dict] = []
        with WSIReader(img_path) as reader:
            H, W = reader.shape
            if (H, W) != (int(mrow.get("height_pixels") or H), int(mrow.get("width_pixels") or W)):
                print(f"    [!] размер страницы ({H},{W}) != метаданным — RLE может не совпасть")
            coords = generate_tile_coords(H, W, tile_size, overlap)
            kept_gt = kept_bg = 0
            for (y, x) in coords:
                region_mask = rle_decode_region(rle, (H, W), y, y + tile_size, x, x + tile_size) if rle else None
                gt_frac = float(region_mask.mean()) if region_mask is not None else 0.0

                if 0 < gt_frac < min_gt_frac:
                    continue  # крошечные фрагменты гломерул на границах — шум

                tile = reader.read_region(y, x, tile_size, tile_size)
                if tile.ndim == 2:
                    tile = np.repeat(tile[..., None], 3, axis=-1)
                if tile.shape[2] == 4:
                    tile = tile[..., :3]

                if not is_tissue_tile(tile, tissue_threshold):
                    continue  # чистый фон сканера

                if gt_frac >= min_gt_frac:
                    has_gt = 1
                    kept_gt += 1
                else:
                    # фоновый тайл (ткань без гломерул) — добавляем ограниченной долей,
                    # чтобы модель училась не давать ложные срабатывания
                    has_gt = 0
                    bg_budget = int(round(bg_ratio * max(kept_gt, 1)))
                    if kept_bg >= bg_budget or rng.random() > 0.5:
                        continue
                    kept_bg += 1
                    region_mask = np.zeros((tile_size, tile_size), dtype=np.uint8)

                tile_id = f"{wsi_id}_{y}_{x}"
                cv2.imwrite(str(imgs_dir / f"{tile_id}.png"), cv2.cvtColor(np.ascontiguousarray(tile), cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(masks_dir / f"{tile_id}.png"), region_mask * 255)
                rows.append(
                    {
                        "tile_id": tile_id,
                        "wsi_id": wsi_id,
                        "patient_id": patient_id,
                        "domain": domain,
                        "has_gt": has_gt,
                        "gt_frac": round(gt_frac, 6),
                        "fold": wsi_fold[wsi_id],
                    }
                )
            print(f"    тайлов с гломерулами: {kept_gt} + фон {kept_bg}", flush=True)

        _write_part(part, rows, fieldnames)

    # сборка итогового meta.csv из всех частей
    all_rows: list[dict] = []
    for p in sorted(parts_dir.glob("meta_*.csv")):
        with open(p, newline="", encoding="utf-8") as fh:
            all_rows.extend(r for r in csv.DictReader(fh) if r.get("tile_id"))
    meta_path = out_dir / "meta.csv"
    _write_part(meta_path, all_rows, fieldnames)

    n_with = sum(1 for r in all_rows if str(r["has_gt"]) == "1")
    print(f"\nГотово: {len(all_rows)} тайлов ({n_with} с разметкой) -> {meta_path}")
    return meta_path


def _write_part(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _migrate_legacy_meta(meta_path: Path, parts_dir: Path, fieldnames: list[str]) -> None:
    """Одноразово: старый meta.csv -> meta_parts/meta_<wsi>.csv (для resume)."""
    if not meta_path.exists():
        return
    grouped: dict[str, list[dict]] = {}
    with open(meta_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("wsi_id"):
                grouped.setdefault(row["wsi_id"], []).append(row)
    if not grouped:
        return
    for wsi_id, rows in grouped.items():
        _write_part(parts_dir / f"meta_{wsi_id}.csv", rows, fieldnames)
    print(f"[prepare] старый meta.csv мигрирован в {len(grouped)} частей (resume включён)")


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML-конфиг (paths.raw_dir/tiles_dir, data.*)")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/tiles")
    p.add_argument("--tile-size", type=int, default=512)
    p.add_argument("--overlap", type=int, default=64)
    p.add_argument("--tissue-threshold", type=float, default=0.1)
    p.add_argument("--min-gt-frac", type=float, default=0.005)
    p.add_argument("--bg-ratio", type=float, default=0.15, help="доля фоновых тайлов относительно размеченных")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-images", type=int, default=None, help="обработать только первые N WSI (для отладки)")
    p.add_argument("--ids", nargs="*", default=None, help="обработать конкретные image id")
    args = p.parse_args()

    if args.config:
        from src.utils.config import load_config

        cfg = load_config(args.config)
        args.raw = cfg.paths.raw_dir
        args.out = cfg.paths.tiles_dir
        args.tile_size = cfg.data.tile_size
        args.overlap = cfg.data.overlap
        args.tissue_threshold = cfg.data.tissue_threshold
        args.n_folds = cfg.data.n_folds
        args.seed = getattr(cfg.train, "seed", 42)
        args.min_gt_frac = getattr(cfg.data, "min_gt_frac", args.min_gt_frac)
        args.bg_ratio = getattr(cfg.data, "bg_ratio", args.bg_ratio)

    prepare_tiles(
        raw_dir=args.raw,
        out_dir=args.out,
        tile_size=args.tile_size,
        overlap=args.overlap,
        tissue_threshold=args.tissue_threshold,
        min_gt_frac=args.min_gt_frac,
        bg_ratio=args.bg_ratio,
        n_folds=args.n_folds,
        seed=args.seed,
        max_images=args.max_images,
        only_ids=args.ids,
    )


if __name__ == "__main__":
    sys.exit(main())
