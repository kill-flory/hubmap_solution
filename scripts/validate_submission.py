"""
Проверка submission.csv по форме соревнования HuBMAP - Hacking the Kidney:

  id,predicted
  <test_id>,<RLE-строка маски всего среза>

- все id из sample_submission присутствуют (и нет лишних);
- RLE состоит из пар (start, length), индексы в пределах H*W, серии не пересекаются;
- маска не пустая и занимает разумную долю площади среза.

Дополнительно переставляет строки в порядок sample_submission и сохраняет
итоговый файл (по умолчанию outputs/submission.csv).

Запуск:
    python scripts/validate_submission.py --submission outputs/submission_test.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def check_rle(enc: str, height: int, width: int, max_area_frac: float = 0.5) -> tuple[bool, str, int]:
    tokens = enc.split()
    if not tokens:
        return False, "пустая RLE-строка", 0
    if len(tokens) % 2:
        return False, f"нечётное число чисел: {len(tokens)}", 0
    starts = np.asarray(tokens[0::2], dtype=np.int64)
    lengths = np.asarray(tokens[1::2], dtype=np.int64)
    total = height * width
    if starts.min() < 1:
        return False, f"start < 1: {starts.min()}", 0
    ends = starts + lengths - 1
    if ends.max() > total:
        return False, f"конец серии {ends.max()} > H*W={total}", 0
    if lengths.min() < 1:
        return False, "есть length < 1", 0
    if np.any(starts[1:] <= ends[:-1]):
        return False, "серии пересекаются или не упорядочены", 0
    area = int(lengths.sum())
    frac = area / total
    if frac > max_area_frac:
        return False, f"маска занимает {frac:.1%} площади — подозрительно", area
    if frac <= 0:
        return False, "маска пустая", area
    return True, "ok", area


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default="outputs/submission_test.csv")
    ap.add_argument("--sample", default="data/raw/sample_submission.csv")
    ap.add_argument("--info-csv", default="data/raw/HuBMAP-20-dataset_information.csv")
    ap.add_argument("--out", default="outputs/submission.csv")
    args = ap.parse_args()

    csv.field_size_limit(1 << 30)
    import pandas as pd

    sample = pd.read_csv(args.sample)
    sub = pd.read_csv(args.submission)
    info = pd.read_csv(args.info_csv)

    expected = list(sample.id.astype(str))
    got = list(sub.id.astype(str))
    ok = True
    missing = [i for i in expected if i not in got]
    extra = [i for i in got if i not in expected]
    dupes = [i for i in set(got) if got.count(i) > 1]
    if missing:
        print("ОШИБКА: нет id", missing); ok = False
    if extra:
        print("ОШИБКА: лишние id", extra); ok = False
    if dupes:
        print("ОШИБКА: дубликаты id", dupes); ok = False

    print(f"{'id':12s} {'размер среза':>14s} {'площадь маски':>14s} {'доля':>7s}  статус")
    for image_id in expected:
        row = sub[sub.id.astype(str) == image_id]
        if row.empty:
            continue
        meta = info[info.image_file.astype(str).str.startswith(image_id)]
        if meta.empty:
            print(f"{image_id:12s} нет размеров в info-csv"); ok = False
            continue
        h, w = int(meta.height_pixels.iloc[0]), int(meta.width_pixels.iloc[0])
        enc = str(row.predicted.iloc[0])
        good, msg, area = check_rle(enc, h, w)
        ok &= good
        print(f"{image_id:12s} {h}x{w:>8d} {area:14,d} {area / (h * w):7.2%}  {msg if not good else 'ok'}")

    if not ok:
        print("\nSABMIT НЕ ПРОЙДЁТ ПРОВЕРКУ")
        raise SystemExit(1)

    ordered = sub.set_index(sub.id.astype(str)).loc[expected].reset_index(drop=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered.to_csv(out, index=False)
    print(f"\nВсё в порядке. Строк: {len(ordered)}. Сохранено в порядке sample_submission: {out}")


if __name__ == "__main__":
    main()
