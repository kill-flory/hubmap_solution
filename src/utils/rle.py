"""
Кодирование/декодирование масок в формат RLE (run-length encoding),
совместимый с форматом разметки HuBMAP / Kaggle submission.

Дополнительно к полному декоду есть rle_decode_region() — он вырезает
только прямоугольник из маски, не создавая маску всего WSI в памяти
(H×W у гломерул-маски может быть 3+ ГБ, ×N изображений — в RAM не влезет).
"""
from __future__ import annotations

import numpy as np


def rle_encode(mask: np.ndarray, block_cols: int = 4096) -> str:
    """Бинарную маску (H, W), значения 0/1, превращает в RLE-строку
    вида "start1 length1 start2 length2 ..." (индексация по столбцам, с 1).

    Кодирование идёт блоками по столбцам: для слайда 46k×29k маска занимает
    1.3 ГБ, и flatten(order="F") по ней — миллиард промахов кэша. Блок из
    block_cols столбцов читается последовательно, а серии на стыках блоков
    склеиваются (RLE непрерывен через границу столбцов).
    """
    height, width = mask.shape
    runs: list[int] = []
    prev_ends_with_one = False

    for x0 in range(0, width, block_cols):
        x1 = min(width, x0 + block_cols)
        pix = np.asarray(mask[:, x0:x1]).flatten(order="F")
        if pix.size == 0:
            continue
        padded = np.empty(pix.size + 2, dtype=pix.dtype)
        padded[0] = 0
        padded[-1] = 0
        padded[1:-1] = pix
        changes = np.flatnonzero(padded[1:] != padded[:-1]) + 1
        changes[1::2] -= changes[::2]  # пары (start, length), локальные индексы

        starts = changes[0::2]
        lengths = changes[1::2]
        offset = x0 * height

        if prev_ends_with_one and starts.size and starts[0] == 1:
            # первая серия блока продолжает серию из предыдущего блока
            runs[-1] += int(lengths[0])
            starts = starts[1:]
            lengths = lengths[1:]

        for s, ln in zip(starts.tolist(), lengths.tolist()):
            runs.append(offset + s)
            runs.append(ln)

        prev_ends_with_one = bool(pix[-1])

    return " ".join(map(str, runs))


def _rle_to_arrays(rle_string: str) -> tuple[np.ndarray, np.ndarray]:
    """RLE-строку -> (starts0, lengths): начала (0-based, column-major) и длины серий."""
    if not rle_string or not rle_string.strip():
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    s = str(rle_string).split()
    starts = np.asarray(s[0::2], dtype=np.int64) - 1
    lengths = np.asarray(s[1::2], dtype=np.int64)
    return starts, lengths


def rle_decode(rle_string: str, shape: tuple[int, int]) -> np.ndarray:
    """RLE-строку превращает обратно в бинарную маску формы shape = (H, W)."""
    starts, lengths = _rle_to_arrays(rle_string)
    mask = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for start, length in zip(starts, lengths):
        mask[start : start + length] = 1
    return mask.reshape(shape, order="F")


def rle_decode_region(
    rle_string: str,
    shape: tuple[int, int],
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> np.ndarray:
    """Вырезает подмаску [y0:y1, x0:x1] из RLE-разметки без выделения всей маски.

    Индексация датасета — column-major: линейный индекс пикселя (y, x) равен x*H + y.
    Для каждого столбца диапазона [x0, x1) векторно находим серии, попадающие
    в строки [y0, y1), через np.searchsorted. Возвращает uint8 ((y1-y0, x1-x0)).
    """
    height, width = shape
    y0, y1 = max(0, y0), min(height, y1)
    x0, x1 = max(0, x0), min(width, x1)
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    if out.size == 0:
        return out

    starts, lengths = _rle_to_arrays(rle_string)
    if starts.size == 0:
        return out
    ends = starts + lengths  # [start, end)

    for cx, x in enumerate(range(x0, x1)):
        base = x * height
        lo, hi = base + y0, base + y1  # окно в линейных координатах столбца
        # серии, начинающиеся до hi и заканчивающиеся после lo
        i = np.searchsorted(ends, lo, side="right")  # первая серия с end > lo
        j = np.searchsorted(starts, hi, side="left")  # первая серия с start >= hi
        if i >= j:
            continue
        s = starts[i:j]
        e = ends[i:j]
        ys = np.maximum(s - lo, 0)
        ye = np.minimum(e - lo, y1 - y0)
        for yy0, yy1 in zip(ys, ye):
            out[yy0:yy1, cx] = 1
    return out


def _selftest() -> None:
    rng = np.random.default_rng(0)
    mask = (rng.random((37, 53)) > 0.82).astype(np.uint8)
    encoded = rle_encode(mask)
    decoded = rle_decode(encoded, mask.shape)
    assert np.array_equal(mask, decoded), "rle_decode не совпал"

    for _ in range(20):
        y0 = int(rng.integers(0, 30)); x0 = int(rng.integers(0, 45))
        y1 = y0 + int(rng.integers(1, 30 - y0 + 10)); x1 = x0 + int(rng.integers(1, 45 - x0 + 10))
        region = rle_decode_region(encoded, mask.shape, y0, y1, x0, x1)
        expected = mask[max(0, y0):min(37, y1), max(0, x0):min(53, x1)]
        assert region.shape == expected.shape and np.array_equal(region, expected), \
            f"rle_decode_region не совпал для ({y0}:{y1}, {x0}:{x1})"
    print("RLE selftest: encode/decode/decode_region OK")


if __name__ == "__main__":
    _selftest()
    test_mask = np.zeros((5, 5), dtype=np.uint8)
    test_mask[1:3, 1:3] = 1
    print("Пример кода:", rle_encode(test_mask))
