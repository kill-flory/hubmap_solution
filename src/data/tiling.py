"""
Работа с огромными WSI (TIFF, 20 000–100 000 px по стороне, 0.5–3 ГБ):

- WSIReader читает тайлы СТРАНИЦАМИ с диска (tifffile slice-reading),
  не загружая изображение целиком в память — это ключевое требование
  заметки "04 Модули", п.1 потока данных.
- generate_tile_coords — сетка тайлов с перекрытием, гарантирующая покрытие краёв.
- is_tissue_tile — отсев пустого фона (порог по доле непрокрашенных пикселей + Otsu).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import tifffile
except ImportError:  # pragma: no cover
    tifffile = None

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


# ---------------------------------------------------------------------------
# Потоковый читатель WSI
# ---------------------------------------------------------------------------
class WSIReader:
    """Ленивый читатель одного TIFF-слайда.

    Форматы, реально встречающиеся в HuBMAP (проверено): internally-tiled
    512x512 JPEG со страницей (H,W,C) и strip-файлы с страницей (C,H,W).
    Область читается лениво через zarr (page.aszarr()): декодируются только
    пересекаемые тайлы/стрипы, память ограничена размером области.

    Использование:
        with WSIReader(path) as r:
            tile = r.read_region(y, x, 512, 512)   # (512,512,3) uint8
    """

    def __init__(self, path: str | Path, level: int | None = None):
        if tifffile is None:
            raise ImportError("Нужен пакет tifffile: pip install tifffile")
        self.path = str(path)
        self._tif = tifffile.TiffFile(self.path)
        if level is None:
            level = self._pick_main_page()
        self._page = self._tif.pages[level]
        # Варианты раскладки страницы: (H,W), (H,W,C) или (C,H,W) — у HuBMAP
        # попадаются CHW-файлы (например 54f2eec69: (3, 30440, 22240)).
        shape = tuple(self._page.shape)
        self._chw = False
        if len(shape) == 3 and shape[0] <= 4 and shape[2] > 4:
            self._chw = True
            self.channels, self.height, self.width = shape
        elif len(shape) == 3:
            self.height, self.width, self.channels = shape
        else:
            self.height, self.width = shape[:2]
            self.channels = 1
        self._full = None  # lazy fallback (см. read_region)
        self._z = None     # лениво: zarr.open(page.aszarr())

    def _pick_main_page(self) -> int:
        """Выбирает индекс самой большой страницы.

        Слайд может лежать не на pages[0] (служебные миниатюры) и в любой
        раскладке: (H,W), (H,W,C) или (C,H,W). Оцениваем страницу по площади
        двух самых больших измерений."""
        best_i, best_n = 0, -1
        for i, pg in enumerate(self._tif.pages):
            try:
                if pg.ndim < 2 or pg.ndim > 3:
                    continue
                dims = sorted(int(s) for s in pg.shape)
                n = dims[-1] * dims[-2]
            except Exception:
                continue
            if n > best_n:
                best_i, best_n = i, n
        return best_i

    # convenience
    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    def close(self):
        if self._full is not None:
            del self._full
            self._full = None
        self._z = None
        self._tif.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _zarr_array(self):
        """Ленивый zarr-массив кадра: срез читает и декодирует только
        пересекаемые внутренние тайлы JPEG-TIFF'а. False, если недоступно."""
        if self._z is None:
            try:
                import zarr

                self._z = zarr.open(self._page.aszarr(), mode="r")
            except Exception:
                self._z = False
        return self._z

    def _slice_region(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Срез области из zarr-массива с нормализацией раскладки в (h,w,C)."""
        z = self._zarr_array()
        if self._chw:
            arr = np.asarray(z[:, y0:y1, x0:x1])
            return np.ascontiguousarray(arr.transpose(1, 2, 0))
        return np.asarray(z[y0:y1, x0:x1])

    def read_region(self, y: int, x: int, h: int, w: int, pad: bool = True) -> np.ndarray:
        """Читает прямоугольник (h, w, C) с координатами левого верха (y, x).

        HuBMAP-овские TIFF бывают internally-tiled (512x512, JPEG) и strip/CHW —
        в обоих случаях основной путь это zarr-срез: декодируются только нужные
        блоки, память ограничена размером области. Краевые неполные тайлы
        дополняются отражением (pad=True), иначе возвращаются как есть."""
        y0, x0 = max(0, y), max(0, x)
        y1, x1 = min(self.height, y + h), min(self.width, x + w)
        if y1 <= y0 or x1 <= x0:
            raise ValueError(f"область ({y}:{x})+({h}x{w}) вне кадра {self.shape}")

        if self._zarr_array() is not False:
            region = self._slice_region(y0, y1, x0, x1)
        elif self._full is not None:
            region = self._full[y0:y1, x0:x1]
        else:
            try:  # старый tifffile (<2025) умел slice напрямую
                region = self._page.asarray(slice=(slice(y0, y1), slice(x0, x1)))
            except Exception:
                # худший случай: один раз грузим кадр (H*W*C байт), нормализуем в HWC
                self._full = np.asarray(self._page.asarray())
                if self._chw:
                    self._full = np.ascontiguousarray(self._full.transpose(1, 2, 0))
                region = self._full[y0:y1, x0:x1]

        if region.ndim == 2:
            region = region[..., None]
        if self.channels == 1 and region.ndim == 2:
            region = region[..., None]

        need_pad = pad and region.shape[:2] != (h, w) and (
            region.shape[0] > 0 and region.shape[1] > 0
        )
        if need_pad:
            dy = h - region.shape[0]
            dx = w - region.shape[1]
            # cv2.copyMakeBorder с REFLECT требует, чтобы border < размера источника
            if dy >= region.shape[0] or dx >= region.shape[1]:
                padded = np.zeros((h, w) + region.shape[2:], dtype=region.dtype)
                padded[: region.shape[0], : region.shape[1]] = region
                return padded
            if cv2 is not None:
                return cv2.copyMakeBorder(
                    region, 0, dy, 0, dx, cv2.BORDER_REFLECT_101
                )
            padded = np.zeros((h, w) + region.shape[2:], dtype=region.dtype)
            padded[: region.shape[0], : region.shape[1]] = region
            return padded
        return region


# ---------------------------------------------------------------------------
# Координаты, фильтры, нарезка in-memory
# ---------------------------------------------------------------------------
def generate_tile_coords(
    height: int, width: int, tile_size: int = 512, overlap: int = 64
) -> list[tuple[int, int]]:
    """Возвращает список координат (y, x) левого верхнего угла тайлов,
    покрывающих изображение с заданным перекрытием."""
    step = tile_size - overlap
    if step <= 0:
        raise ValueError("overlap должен быть меньше tile_size")

    coords = []
    ys = list(range(0, max(height - tile_size, 0) + 1, step)) or [0]
    xs = list(range(0, max(width - tile_size, 0) + 1, step)) or [0]

    # гарантируем покрытие правого/нижнего края, даже если он не кратен step
    if ys[-1] + tile_size < height:
        ys.append(height - tile_size)
    if xs[-1] + tile_size < width:
        xs.append(width - tile_size)

    for y in ys:
        for x in xs:
            coords.append((y, x))
    return coords


def is_tissue_tile(tile: np.ndarray, threshold: float = 0.1) -> bool:
    """Доля непустых (не белый фон сканера) пикселей выше порога -> тайл с тканью.
    Для белого фона PAS-срезов порог ~0.1 по «тёмным» пикселям."""
    gray = tile.mean(axis=-1) if tile.ndim == 3 else tile
    if cv2 is not None and gray.dtype == np.uint8:
        # Otsu-порог: устойчив к вариациям яркости между FF/FFPE
        otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cutoff = min(max(otsu, 128), 235)
    else:
        cutoff = 230
    non_background = gray < cutoff
    return non_background.mean() >= threshold


def extract_tiles(
    image: np.ndarray,
    tile_size: int = 512,
    overlap: int = 64,
    tissue_threshold: float = 0.1,
) -> list[dict]:
    """Нарезает изображение в памяти на тайлы, отбрасывает тайлы без ткани.
    Для реальных WSI предпочтителен потоковый путь: WSIReader + generate_tile_coords
    (см. src/data/prepare.py). Возвращает список {"coords": (y,x), "tile": ndarray}."""
    height, width = image.shape[:2]
    coords = generate_tile_coords(height, width, tile_size, overlap)

    tiles = []
    for y, x in coords:
        tile = image[y : y + tile_size, x : x + tile_size]
        if tile.shape[0] != tile_size or tile.shape[1] != tile_size:
            continue  # in-memory вариант: неполные краевые тайлы пропускаем
        if is_tissue_tile(tile, threshold=tissue_threshold):
            tiles.append({"coords": (y, x), "tile": tile})

    return tiles


def read_wsi(path: str | Path) -> np.ndarray:
    """Читает WSI целиком в память. ОСТАВЛЕН для совместимости/маленьких файлов;
    для реальных слайдов используй WSIReader (страничное чтение)."""
    if tifffile is None:
        raise ImportError("Нужен пакет tifffile: pip install tifffile")
    return tifffile.imread(str(path))


if __name__ == "__main__":
    fake_image = np.random.randint(0, 255, size=(1200, 1600, 3), dtype=np.uint8)
    tiles = extract_tiles(fake_image, tile_size=512, overlap=64, tissue_threshold=0.0)
    print(f"Сгенерировано тайлов: {len(tiles)}")
    print("Координаты первых трёх:", [t["coords"] for t in tiles[:3]])
