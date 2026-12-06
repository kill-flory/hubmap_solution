"""
Подключение датасета HuBMAP - Hacking the Kidney с Kaggle.

Требуется Personal Access Token Kaggle (не Fine-grained!) в ~/.kaggle/access_token:
    mkdir -p ~/.kaggle && echo KGAT_xxxx > ~/.kaggle/access_token && chmod 60 ~/.kaggle/access_token
(создать: kaggle.com -> Settings -> API -> Create New Token -> "Personal access token")

ВАЖНО: пока аккаунт не принял правила соревнования на
    https://www.kaggle.com/competitions/hubmap-kidney-segmentation/data
Kaggle отвечает 403 "To see the data you need to agree to the competition rules".

Фактическая структура данных соревнования (проверено через API):
    train.csv                          # id,encoding (RLE-маски гломерул, ~17 МБ)
    HuBMAP-20-dataset_information.csv  # метаданные пациентов
    sample_submission.csv
    train/<id>.tiff                    # 20 WSI (~25 ГБ) + train/<id>.json (полигоны GT)
    test/<id>.tiff                     # ~8 ГБ (без разметки)

Примеры:
    python scripts/setup_data.py --check           # проверка токена и доступа
    python scripts/setup_data.py --list            # список файлов и размеры
    python scripts/setup_data.py --small           # только CSV (~17 МБ) — уже даёт разметку
    python scripts/setup_data.py --all             # CSV + все train/ (~25 ГБ, пофайлово, resume)
    python scripts/setup_data.py --all --test      # ...и test/
    python scripts/setup_data.py --files train.csv HuBMAP-20-dataset_information.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

COMPETITION = "hubmap-kidney-segmentation"
SMALL_FILES = ["train.csv", "HuBMAP-20-dataset_information.csv", "sample_submission.csv"]
DATA_SUBDIRS = ["train", "test"]


def _client():
    from kagglehub.clients import build_kaggle_client

    return build_kaggle_client().competitions.competition_api_client


def _tree(api, path: str):
    from kagglesdk.competitions.types import competition_api_service as cas

    req = cas.ApiListDataTreeFilesRequest()
    req.competition_name = COMPETITION
    req.path = path
    req.page_size = 200
    resp = api.list_data_tree_files(req).to_dict()
    files = [f for f in resp.get("files", []) if not f.get("isDirectory")]
    for f in files:
        f["_full"] = f"{path}/{f['name']}" if path else f["name"]
    return files


def all_remote_files(api):
    files = _tree(api, "")
    for d in DATA_SUBDIRS:
        try:
            files.extend(_tree(api, d))
        except Exception:
            pass
    return files


def check() -> bool:
    import requests

    try:
        from kagglehub import whoami

        user = whoami()
        print(f"[OK] Токен валиден. Аккаунт: {user['username']}")
    except Exception as e:
        print(f"[FAIL] Kaggle не принял токен: {e}")
        print("Проверь ~/.kaggle/access_token (нужен FULL Personal Access Token, не Fine-grained).")
        return False

    try:
        _tree(api := _client(), "")
        print("[OK] Доступ к данным соревнования есть — правила приняты.")
        return True
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 403:
            print("[BLOCKED] Доступ к данным запрещён (403).")
            print("          Открой в браузере (под тем же аккаунтом):")
            print(f"          https://www.kaggle.com/competitions/{COMPETITION}/data")
            print("          и нажми «I understand and agree to the Competition Rules».")
            return False
        print(f"[FAIL] {e}")
        return False


def list_files():
    files = all_remote_files(_client())
    total = 0
    for f in files:
        size = int(f.get("totalBytes") or 0)
        total += size
        print(f"{f['_full']:55s} {size / 1e6:12.2f} MB")
    print("-" * 70)
    print(f"{'ИТОГО':55s} {total / 1e9:12.2f} GB ({len(files)} файлов)")


def _unwrap_zip(target: Path) -> None:
    """Kaggle заворачивает крупные файлы в zip-контейнер (имя записи совпадает
    с именем файла). Если target — zip, распаковываем запись поверх него."""
    import zipfile

    with open(target, "rb") as fh:
        if fh.read(2) != b"PK":
            return
    tmp = target.with_suffix(target.suffix + ".zipwrap")
    target.rename(tmp)
    try:
        with zipfile.ZipFile(tmp) as z:
            names = z.namelist()
            z.extractall(target.parent)
        if len(names) == 1 and names[0] != target.name:
            inner = target.parent / names[0]
            if inner.exists() and inner != target:
                inner.rename(target)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(f"   (zip-обёртка распакована -> {target.name})")


def download_file(name: str, dest: Path, quiet: bool = False) -> Path | None:
    """Пофайловое скачивание через redirect-API Kaggle. Возвращает None, если
    файл уже скачан ранее (resume по размеру) или не найден."""
    import requests
    from kagglesdk.competitions.types import competition_api_service as cas

    api = _client()
    out = dest / name
    if out.exists() and out.stat().st_size > 0:
        if not quiet:
            print(f"[skip] {name} уже на месте ({out.stat().st_size / 1e6:.1f} MB)")
        return out

    req = cas.ApiDownloadDataFileRequest()
    req.competition_name = COMPETITION
    req.file_name = name
    try:
        resp = api.download_data_file(req)
    except requests.HTTPError as e:
        code = getattr(e.response, "status_code", "?")
        print(f"[ERR {code}] {name}")
        return None

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    t0 = time.time()
    done = 0
    with open(tmp, "wb") as fh:
        for chunk in resp.iter_content(1 << 20):
            fh.write(chunk)
            done += len(chunk)
            if not quiet and done % (500 << 20) < (1 << 20):
                speed = done / 1e6 / max(time.time() - t0, 1e-6)
                print(f"   {name}: {done / 1e9:.2f} GB ({speed:.1f} MB/s)", flush=True)
    tmp.rename(out)
    _unwrap_zip(out)
    if out.exists():
        size = out.stat().st_size
        dt = max(time.time() - t0, 1e-6)
        print(f"[ok] {name}: {size / 1e6:.1f} MB за {dt:.0f}s ({size / 1e6 / dt:.1f} MB/s)")
    return out


def download_set(names: list[str], dest: Path = RAW_DIR):
    ok = fail = 0
    for name in names:
        if download_file(name, dest) is None:
            fail += 1
        else:
            ok += 1
    print(f"\nСкачано: {ok}, ошибок: {fail}. Файлы в {dest.resolve()}")
    return fail == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="проверить токен и доступ")
    parser.add_argument("--list", action="store_true", help="список файлов и размеры")
    parser.add_argument("--small", action="store_true", help="скачать только CSV (~17 МБ)")
    parser.add_argument("--all", action="store_true", help="CSV + все файлы train/ (пофайлово, с resume)")
    parser.add_argument("--test", action="store_true", help="вместе с --all захватить и test/")
    parser.add_argument("--files", nargs="*", help="скачать конкретные файлы (путь относительно корня данных)")
    args = parser.parse_args()

    if not (args.check or args.list or args.small or args.all or args.files):
        args.check = True

    if args.check or args.list or args.small or args.all or args.files:
        if not check():
            sys.exit(2)
    if args.list:
        list_files()
    if args.small:
        download_set(SMALL_FILES)
    if args.files:
        download_set(args.files)
    if args.all:
        names = list(SMALL_FILES)
        for f in all_remote_files(_client()):
            full = f["_full"]
            if full.startswith("train/"):
                names.append(full)
            elif full.startswith("test/") and args.test:
                names.append(full)
        print(f"К скачиванию: {len(names)} файлов")
        if not download_set(names):
            sys.exit(1)
    print("Готово.")


if __name__ == "__main__":
    main()
