# HuBMAP — Hacking the Kidney: базовое решение

Собственная реализация сегментации гломерул (FTU) на снимках почечной ткани.
Архитектура и методология описаны в Obsidian-конспекте (папка `HuBMAP/`, заметки
01–05), этот репозиторий — рабочий код поверх того плана.

---

## 1. Подготовка окружения (Linux / macOS)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell): `python -m venv venv`, `venv\Scripts\Activate.ps1`, затем `pip install -r requirements.txt`.

> **NixOS**: пакет `opencv-python` требует системных библиотек. Используется
> `opencv-python-headless`; если `import cv2` падает с `libz.so.1` — snippet в
> `venv/bin/activate` уже добавляет 64-битный zlib из `/nix/store` в
> `LD_LIBRARY_PATH` (при условии, что активация через `source venv/bin/activate`).

Проверка без данных (генерируется синтетический мини-датасет во временной папке
и прогоняется вся цепочка prepare → dataset → forward → metrics → постобработка):

```bash
python sanity_check.py
```

---

## 2. Подключение датасета с Kaggle

### Шаг 1. Токен (делается один раз)

1. Зайти на kaggle.com → аватар → **Settings → API**.
2. Создать **«Personal Access Token»** (полный, с галочкой всех scopes;
   Fine-grained токен для API **не подходит**).
3. Положить в `~/.kaggle/access_token`:

```bash
mkdir -p ~/.kaggle && echo 'KGAT_твой_токен' > ~/.kaggle/access_token
chmod 600 ~/.kaggle/access_token
```

### Шаг 2. Принять правила соревнования (обязательно!)

Без этого Kaggle отвечает `403 To see the data you need to agree to the
competition rules`, даже с валидным токеном. Открыть в браузере под тем же
аккаунтом и нажать «I understand and agree»:

**https://www.kaggle.com/competitions/hubmap-kidney-segmentation/data**

(соревнование закрыто, но данные доступны; может потребоваться подтверждение телефона в профиле Kaggle.)

### Шаг 3. Скачать

```bash
python scripts/setup_data.py --check    # токен + доступ к данным
python scripts/setup_data.py --list     # файлы и размеры
python scripts/setup_data.py --small    # только CSV (~10 МБ): train_rle.csv, metadata.csv — сразу можно смотреть разметку
python scripts/setup_data.py --all      # всё (~35 ГБ) в кэш kagglehub + симлинк data/raw
```

Фактическая структура после скачивания (проверено через API):

    data/raw/
        train.csv                          # id,encoding (RLE; 15 из 20 изображений)
        HuBMAP-20-dataset_information.csv  # пациент, возраст, laterality, cortex/medulla...
        sample_submission.csv
        train/<id>.tiff                    # 20 WSI (~25 ГБ)
        train/<id>.json                    # GT-полигоны гломерул (альтернатива RLE)
        train/<id>-anatomical-structure.json  # области кора/мозг (для доменной стратификации)

Разметка гломерул в `train.csv` есть не у всех 20 слайдов — `src/data/prepare.py`
это учитывает и берёт только размеченные. ВАЖНО: у одного `patient_number`
бывает 2 WSI — fold'ы группируются по пациенту (утечка из заметки 05 закрыта).

> Мелкие файлы Kaggle отдаёт как есть, крупные — в zip-обёртке; скрипт
> распаковывает обёртку автоматически.

---

## 3. Полный рабочий цикл

```bash
# 1. Нарезка тайлов со стриминговым чтением WSI (не грузит срезы по 3 ГБ в RAM):
python -m src.data.prepare --config configs/baseline.yaml
#    быстрая проба на одном слайде: --max-images 1

# 2. Обучение (лог эпох в outputs/logs/history_foldN.csv, top-3 + last.pt):
python -m src.train --config configs/baseline.yaml --fold 0
#    продолжение после обрыва: --resume outputs/checkpoints/last_fold0.pt

# 3. Инференс по одному слайду (+ визуализация-оверлей):
python -m src.infer --config configs/baseline.yaml \
    --checkpoint outputs/checkpoints/best_epochN_diceX.pt \
    --image data/raw/train/<id>.tif --image-id <id> --overlay outputs/<id>.png

# 4. Пакетный инференс + submission:
python -m src.infer --config configs/baseline.yaml \
    --checkpoint outputs/checkpoints/best_epochN_diceX.pt \
    --images-dir data/raw/test --out outputs/submission.csv
```

Слайды крупнее ~1 млрд пикселей (тестовые до 46k×29k) автоматически переводятся
на memmap-карты и полосовую постобработку — RAM остаётся в пределах ~2–4 ГБ,
временные файлы лежат в `outputs/tmp/` и удаляются после обработки.

Оценка «как на Kaggle» (метрика соревнования — object-level F0.5, а не
попиксельный Dice) и визуализация модели:

```bash
# F0.5 на уровне слайда по готовому submission.csv
python -m src.metrics_official --image-id 0486052bb \
    --submission outputs/preds/0486052bb_submission.csv

# быстрая проверка: Dice по всему срезу + object-level recall
python scripts/score_slide.py --image-id 0486052bb \
    --submission outputs/preds/0486052bb_submission.csv

# схема архитектуры (outputs/model_architecture.png), summary параметров
# и карты активаций на реальном тайле (outputs/feature_maps.png)
python scripts/visualize_model.py \
    --tile data/tiles/images/<tile_id>.png --mask data/tiles/masks/<tile_id>.png
```

Полный проход по validation-слайду (нарезка → TTA → сшивка Ханна →
постобработка → RLE) с оверлеем всего среза:

```bash
python -m src.infer --config configs/baseline.yaml \
    --checkpoint outputs/checkpoints/best_epoch19_dice0.9176_fold0.pt \
    --image data/raw/train/0486052bb.tiff --image-id 0486052bb \
    --out outputs/preds/0486052bb_submission.csv \
    --overlay outputs/0486052bb_overlay.png
```

---

## 4. Структура проекта

```
hubmap_solution/
├── configs/baseline.yaml       # все гиперпараметры в одном месте
├── scripts/setup_data.py       # Kaggle: проверка доступа, скачивание, распаковка
├── scripts/score_slide.py      # Dice по всему срезу + object-level recall
├── scripts/visualize_model.py  # схема сети, summary, карты активаций
├── data/raw/                   # скачанный датасет (симлинк на кэш kagglehub)
├── data/tiles/                 # images/ masks/ meta.csv (генерируется prepare.py)
├── src/
│   ├── data/
│   │   ├── tiling.py           # WSIReader (потоковое чтение TIFF по областям), тайлинг
│   │   ├── prepare.py          # raw-датасет Kaggle -> тайлы + meta.csv + fold'ы
│   │   ├── dataset.py          # torch Dataset поверх тайлов
│   │   └── augmentations.py    # albumentations 2.x (цвет/свет/деформации под PAS)
│   ├── models/                 # encoder (EfficientNet-B2), decoder (ASPP+U-Net), unet
│   ├── utils/                  # config.py, rle.py (+ decode_region, блочный encode)
│   ├── losses.py               # BCE+Dice
│   ├── metrics.py              # Dice/IoU (по образцу), Precision/Recall, object-level
│   ├── metrics_official.py     # официальная метрика соревнования (object F0.5)
│   ├── train.py                # warmup+cosine, AMP, grad clip, early stop, resume
│   └── infer.py                # сшивка окном Ханна, memmap, постобработка, submission
├── notebooks/eda.ipynb         # разведка
├── outputs/                    # checkpoints/, logs/, preds/, оверлеи, model_architecture.png
├── sanity_check.py             # проверка всей цепочки на синтетике
└── HuBMAP/                     # заметки-конспект (00–05)
```

## 5. Замечания по имплементации (связь с конспектом)

- **Память**: `WSIReader` + `rle_decode_region` читают и декодируют только
  прямоугольник тайла — подготовка данных проходит на машине с 8–16 ГБ RAM,
  хотя отдельные срезы в распакованном виде занимают несколько ГБ.
- **Group k-fold**: fold присваивается целиком по WSI/пациенту (заметка 05, п.1) —
  тайлы одного среза не «протекают» между train/valid.
- **Домены**: в реальном `HuBMAP-20-dataset_information.csv` колонки FF/FFPE НЕТ
  (весь train — одна подготовка ткани, конспект это предполагал), поэтому `domain`
  = `unknown`; механизм оставлен на случай других датасетов. Доменную стратификацию
  в этом датасете логичнее делать по `percent_cortex` и `-anatomical-structure.json`
  (гломерулы живут в коре). На валидации Dice считается отдельно по тайлам с GT
  и фоновым — просадка видна в логе.
- **Дисбаланс**: BCE+Dice, отсев пустых тайлов + небольшая доля фоновых
  (`bg_ratio`) против ложных срабатываний; на инференсе — порог и фильтр
  мелких связных компонент (`min_component_area`).

## 6. Полученный результат (fold 0)

| Метрика | Значение |
|---|---|
| **Official F0.5** (метрика Kaggle) на валидационном слайде `0486052bb` | **0.9520** |
| Dice по всему срезу `0486052bb` | 0.9361 |
| Object-level recall (гломерулы найдены ≥30%) | 0.9846 (128 из 130) |
| Валидационный `dice_gt` на тайлах (fold 0) | **0.9176** (лучшая эпоха 19) |

Обучение: 27 эпох, early stopping; веса — `outputs/checkpoints/best_epoch19_dice0.9176_fold0.pt`.
Оверлей всего среза: `outputs/0486052bb_overlay.png`, схема сети —
`outputs/model_architecture.png`, карты активаций — `outputs/feature_maps.png`.

## 7. Финальный submission на test

```bash
python -m src.infer --config configs/baseline.yaml \
    --checkpoint outputs/checkpoints/best_epoch19_dice0.9176_fold0.pt \
    --images-dir data/raw/test --out outputs/submission_test.csv
python scripts/validate_submission.py --submission outputs/submission_test.csv
# -> outputs/submission.csv (5 строк в порядке sample_submission)
```

Прогон 5 тестовых срезов (~6 млрд пикселей суммарно) с TTA занимает ~18 минут
на RTX 4060. Площадь предсказанной маски по срезам: 0.9–2.3% площади.
Три тестовых среза (`57512b7f1`, `aa05346ff`, `d488c759a`) — одноканальные
(grayscale); `src/infer.py` растягивает их до RGB, и модель находит гломерулы
по текстуре (проверено визуально).

Дальше правь код как считаешь нужным — это рабочий каркас, не финальное решение.
