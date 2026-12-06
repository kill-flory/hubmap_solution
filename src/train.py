"""
Цикл обучения модели.

Запуск:
    python -m src.train --config configs/baseline.yaml [--fold 0] [--resume PATH]

Перед запуском нужно подготовить тайлы:
    python scripts/setup_data.py --all            # скачать датасет Kaggle
    python -m src.data.prepare --config configs/baseline.yaml   # нарезать тайлы + meta.csv

Что здесь есть кроме базового цикла:
- фиксация seed (воспроизводимость), новый torch.amp API (GradScaler/autocast),
- warmup + cosine annealing, clip_grad_norm, early stopping по val Dice;
- top-3 чекпоинта + last.pt и --resume (заметка 05: «лучшие + последний для докрутки»);
- метрики валидации в разрезе доменов FF/FFPE и отдельно по фоновым тайлам;
- лог эпох в CSV (outputs/logs/history_foldN.csv) — графики без W&B.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.config import load_config
from src.data.dataset import HubmapTileDataset
from src.data.augmentations import get_train_augmentations, get_valid_augmentations
from src.models.unet import build_model_from_config
from src.losses import BCEDiceLoss
from src.metrics import dice_per_sample, iou_per_sample


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_scheduler(optimizer, epochs: int, warmup_epochs: float, lr_min_ratio: float, steps_per_epoch: int):
    """Линейный warmup + косинус до lr*lr_min_ratio."""
    warmup_steps = max(1, int(warmup_epochs * steps_per_epoch))
    total_steps = max(1, epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        import math
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return lr_min_ratio + (1 - lr_min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_epoch(model, loader, loss_fn, optimizer, device, scaler, train: bool, scheduler=None, grad_clip=0.0):
    model.train() if train else model.eval()

    total_loss = 0.0
    n_batches = 0
    sample_dice: list[float] = []
    sample_gt: list[int] = []  # был ли в тайле гломерул-пиксель (для разделения метрик)

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, masks in tqdm(loader, desc="train" if train else "valid", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)

            use_amp = scaler is not None and device != "cpu"
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", enabled=use_amp):
                logits = model(images)
                loss = loss_fn(logits, masks)

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            total_loss += loss.item()
            if not train:
                d = dice_per_sample(logits.detach(), masks)
                sample_dice.extend(d.tolist())
                sample_gt.extend((masks.flatten(1).sum(1) > 0).long().tolist())
            n_batches += 1

    result = {"loss": total_loss / max(n_batches, 1)}
    if not train and sample_dice:
        d = np.asarray(sample_dice)
        g = np.asarray(sample_gt).astype(bool)
        result["dice"] = float(d.mean())
        result["dice_gt"] = float(d[g].mean()) if g.any() else float("nan")
        result["dice_bg"] = float(d[~g].mean()) if (~g).any() else float("nan")
    elif not train:
        result["dice"] = float("nan")
    return result


def prune_top_checkpoints(ckpt_dir: Path, keep: int = 3, fold: int | None = None):
    """Оставляет топ-`keep` чекпоинтов по dice, зашитому в имя
    (best_epochN_diceX.XXXX[_foldK].pt). Сортировка — по числу после 'dice',
    НЕ по полному имени (иначе суффикс _fold0 ломает порядок)."""
    import re

    pat = re.compile(r"dice([0-9]+(?:\.[0-9]+)?)")
    glob = f"best_epoch*_dice*_fold{fold}.pt" if fold is not None else "best_epoch*_dice*.pt"
    def dice_of(p: Path) -> float:
        m = pat.search(p.stem)
        return float(m.group(1)) if m else -1.0
    cands = sorted(ckpt_dir.glob(glob), key=dice_of, reverse=True)
    for old in cands[keep:]:
        old.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--fold", type=int, default=None, help="переопределить cfg.data.fold")
    parser.add_argument("--resume", type=str, default=None, help="чекпоинт last.pt для продолжения")
    args = parser.parse_args()

    cfg = load_config(args.config)
    fold = args.fold if args.fold is not None else cfg.data.fold

    seed = getattr(cfg.train, "seed", 42)
    set_seed(seed)

    device = cfg.train.device if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device} | fold: {fold}/{cfg.data.n_folds} | seed: {seed}")

    tiles_dir = Path(cfg.paths.tiles_dir)
    meta_csv = tiles_dir / "meta.csv"
    if not meta_csv.exists():
        raise FileNotFoundError(
            f"{meta_csv} не найден — сначала выполни python -m src.data.prepare"
        )

    train_ds = HubmapTileDataset(
        tiles_dir=tiles_dir, meta_csv=meta_csv, fold=fold, n_folds=cfg.data.n_folds,
        mode="train", transforms=get_train_augmentations(cfg.data.tile_size),
    )
    valid_ds = HubmapTileDataset(
        tiles_dir=tiles_dir, meta_csv=meta_csv, fold=fold, n_folds=cfg.data.n_folds,
        mode="valid", transforms=get_valid_augmentations(cfg.data.tile_size),
    )
    if len(train_ds) == 0 or len(valid_ds) == 0:
        raise RuntimeError(f"Пустые выборки: train={len(train_ds)}, valid={len(valid_ds)} (проверь fold/n_folds)")
    print(f"Тайлов: train={len(train_ds)}, valid={len(valid_ds)}")

    workers = min(cfg.train.num_workers, 8)
    common = dict(
        num_workers=workers,
        pin_memory=device == "cuda",
        persistent_workers=workers > 0,
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.train.batch_size, shuffle=True,
        drop_last=len(train_ds) > cfg.train.batch_size, **common,
    )
    valid_loader = DataLoader(valid_ds, batch_size=cfg.train.batch_size, shuffle=False, **common)

    model = build_model_from_config(cfg).to(device)
    loss_fn = BCEDiceLoss(bce_weight=cfg.train.bce_weight, dice_weight=cfg.train.dice_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    grad_clip = getattr(cfg.train, "grad_clip", 5.0)
    epochs = cfg.train.epochs
    scheduler = build_scheduler(
        optimizer,
        epochs=epochs,
        warmup_epochs=getattr(cfg.train, "warmup_epochs", 1.0),
        lr_min_ratio=getattr(cfg.train, "lr_min", 0.02),
        steps_per_epoch=max(len(train_loader), 1),
    )
    use_amp = bool(cfg.train.amp) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    checkpoints_dir = Path(cfg.paths.checkpoints_dir)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = Path(getattr(cfg.paths, "logs_dir", "outputs/logs"))
    logs_dir.mkdir(parents=True, exist_ok=True)
    history_path = logs_dir / f"history_fold{fold}.csv"

    start_epoch, best_dice = 0, 0.0
    last_ckpt = checkpoints_dir / f"last_fold{fold}.pt"
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        start_epoch = ck["epoch"]
        best_dice = ck.get("best_dice", 0.0)
        print(f"Продолжаем с эпохи {start_epoch}, лучший dice={best_dice:.4f}")

    patience = getattr(cfg.train, "patience", 0)
    bad_epochs = 0
    resume_wrote_header = history_path.exists()

    with open(history_path, "a", newline="", encoding="utf-8") as hist_fh:
        writer = csv.writer(hist_fh)
        if not resume_wrote_header:
            writer.writerow(["epoch", "train_loss", "valid_loss", "valid_dice", "valid_dice_gt", "lr"])

        for epoch in range(start_epoch + 1, epochs + 1):
            print(f"\n=== Эпоха {epoch}/{epochs} (lr={scheduler.get_last_lr()[0]:.2e}) ===")
            train_metrics = run_epoch(model, train_loader, loss_fn, optimizer, device, scaler, True, scheduler, grad_clip)
            valid_metrics = run_epoch(model, valid_loader, loss_fn, optimizer, device, None, False)

            lr_now = scheduler.get_last_lr()[0]
            print(
                f"Train loss={train_metrics['loss']:.4f} | "
                f"Valid loss={valid_metrics['loss']:.4f} dice={valid_metrics['dice']:.4f} "
                f"dice(тайлы с GT)={valid_metrics.get('dice_gt', float('nan')):.4f}"
            )
            writer.writerow([
                epoch, f"{train_metrics['loss']:.5f}", f"{valid_metrics['loss']:.5f}",
                f"{valid_metrics['dice']:.5f}", f"{valid_metrics.get('dice_gt', float('nan')):.5f}", f"{lr_now:.6e}",
            ])
            hist_fh.flush()

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_dice": best_dice,
                    "val_dice": valid_metrics["dice"],
                    "config": str(args.config),
                    "fold": fold,
                },
                last_ckpt,
            )

            # целевая метрика: Dice по тайлам С гломерулами. Общий tile-средний Dice
            # шумнее: пустые фоновые тайлы дают 1.0, а один FP-слайд роняет среднее.
            monitor = valid_metrics.get("dice_gt", float("nan"))
            if not np.isfinite(monitor):
                monitor = valid_metrics["dice"]

            if monitor > best_dice:
                best_dice = monitor
                bad_epochs = 0
                out = checkpoints_dir / f"best_epoch{epoch}_dice{best_dice:.4f}_fold{fold}.pt"
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_dice": best_dice,
                        "fold": fold,
                        "config": str(args.config),
                    },
                    out,
                )
                prune_top_checkpoints(checkpoints_dir, keep=getattr(cfg.train, "keep_top", 3), fold=fold)
                print(f"Новый лучший чекпоинт: {out.name}")
            else:
                bad_epochs += 1
                if patience and bad_epochs >= patience:
                    print(f"Early stopping: {patience} эпох без улучшения val Dice")
                    break

    print(f"\nОбучение завершено. Лучший val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
