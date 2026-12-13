"""
Single Backbone Training Script for xBD Building Damage Assessment on UCloud.
Usage:
    python train.py --backbone resnet50.a1_in1k
    python train.py --backbone convnext_tiny.fb_in1k --epochs 30 --batch-size 8
    python train.py --backbone swin_tiny_patch4_window7_224 --use-amp
"""
import os
import sys
import time
import json
import argparse
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from config import Config, add_common_args
from src.dataset import XBDDataset
from src.model import SiameseFPN
from src.loss import XBDLoss
from src.metrics import XBDMetrics
from src.utils import get_device, set_seed, sync_device, count_parameters


def parse_args():
    parser = argparse.ArgumentParser(description="Train a single Siamese-FPN backbone on xBD")
    parser.add_argument("--backbone", type=str, default="resnet50.a1_in1k",
                        help="Backbone architecture (resnet50.a1_in1k, convnext_tiny.fb_in1k, swin_tiny_patch4_window7_224)")
    parser.add_argument("--ordinal-weight", type=float, default=0.0,
                        help="Weight for ordinal severity distance loss (default 0.0, e.g. 0.5 for Stage 2 experiments)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from latest checkpoint if available")
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="Limit number of training samples (for quick sanity checks)")
    parser.add_argument("--max-val-samples", type=int, default=None,
                        help="Limit number of validation samples")
    parser = add_common_args(parser)
    return parser.parse_args()


def train_epoch(model, dataloader, optimizer, criterion, scaler, device, use_amp=True):
    model.train()
    running_loss = 0.0
    t0 = time.perf_counter()

    for step, batch in enumerate(dataloader):
        pre = batch["pre"].to(device, non_blocking=True)
        post = batch["post"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp and device.type == "cuda":
            with torch.amp.autocast("cuda"):
                logits = model(pre, post)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(pre, post)
            loss = criterion(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        running_loss += loss.item()

    sync_device(device)
    epoch_time = time.perf_counter() - t0
    avg_loss = running_loss / max(len(dataloader), 1)
    return avg_loss, epoch_time


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    metrics = XBDMetrics()
    for batch in dataloader:
        pre = batch["pre"].to(device, non_blocking=True)
        post = batch["post"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)

        logits = model(pre, post)
        preds = logits.argmax(dim=1)
        metrics.update(preds, target)
    return metrics.compute()


def run_training(args):
    cfg = Config(args)
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    print("=" * 70)
    print("  xBD Building Damage Assessment: Backbone Training")
    print("=" * 70)
    print(f"Backbone:           {args.backbone}")
    print(f"Device:             {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'Non-CUDA'})")
    print(f"Mixed Precision:    {cfg.use_amp and device.type == 'cuda'}")
    print(f"Train Path:         {cfg.train_dir}")
    print(f"Val Path:           {cfg.val_dir}")
    print(f"Batch Size:         {cfg.batch_size} (Workers: {cfg.num_workers})")
    print(f"Epochs:             {cfg.epochs} (LR: {cfg.lr})")
    print("=" * 70)

    # 1. Datasets & Loaders
    train_ds = XBDDataset(cfg.train_dir, img_size=cfg.crop_size, is_train=True, max_samples=args.max_train_samples)
    val_ds = XBDDataset(cfg.val_dir, is_train=False, max_samples=args.max_val_samples)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=(device.type == "cuda")
    )
    # Use max batch size 2 for validation to prevent CUDA OOM on 1024x1024 full native tiles
    val_batch_size = max(1, min(cfg.batch_size // 2, 2))
    val_loader = DataLoader(
        val_ds, batch_size=val_batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=(device.type == "cuda")
    )
    print(f"Loaded {len(train_ds)} training pairs and {len(val_ds)} validation pairs.\n")

    # 2. Model & Loss setup
    model = SiameseFPN(backbone_name=args.backbone, num_classes=5, d_fpn=256, pretrained=True).to(device)
    param_count = count_parameters(model)
    print(f"Model parameters: {param_count:.2f}M")

    class_weights = torch.tensor(cfg.class_weights, dtype=torch.float32, device=device)
    criterion = XBDLoss(
        focal_weight=1.0, dice_weight=1.0, ordinal_weight=args.ordinal_weight,
        class_weights=class_weights, ignore_bg_dice=True
    )

    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and device.type == "cuda"))

    clean_name = args.backbone.replace(".", "_").replace("/", "_")
    best_ckpt_path = os.path.join(cfg.checkpoint_dir, f"best_{clean_name}.pth")
    latest_ckpt_path = os.path.join(cfg.checkpoint_dir, f"latest_{clean_name}.pth")
    log_file = os.path.join(cfg.log_dir, f"train_history_{clean_name}.json")

    start_epoch = 1
    best_score = -1.0
    history = {
        "backbone": args.backbone,
        "param_count_M": param_count,
        "epochs": []
    }

    if args.resume and os.path.exists(latest_ckpt_path):
        print(f"Resuming training from {latest_ckpt_path}...")
        checkpoint = torch.load(latest_ckpt_path, map_location=device, weights_only=True)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
            if "optimizer_state" in checkpoint and checkpoint["optimizer_state"] is not None:
                optimizer.load_state_dict(checkpoint["optimizer_state"])
            if "scheduler_state" in checkpoint and checkpoint["scheduler_state"] is not None:
                scheduler.load_state_dict(checkpoint["scheduler_state"])
            if scaler and "scaler_state" in checkpoint and checkpoint["scaler_state"] is not None:
                scaler.load_state_dict(checkpoint["scaler_state"])
            start_epoch = checkpoint.get("epoch", 0) + 1
            best_score = checkpoint.get("best_score", -1.0)
            print(f"Resumed from epoch {start_epoch - 1} with best composite score {best_score:.4f}")
        else:
            model.load_state_dict(checkpoint)
            print("Loaded model state_dict from legacy checkpoint without optimizer state.")

        if os.path.exists(log_file):
            try:
                with open(log_file, "r", encoding="utf-8") as f:
                    history = json.load(f)
            except Exception as e:
                print(f"Could not load previous history: {e}")

    # 3. Training Loop
    for epoch in range(start_epoch, cfg.epochs + 1):
        loss, sec = train_epoch(model, train_loader, optimizer, criterion, scaler, device, use_amp=cfg.use_amp)
        scheduler.step()

        # Evaluate at mid and final epochs or every 5 epochs to monitor metrics
        is_eval_epoch = (epoch % 5 == 0) or (epoch == cfg.epochs) or (epoch == 1)
        eval_metrics = {}
        if is_eval_epoch:
            eval_metrics = evaluate(model, val_loader, device)
            comp = eval_metrics["xview2_style_composite"]
            loc_f1 = eval_metrics["f1_localization"]
            dmg_harm = eval_metrics["f1_damage_harmonic"]
            dmg_macro = eval_metrics["f1_damage_macro_mean"]

            print(
                f"Epoch [{epoch:02d}/{cfg.epochs:02d}] - Loss: {loss:.4f} ({sec:.1f}s) | "
                f"Loc F1: {loc_f1:.4f} | Dmg Harm: {dmg_harm:.4f} | Dmg Macro: {dmg_macro:.4f} | Comp: {comp:.4f}"
            )

            if comp > best_score:
                best_score = comp
                torch.save({
                    "epoch": epoch,
                    "backbone": args.backbone,
                    "state_dict": model.state_dict(),
                    "metrics": eval_metrics
                }, best_ckpt_path)
                print(f"  --> Saved new best checkpoint to {best_ckpt_path}")
        else:
            print(f"Epoch [{epoch:02d}/{cfg.epochs:02d}] - Loss: {loss:.4f} ({sec:.1f}s)")

        history["epochs"].append({
            "epoch": epoch,
            "train_loss": loss,
            "time_sec": sec,
            "eval": eval_metrics if is_eval_epoch else None
        })

        # Save checkpoint state after each epoch for fault-tolerant resumption
        torch.save({
            "epoch": epoch,
            "backbone": args.backbone,
            "state_dict": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler else None,
            "best_score": best_score,
        }, latest_ckpt_path)

        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    print("\n" + "=" * 70)
    print(f"Training Complete for {args.backbone}!")
    print(f"Best Composite Score: {best_score:.4f}")
    print(f"Best Checkpoint:      {best_ckpt_path}")
    print(f"History Log:          {log_file}")
    print("=" * 70 + "\n")
    return best_ckpt_path


if __name__ == "__main__":
    cli_args = parse_args()
    run_training(cli_args)
