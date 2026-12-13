"""
3-Model Master Benchmark Script for UCloud.
Trains and evaluates the three backbones under the identical Siamese-FPN decoder:
  1. ResNet-50 (Standard CNN baseline)
  2. ConvNeXt-Tiny (Modernized CNN)
  3. Swin-Tiny (Hierarchical Vision Transformer)

Generates the unified Results Table for the Stage 1 Pre-Thesis deliverable.

Usage:
    python benchmark.py
    python benchmark.py --skip-train # Evaluates existing checkpoints
"""
import os
import sys
import json
import gc
import argparse
import traceback
from pathlib import Path

import torch

from config import Config, add_common_args
import train
import evaluate


def completed_epochs(latest_ckpt_path):
    """Number of fully completed epochs recorded in latest_*.pth (0 if absent/unreadable)."""
    if not os.path.exists(latest_ckpt_path):
        return 0
    try:
        ckpt = torch.load(latest_ckpt_path, map_location="cpu", weights_only=True)
        return int(ckpt.get("epoch", 0)) if isinstance(ckpt, dict) else 0
    except Exception as e:
        print(f"[!] Could not read {latest_ckpt_path} ({e}); will retrain/resume.")
        return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Run complete 3-Model Siamese-FPN Benchmark on UCloud")
    parser.add_argument("--skip-train", action="store_true", help="Skip training and evaluate checkpoints directly")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Limit training samples (for quick pilot)")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Limit validation samples")
    parser = add_common_args(parser)
    return parser.parse_args()


def generate_markdown_report(results, output_path):
    """Generates the primary publication results table for the report with data-driven observations (Fixes C3)."""
    md = []
    md.append("# 3-Model xBD Benchmark Deliverable: Stage 1 Pre-Thesis Report\n")
    md.append("Unified Siamese-FPN architecture across three backbones under identical lateral projection ($d=256$) and training loss.\n")

    # Table 1: Primary Results
    md.append("## 1. Primary Model Comparison Table (Official Test Split)\n")
    md.append("| Architecture | Type | Params (M) | Loc F1 | Dmg F1 (Harmonic) | Dmg F1 (Macro) | Composite Score | Latency (1024 Native) | Hardware |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    type_mapping = {
        "resnet50": "Standard CNN Baseline",
        "convnext": "Modernized CNN (7x7 kernels)",
        "swin": "Hierarchical Vision Transformer (Shifted Windows)"
    }

    for item in results:
        b = item["backbone"]
        m = item["metrics"]
        lat = item["latency_ms"]["1024x1024"]["median_ms"]
        p_count = item["parameters_M"]
        dev = item.get("device_name", "GPU")

        arch_type = "CNN"
        for k, v in type_mapping.items():
            if k in b.lower():
                arch_type = v
                break

        md.append(
            f"| **{b}** | {arch_type} | {p_count:.1f}M | {m['f1_localization']:.3f} | "
            f"{m['f1_damage_harmonic']:.3f} | {m['f1_damage_macro_mean']:.3f} | "
            f"**{m['xview2_style_composite']:.3f}** | {lat:.1f} ms | {dev} |"
        )

    # Table 2: Detailed Per-Class Damage F1
    md.append("\n## 2. Per-Class Damage Breakdown\n")
    md.append("| Architecture | No Damage F1 | Minor Damage F1 | Major Damage F1 | Destroyed F1 | Lowest Damage Class |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    weakest_classes = {}
    for item in results:
        b = item["backbone"]
        cls_f1 = item["metrics"]["per_class_f1"]
        # Find weakest class dynamically (Fixes C3)
        damage_only = {k: v for k, v in cls_f1.items() if k != "background"}
        weakest = min(damage_only.items(), key=lambda x: x[1])[0] if damage_only else "N/A"
        weakest_classes[b] = weakest

        md.append(
            f"| **{b}** | {cls_f1.get('no_damage', 0.0):.3f} | "
            f"{cls_f1.get('minor_damage', 0.0):.3f} | "
            f"{cls_f1.get('major_damage', 0.0):.3f} | "
            f"{cls_f1.get('destroyed', 0.0):.3f} | **{weakest}** |"
        )

    # Table 3: Explainability EBPG
    md.append("\n## 3. Explainability & Spatial Faithfulness (Seg-Grad-CAM & EBPG)\n")
    md.append("| Architecture | Mean EBPG (Inside Footprints) | Mean Building Area | Median Ratio Above Chance |")
    md.append("| :--- | :---: | :---: | :---: |")

    for item in results:
        b = item["backbone"]
        eb = item.get("ebpg_explainability", {})
        md.append(
            f"| **{b}** | {eb.get('mean_ebpg', 0.0)*100:.1f}% | "
            f"{eb.get('mean_building_area', 0.0)*100:.1f}% | "
            f"{eb.get('median_ratio', 1.0):.2f}x |"
        )

    # Dynamically generated observations from actual numbers (Fixes C3)
    md.append("\n## Key Scientific Observations (Data-Driven)\n")
    for item in results:
        b = item["backbone"]
        lat = item["latency_ms"]["1024x1024"]["median_ms"]
        weak = weakest_classes.get(b, "unknown")
        speed_claim = "sub-second operational latency" if lat < 1000.0 else f"latency of {lat:.1f} ms"
        md.append(f"- **{b}:** The lowest-performing damage class was **{weak}** (F1: {item['metrics']['per_class_f1'].get(weak, 0.0):.3f}). Inference ran at {speed_claim} on {item.get('device_name', 'accelerator')}.")

    report_content = "\n".join(md)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    return report_content


def main():
    cli_args = parse_args()
    cfg = Config(cli_args)

    print("=" * 75)
    print("  LAUNCHING 3-MODEL BENCHMARK SUITE FOR UCLOUD")
    print(f"  Target Models: {cfg.backbones}")
    print("=" * 75)

    # Fail fast before hours of training if a split is missing (e.g. XBD_TEST_DIR not set in .env)
    needed = {"test (XBD_TEST_DIR)": cfg.test_dir}
    if not cli_args.skip_train:
        needed.update({"train (XBD_TRAIN_DIR)": cfg.train_dir, "val (XBD_VAL_DIR)": cfg.val_dir})
    missing = [f"{name}: {path}" for name, path in needed.items()
               if not (os.path.isdir(os.path.join(path, "images")) and os.path.isdir(os.path.join(path, "targets")))]
    if missing:
        print("[!] Dataset split(s) missing 'images/' + 'targets/':\n    " + "\n    ".join(missing))
        return 2

    all_results = []
    summary_json = os.path.join(cfg.output_dir, "benchmark_summary.json")

    failed_backbones = []

    for backbone in cfg.backbones:
        clean_name = backbone.replace(".", "_").replace("/", "_")
        ckpt_path = os.path.join(cfg.checkpoint_dir, f"best_{clean_name}.pth")
        latest_path = os.path.join(cfg.checkpoint_dir, f"latest_{clean_name}.pth")

        try:
            # 1. Training (Fixes H6: fail clearly if --skip-train and checkpoint missing)
            if cli_args.skip_train:
                if not os.path.exists(ckpt_path):
                    raise FileNotFoundError(f"--skip-train specified but checkpoint not found: {ckpt_path}")
            else:
                # best_*.pth is written from epoch 1 onwards, so its existence does NOT mean training
                # finished. Only skip when latest_*.pth reports all epochs done; otherwise resume.
                done_epochs = completed_epochs(latest_path)
                if done_epochs >= cfg.epochs and os.path.exists(ckpt_path):
                    print(f"\n>>> [Stage 1/2] {backbone}: training already complete "
                          f"({done_epochs}/{cfg.epochs} epochs), skipping <<<")
                else:
                    resume_note = f" (resuming after epoch {done_epochs})" if done_epochs else ""
                    print(f"\n>>> [Stage 1/2] Training Backbone: {backbone}{resume_note} <<<")
                    train_args = argparse.Namespace(
                        backbone=backbone,
                        resume=True,
                        ordinal_weight=0.0,
                        max_train_samples=cli_args.max_train_samples,
                        max_val_samples=cli_args.max_val_samples,
                        train_dir=cfg.train_dir,
                        val_dir=cfg.val_dir,
                        test_dir=cfg.test_dir,
                        output_dir=cfg.output_dir,
                        checkpoint_dir=cfg.checkpoint_dir,
                        log_dir=cfg.log_dir,
                        device=cfg.device,
                        batch_size=cfg.batch_size,
                        epochs=cfg.epochs,
                        lr=cfg.lr,
                        weight_decay=cfg.weight_decay,
                        crop_size=cfg.crop_size,
                        use_amp=cfg.use_amp,
                        num_workers=cfg.num_workers,
                        seed=cfg.seed
                    )
                    ckpt_path = train.run_training(train_args)

            # 2. Evaluation on official held-out TEST split (Fixes C2)
            print(f"\n>>> [Stage 2/2] Evaluating Backbone: {backbone} on TEST split <<<")
            eval_args = argparse.Namespace(
                checkpoint=ckpt_path,
                backbone=backbone,
                split="test",
                max_val_samples=cli_args.max_val_samples,
                n_gradcam=cfg.gradcam_tiles,
                train_dir=cfg.train_dir,
                val_dir=cfg.val_dir,
                test_dir=cfg.test_dir,
                output_dir=cfg.output_dir,
                checkpoint_dir=cfg.checkpoint_dir,
                log_dir=cfg.log_dir,
                device=cfg.device,
                batch_size=cfg.batch_size,
                epochs=cfg.epochs,
                lr=cfg.lr,
                crop_size=cfg.crop_size,
                use_amp=cfg.use_amp,
                num_workers=cfg.num_workers,
                seed=cfg.seed
            )
            res = evaluate.run_evaluation(eval_args)
            all_results.append(res)

            # Incrementally save results after each model (Fixes H6: no loss on late crash)
            with open(summary_json, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2)

        except Exception as e:
            traceback.print_exc()
            print(f"\n[!] ERROR in backbone {backbone}: {e}")
            print("    Continuing with remaining models in benchmark...\n")
            failed_backbones.append(backbone)
            continue
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 3. Generate Benchmark Report and Tables
    report_md_path = os.path.join(cfg.output_dir, "benchmark_report.md")
    report_text = generate_markdown_report(all_results, report_md_path)

    print("\n" + "=" * 75)
    print("  3-MODEL BENCHMARK SUITE COMPLETE!")
    print(f"  Summary JSON:   {summary_json}")
    print(f"  Final Report:   {report_md_path}")
    print("=" * 75)
    print("\n" + report_text)

    # Non-zero exit so run_ucloud.sh (set -e) does not report success on a partial benchmark
    if failed_backbones:
        print(f"\n[!] {len(failed_backbones)}/{len(cfg.backbones)} backbone(s) FAILED: {failed_backbones}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
