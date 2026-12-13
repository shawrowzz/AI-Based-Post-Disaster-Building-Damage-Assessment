"""
Evaluation and Explainability Script.
Loads a checkpoint and produces full xView2 metrics and Seg-Grad-CAM EBPG analysis.
Usage:
    python evaluate.py --checkpoint outputs/checkpoints/best_resnet50_a1_in1k.pth --backbone resnet50.a1_in1k
"""
import os
import sys
import json
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import Config, add_common_args
from src.dataset import XBDDataset
from src.model import SiameseFPN
from src.metrics import XBDMetrics
from src.explainability import run_ebpg_study, save_attribution_figure, generate_seg_gradcam
from src.utils import get_device, set_seed, benchmark_inference_latency, count_parameters


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a Siamese-FPN checkpoint on xBD")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument("--backbone", type=str, default="resnet50.a1_in1k", help="Backbone architecture name")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test", "hold"], help="Dataset split to evaluate on (default: val; use test for final reported numbers)")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Limit number of evaluation tiles")
    parser.add_argument("--n-gradcam", type=int, default=None, help="Number of tiles for Grad-CAM EBPG analysis (default: from .env GRADCAM_TILES)")
    parser = add_common_args(parser)
    return parser.parse_args()


def run_evaluation(args):
    cfg = Config(args)
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    # Select split directory (Fixes C2: separate checkpoint selection from final test reporting)
    eval_split_dir = cfg.test_dir if args.split == "test" else cfg.val_dir
    n_gradcam_tiles = args.n_gradcam if args.n_gradcam is not None else cfg.gradcam_tiles

    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    cuda_version = torch.version.cuda if (device.type == "cuda" and hasattr(torch.version, 'cuda')) else "N/A"

    print("=" * 70)
    print("  Evaluating Siamese-FPN Checkpoint on xBD")
    print("=" * 70)
    print(f"Checkpoint:   {args.checkpoint}")
    print(f"Backbone:     {args.backbone}")
    print(f"Split:        {args.split} ({eval_split_dir})")
    print(f"Device:       {device_name} (CUDA: {cuda_version})")
    print("=" * 70)

    # 1. Dataset
    val_ds = XBDDataset(eval_split_dir, is_train=False, max_samples=args.max_val_samples)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=cfg.num_workers)

    # 2. Model setup and loading
    model = SiameseFPN(backbone_name=args.backbone, num_classes=5, pretrained=False).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        model.load_state_dict(state["state_dict"])
    else:
        model.load_state_dict(state)
    model.eval()

    params_m = count_parameters(model)
    print(f"Loaded weights ({params_m:.2f}M parameters).\n")

    # 3. Latency benchmark
    print("[1] Measuring Inference Latency...")
    lat_1024 = benchmark_inference_latency(model, device, input_size=1024, n_runs=20)
    lat_512 = benchmark_inference_latency(model, device, input_size=512, n_runs=30)
    print(f"  1024x1024 Native Tile: {lat_1024['median_ms']:.1f} ms (IQR: {lat_1024['p25_ms']:.1f}-{lat_1024['p75_ms']:.1f} ms) | {lat_1024['fps_pairs_per_sec']:.2f} pairs/sec")
    print(f"  512x512 Crop Tile:     {lat_512['median_ms']:.1f} ms (IQR: {lat_512['p25_ms']:.1f}-{lat_512['p75_ms']:.1f} ms) | {lat_512['fps_pairs_per_sec']:.2f} pairs/sec\n")

    # 4. Metric evaluation
    print(f"[2] Running Full Metrics on '{args.split}' Split...")
    metrics_calc = XBDMetrics()
    with torch.no_grad():
        for batch in val_loader:
            pre = batch["pre"].to(device)
            post = batch["post"].to(device)
            logits = model(pre, post)
            preds = logits.argmax(dim=1)
            metrics_calc.update(preds, batch["target"])
    res_metrics = metrics_calc.compute()

    print(f"  Localization F1:         {res_metrics['f1_localization']:.4f}")
    print(f"  Damage F1 (Harmonic):    {res_metrics['f1_damage_harmonic']:.4f}")
    print(f"  Damage F1 (Macro Mean):  {res_metrics['f1_damage_macro_mean']:.4f}")
    print(f"  xView2 Composite Score:  {res_metrics['xview2_style_composite']:.4f}")
    print("  Per-class Damage F1:")
    for c, val in res_metrics["per_class_f1"].items():
        print(f"    - {c:14s}: {val:.4f}  (Pixels: {res_metrics['gt_pixel_support'][c]:,})")

    # 5. Explainability (Seg-Grad-CAM & EBPG)
    print("\n[3] Running Seg-Grad-CAM & Energy-Based Pointing Game (EBPG)...")
    ebpg_res = run_ebpg_study(model, val_ds, device, n_tiles=n_gradcam_tiles)
    print(f"  Analyzed {ebpg_res['n_tiles']} tiles:")
    print(f"  - Mean EBPG (energy on buildings):    {ebpg_res['mean_ebpg']*100:.1f}%")
    print(f"  - Mean Building Area (uniform baseline): {ebpg_res['mean_building_area']*100:.1f}%")
    print(f"  - Median Ratio (Above Chance):        {ebpg_res['median_ratio']:.2f}x")
    print(f"  - Tiles Concentrated Above Chance:    {ebpg_res['tiles_above_chance']}/{ebpg_res['n_tiles']}")

    # Save diagnostic figure on tile with highest ground-truth damage
    clean_name = args.backbone.replace(".", "_").replace("/", "_")
    if ebpg_res["per_tile"]:
        top_tile = max(ebpg_res["per_tile"], key=lambda t: t["damaged_pixels"])
        sample = val_ds[top_tile["idx"]]
        pre = sample["pre"][None].to(device)
        post = sample["post"][None].to(device)
        cam, pred = generate_seg_gradcam(model, pre, post)
        fig_path = os.path.join(cfg.output_dir, f"gradcam_eval_{clean_name}_{args.split}.png")
        save_attribution_figure(sample, pred, cam, top_tile["ebpg"], top_tile["building_area"], fig_path)
        print(f"  Saved Grad-CAM figure to: {fig_path}")

    # Output JSON summary (Fixes H8: includes hardware metadata)
    summary = {
        "backbone": args.backbone,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "device_name": device_name,
        "cuda_version": cuda_version,
        "parameters_M": params_m,
        "latency_ms": {"1024x1024": lat_1024, "512x512": lat_512},
        "metrics": res_metrics,
        "ebpg_explainability": {
            "mean_ebpg": ebpg_res["mean_ebpg"],
            "mean_building_area": ebpg_res["mean_building_area"],
            "median_ratio": ebpg_res["median_ratio"],
            "tiles_above_chance": ebpg_res["tiles_above_chance"],
            "n_tiles": ebpg_res["n_tiles"]
        }
    }

    out_json = os.path.join(cfg.output_dir, f"eval_summary_{clean_name}_{args.split}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nFull evaluation summary saved to: {out_json}")
    return summary


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(args)
