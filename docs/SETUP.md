# Setup guide

Instructions for running the xBD backbone benchmark on two kinds of machine: a laptop, for the API, dashboard and evaluation, and a GPU server, for training.

## 1. Requirements

- Python 3.10 or newer (tested with 3.11).
- For training, an NVIDIA GPU with at least 16 GB of memory. The reported runs used an NVIDIA B200 MIG 1g.23gb slice.
- For inference, any machine. CUDA, Apple Silicon (MPS) and CPU are all detected automatically.
- About 50 GB of disk space for the xBD dataset.

## 2. Install

```bash
git clone <this-repository-url> xbd-benchmark
cd xbd-benchmark

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

The default `torch` wheel works on macOS and on CPU. For a specific CUDA version, install PyTorch first from <https://pytorch.org/get-started/locally/>, then run `pip install -r requirements.txt`.

Check the installation. This builds all three backbones and runs a forward pass, the loss and the metrics on random tensors:

```bash
python tests/test_pipeline.py
python -m pytest tests/ -q
```

These tests don't need the dataset or internet access. Training downloads the ImageNet-pretrained backbone weights from the Hugging Face Hub the first time it runs.

## 3. Get the xBD dataset

xBD is released under CC BY-NC-SA 4.0. Download it from the official site, <https://xview2.org/dataset> (registration required). Alternatively, use the Kaggle mirror with your own Kaggle API credentials:

```bash
pip install kaggle
# put your own token in ~/.kaggle/kaggle.json (never commit it)
kaggle datasets download -d tunguz/xview2-challenge-dataset-train-and-test
unzip xview2-challenge-dataset-train-and-test.zip -d data/
```

Every split folder must contain `images/` and `targets/`:

```
data/
├── train/      # tier1 + tier3 merged (9,168 pairs), used for training
│   ├── images/   <tile>_pre_disaster.png, <tile>_post_disaster.png
│   ├── targets/  <tile>_post_disaster_target.png   (0 background, 1–4 damage, 255 ignore)
│   └── labels/   <tile>_post_disaster.json         (optional: building polygons)
├── hold/       # 933 pairs, used for checkpoint selection
└── test/       # 933 pairs, official test split, used once for final scores
```

To reproduce the reported setup, copy the files from `tier3/` into `train/` (both `images/` and `targets/`).

Before training, you can check the masks:

```bash
python tools/audit_labels.py --help
```

## 4. Configure

```bash
cp .env.example .env
```

Edit `.env`. The settings you will usually change:

| Variable | Meaning | Default |
| --- | --- | --- |
| `XBD_TRAIN_DIR` / `XBD_VAL_DIR` / `XBD_TEST_DIR` | dataset folders | `./data/train`, `./data/hold`, `./data/test` |
| `CHECKPOINT_DIR` | where `best_<backbone>.pth` files are written and read | `./outputs/checkpoints` |
| `DEVICE` | `cuda`, `mps`, `cpu`, or empty for automatic | automatic |
| `USE_AMP` | mixed precision (fp16) | `true` |
| `EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, `CROP_SIZE`, `SEED` | training settings | 30, 8, 1.5e-4, 512, 42 |
| `BENCHMARK_BACKBONES` | backbones that `benchmark.py` runs | ResNet-50, ConvNeXt-T, Swin-T |

Every script also accepts command-line overrides, for example `--train-dir`, `--epochs`, `--batch-size` and `--device`. Run any script with `--help` to see them all. `.env` is listed in `.gitignore`, so keep machine-specific paths there.

## 5. Train and evaluate

### All three backbones

```bash
bash run_ucloud.sh            # pre-flight test, then benchmark.py
# or
python benchmark.py           # train + test-split evaluation + comparison tables
python benchmark.py --skip-train   # tables only, from existing checkpoints
```

This writes `outputs/benchmark_report.md`, `outputs/benchmark_summary.json` and the checkpoints to `outputs/checkpoints/`.

### One backbone

```bash
python train.py --backbone convnext_tiny.fb_in1k --epochs 30 --batch-size 8
python train.py --backbone convnext_tiny.fb_in1k --resume     # continue an interrupted run
```

To repeat the three-seed study, run each backbone with `SEED=42`, `43` and `44`. Give each seed its own output folders, for example
`SEED=43 OUTPUT_DIR=./outputs_seed43 CHECKPOINT_DIR=./outputs_seed43/checkpoints python train.py ...`.
Shell variables take precedence over `.env`.

### Evaluate a checkpoint

```bash
python evaluate.py \
    --checkpoint outputs/checkpoints/best_convnext_tiny_fb_in1k.pth \
    --backbone convnext_tiny.fb_in1k --split test
```

This reports localisation F1, per-class damage F1, the harmonic damage F1, the xView2 composite, latency and Seg-Grad-CAM EBPG.

For quick smoke tests on a laptop, add `--max-train-samples 32 --max-val-samples 8`.

## 6. Run the API and dashboard

The API and the dashboard both load `best_<backbone>.pth` files from `CHECKPOINT_DIR`. The trained weights (about 1.3 GB) are not stored in git. Train them as in section 5, or place the provided files like this:

```
xbd_models_e30/seed43/
├── best_resnet50_a1_in1k.pth
├── best_convnext_tiny_fb_in1k.pth
└── best_swin_tiny_patch4_window7_224.pth
```

Then set the following in `.env`:

```ini
CHECKPOINT_DIR=./xbd_models_e30/seed43
XBD_VAL_DIR=./data/hold        # optional: sample tiles for the Evaluate tab
XBD_TEST_DIR=./data/test       # optional
```

Start both services, each in its own terminal:

```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000       # API, docs at http://localhost:8000/docs
streamlit run app/app.py --server.port 8501            # dashboard at http://localhost:8501
```

Smoke test the API:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/models
```

## 7. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `No checkpoint found for …` | `CHECKPOINT_DIR` is wrong, or a relative path is resolved from a different folder. Use an absolute path, or start the services from the repository root. |
| `No local xBD folder found` in the dashboard | Set `XBD_VAL_DIR` or `XBD_TEST_DIR` to a folder that contains `images/` and `targets/`. |
| `Dataset path … is invalid` | The split folder needs `images/` and `targets/` subfolders (see section 3). |
| Training loss becomes `NaN` (fp16 overflow) | Restart the run, or set `USE_AMP=false`. Gradient clipping is already on. |
| Out of memory | Lower `BATCH_SIZE` or `CROP_SIZE`. |
| Very slow on a Mac | Check that the dashboard sidebar shows `mps`. Set `DEVICE=mps` if it doesn't. |
