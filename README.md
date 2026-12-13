# Building Damage Assessment on xBD: ResNet-50 vs ConvNeXt-Tiny vs Swin-Tiny

A controlled benchmark of three image encoders for building damage assessment from pre- and post-disaster satellite images (the [xBD](https://xview2.org/dataset) dataset). The study compares a classic CNN, a modern CNN and a Vision Transformer. All three share one Siamese-FPN decoder, loss, data and training schedule; only the encoder changes. The repository also includes a small FastAPI service and a Streamlit dashboard.

- **Full report:** [docs/benchmark_report.md](docs/benchmark_report.md) ([PDF](docs/benchmark_report.pdf))
- **Setup guide:** [docs/SETUP.md](docs/SETUP.md)
- **Raw results:** [results/e30/](results/e30/) (per-run test evaluations, training histories, all tables)

## Results

The models were trained on official xBD train + tier3 (9,168 pairs) for 30 epochs, with the checkpoint selected on *hold* and scored once on the official *test* split (933 pairs). Values are the mean ± std over seeds 42, 43 and 44. Scores are pixel-level and use the xView2 formula: composite = 0.3 × localisation F1 + 0.7 × harmonic damage F1.

| Encoder | timm weights | Localisation F1 | Damage F1 (harmonic) | Composite | Latency, B200 MIG |
| --- | --- | --- | --- | --- | --- |
| ResNet-50 | `resnet50.a1_in1k` | 0.846 ± 0.006 | 0.660 ± 0.051 | 0.716 ± 0.038 | 46 ms |
| ConvNeXt-Tiny | `convnext_tiny.fb_in1k` | **0.862 ± 0.002** | **0.737 ± 0.009** | **0.774 ± 0.006** | 118 ms |
| Swin-Tiny | `swin_tiny_patch4_window7_224` | 0.859 ± 0.001 | 0.721 ± 0.009 | 0.763 ± 0.006 | 139 ms |

ConvNeXt-Tiny and Swin-Tiny beat ResNet-50 on every seed. ConvNeXt-Tiny is slightly ahead of Swin-Tiny. Minor damage is the hardest class for all three, with F1 between 0.46 and 0.56. The report covers significance tests, efficiency on a laptop, Seg-Grad-CAM attribution and limitations.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then set the dataset and checkpoint paths
python -m pytest tests/ -q      # checks the installation; no dataset needed

python benchmark.py             # train + evaluate all three encoders (GPU)
uvicorn app.api:app --port 8000 # REST API, docs at http://localhost:8000/docs
streamlit run app/app.py        # dashboard at http://localhost:8501
```

[docs/SETUP.md](docs/SETUP.md) covers dataset download and folder layout, configuration, multi-seed training, the trained weights and troubleshooting.

## Model

```
pre image ──┐                        ┌── shared encoder (ResNet-50 / ConvNeXt-T / Swin-T)
            ├─ 4 stages (stride 4–32) ┤
post image ─┘                        └── same weights

per stage:  concat[pre, post, |post − pre|] → conv  →  top-down FPN (256 ch)  →  stride-4 head  →  5 classes
classes: 0 background · 1 no damage · 2 minor · 3 major · 4 destroyed   (255 = ignored)
```

Training uses 512 × 512 crops with flips and 90° rotations, AdamW (lr 1.5e-4), a cosine schedule, batch size 8, fp16 mixed precision, gradient clipping and a Focal + Dice loss with class weights 0.2/1/2/2/2.

## Repository layout

```
├── config.py              # settings from .env, with CLI overrides
├── train.py               # train one encoder
├── evaluate.py            # evaluate a checkpoint (metrics, latency, Seg-Grad-CAM EBPG)
├── benchmark.py           # train + evaluate all encoders, write comparison tables
├── run_ucloud.sh          # pre-flight test + benchmark on a GPU server
├── src/
│   ├── dataset.py         # paired pre/post xBD loader
│   ├── model.py           # Siamese-FPN for any timm encoder
│   ├── loss.py            # Focal + Dice (+ optional ordinal) loss
│   ├── metrics.py         # xView2-style scoring and EBPG
│   ├── explainability.py  # Seg-Grad-CAM
│   ├── inference.py       # checkpoint loading and preprocessing shared by API and UI
│   ├── visualize.py       # overlays, error maps, heatmaps
│   ├── osm_export.py      # building-level GeoJSON export of predictions (for review only)
│   └── utils.py           # device detection, seeding, latency timing
├── app/
│   ├── api.py             # FastAPI service
│   └── app.py             # Streamlit dashboard
├── tests/                 # pytest suite (pipeline, Grad-CAM, visualisation, API, export)
├── tools/audit_labels.py  # mask and class-distribution checks
├── results/e30/           # results of the 30-epoch, 3-seed study
└── docs/                  # report and setup guide
```

Model weights (`*.pth`), datasets, `outputs/` and `.env` are not tracked by git.

## API

| Endpoint | Input (multipart) | Returns |
| --- | --- | --- |
| `GET /health` | – | status, device, loaded models |
| `GET /models` | – | available encoders with their scores and latency |
| `POST /predict` | `pre_file`, `post_file` | damage distribution; with `?return_mask=true` also the class mask and overlay (PNG, base64) |
| `POST /evaluate` | `pre_file`, `post_file`, `target_file` | tile metrics, confusion matrix, prediction / ground-truth overlays, error map |
| `POST /gradcam` | `pre_file`, `post_file` | Seg-Grad-CAM heatmap |
| `POST /export/geojson` | `pre_file`, `post_file`, `label_file` (xBD JSON) | building polygons with the predicted damage class, as GeoJSON |

All endpoints take an optional `?backbone=` (default `convnext_tiny.fb_in1k`). Error codes: `400` invalid input, `413` image too large, `503` checkpoint missing.

Scores in the API and dashboard are computed per tile. A damage class absent from both the ground truth and the prediction scores F1 = 0, so single-tile scores are lower than dataset-level scores.

## Data and licence

xBD: Gupta et al., *xBD: A Dataset for Assessing Building Damage from Satellite Imagery*, CVPR Workshops 2019. The imagery and labels are licensed CC BY-NC-SA 4.0, so models trained here are for non-commercial research use. The GeoJSON export holds model predictions, not verified damage. Review it before using it anywhere, and don't upload it to OpenStreetMap as fact.
