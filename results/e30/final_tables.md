## Table 1 – Main results on the held-out test split (mean ± std over seeds)

| Backbone | Seeds | Params (M) | Loc F1 | Damage F1 (harmonic) | Damage F1 (macro) | Composite | Latency 1024² (ms) | Train s/epoch |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| ResNet-50 | 3 | 36.3 | 0.846 ± 0.006 | 0.660 ± 0.051 | 0.708 ± 0.035 | **0.716 ± 0.038** | 45.7 ± 0.1 | 247 ± 1 |
| ConvNeXt-Tiny | 3 | 40.0 | 0.862 ± 0.002 | 0.737 ± 0.009 | 0.762 ± 0.007 | **0.774 ± 0.006** | 118.3 ± 0.2 | 306 ± 1 |
| Swin-Tiny | 3 | 39.7 | 0.859 ± 0.001 | 0.721 ± 0.009 | 0.752 ± 0.005 | **0.763 ± 0.006** | 139.0 ± 0.1 | 434 ± 1 |

## Table 2 – Per-class damage F1 (mean ± std over seeds)

| Backbone | No damage | Minor | Major | Destroyed |
| :-- | :-: | :-: | :-: | :-: |
| ResNet-50 | 0.907 ± 0.002 | 0.460 ± 0.050 | 0.643 ± 0.090 | 0.823 ± 0.005 |
| ConvNeXt-Tiny | 0.919 ± 0.002 | 0.560 ± 0.015 | 0.746 ± 0.005 | 0.823 ± 0.009 |
| Swin-Tiny | 0.911 ± 0.003 | 0.530 ± 0.017 | 0.743 ± 0.001 | 0.823 ± 0.003 |

## Table 3 – Paired bootstrap over test tiles (2000 resamples, seed-averaged composite)

| Comparison | Mean difference | 95% CI | Share of resamples where A > B |
| :-- | :-: | :-: | :-: |
| ResNet-50 − ConvNeXt-Tiny | -0.059 | [-0.074, -0.045] | 0% |
| ResNet-50 − Swin-Tiny | -0.047 | [-0.061, -0.034] | 0% |
| ConvNeXt-Tiny − Swin-Tiny | +0.012 | [+0.004, +0.020] | 100% |

## Table 4 – Where ground-truth minor-damage pixels are predicted (row %, mean over seeds)

| Backbone | → background | → no damage | → minor | → major | → destroyed |
| :-- | :-: | :-: | :-: | :-: | :-: |
| ResNet-50 | 17.0% | 26.1% | 41.0% | 15.4% | 0.5% |
| ConvNeXt-Tiny | 15.1% | 23.4% | 51.3% | 9.9% | 0.3% |
| Swin-Tiny | 15.5% | 20.4% | 49.9% | 13.8% | 0.3% |

## Table 5 – Per-event results on the test split (mean over seeds)

Damage F1 here = mean over damage classes with ≥20,000 ground-truth pixels in that event's test tiles (the harmonic mean is not meaningful per event because several events lack some classes). Minor F1 shown only where minor damage is present.

| Event | Tiles | Classes present | ResNet-50 Loc / Dmg / Minor | ConvNeXt-Tiny Loc / Dmg / Minor | Swin-Tiny Loc / Dmg / Minor |
| :-- | :-: | :-: | :-: | :-: | :-: |
| guatemala-volcano | 5 | N | 0.58 / 0.91 / – | 0.55 / 0.93 / – | 0.54 / 0.92 / – |
| hurricane-florence | 108 | N,m,M | 0.87 / 0.60 / 0.07 | 0.90 / 0.66 / 0.21 | 0.89 / 0.64 / 0.17 |
| hurricane-harvey | 108 | N,m,M,D | 0.86 / 0.48 / 0.30 | 0.88 / 0.59 / 0.49 | 0.87 / 0.56 / 0.45 |
| hurricane-matthew | 73 | N,m,M,D | 0.75 / 0.46 / 0.70 | 0.77 / 0.52 / 0.78 | 0.77 / 0.48 / 0.76 |
| hurricane-michael | 98 | N,m,M,D | 0.85 / 0.57 / 0.48 | 0.86 / 0.56 / 0.52 | 0.86 / 0.56 / 0.50 |
| mexico-earthquake | 38 | N,m,M | 0.82 / 0.32 / 0.00 | 0.83 / 0.32 / 0.00 | 0.83 / 0.32 / 0.01 |
| midwest-flooding | 80 | N,m,M,D | 0.86 / 0.38 / 0.01 | 0.88 / 0.39 / 0.05 | 0.87 / 0.40 / 0.00 |
| palu-tsunami | 42 | N,M,D | 0.86 / 0.67 / – | 0.88 / 0.70 / – | 0.88 / 0.71 / – |
| santa-rosa-wildfire | 74 | N,m,D | 0.86 / 0.63 / 0.00 | 0.88 / 0.63 / 0.01 | 0.88 / 0.64 / 0.05 |
| socal-fire | 307 | N,m,M,D | 0.83 / 0.44 / 0.00 | 0.85 / 0.44 / 0.00 | 0.85 / 0.44 / 0.03 |

## Table 6 – Seg-Grad-CAM EBPG at three depths, all test tiles with ≥0.5% buildings (mean over seeds)

EBPG(GT) = share of CAM energy inside ground-truth footprints. EBPG(pred) = share inside the model's *own* predicted footprints. ρ = Spearman correlation between per-tile EBPG(GT) and per-tile localization precision.

| Backbone | Layer | Tiles | EBPG(GT) | Building area | EBPG / area (median) | EBPG(pred) | ρ with loc. precision |
| :-- | :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| ResNet-50 | head0 | 541 | 58.0% | 9.8% | 9.73× | 62.9% | +0.28 |
| ResNet-50 | fuse16 | 541 | 30.4% | 9.8% | 3.24× | 33.1% | +0.00 |
| ResNet-50 | fuse32 | 541 | 14.4% | 9.8% | 1.44× | 15.7% | -0.03 |
| ConvNeXt-Tiny | head0 | 541 | 64.4% | 9.8% | 11.02× | 69.3% | +0.35 |
| ConvNeXt-Tiny | fuse16 | 541 | 43.6% | 9.8% | 5.56× | 47.0% | +0.03 |
| ConvNeXt-Tiny | fuse32 | 541 | 16.6% | 9.8% | 1.66× | 17.9% | +0.03 |
| Swin-Tiny | head0 | 541 | 59.4% | 9.8% | 10.11× | 64.0% | +0.27 |
| Swin-Tiny | fuse16 | 541 | 29.4% | 9.8% | 2.76× | 31.9% | +0.01 |
| Swin-Tiny | fuse32 | 541 | 10.3% | 9.8% | 1.07× | 11.2% | -0.07 |

## Table 7 – Individual runs

| Backbone | Seed | Best epoch (val) | Best val composite | Test composite | Test minor F1 | Device |
| :-- | :-: | :-: | :-: | :-: | :-: | :-- |
| ResNet-50 | 42 | 20 | 0.674 | 0.672 | 0.402 | NVIDIA B200 MIG 1g.23gb |
| ResNet-50 | 43 | 25 | 0.751 | 0.740 | 0.492 | NVIDIA B200 MIG 1g.23gb |
| ResNet-50 | 44 | 25 | 0.749 | 0.735 | 0.486 | NVIDIA B200 MIG 1g.23gb |
| ConvNeXt-Tiny | 42 | 30 | 0.773 | 0.771 | 0.549 | NVIDIA B200 MIG 1g.23gb |
| ConvNeXt-Tiny | 43 | 20 | 0.782 | 0.781 | 0.577 | NVIDIA B200 MIG 1g.23gb |
| ConvNeXt-Tiny | 44 | 20 | 0.780 | 0.771 | 0.555 | NVIDIA B200 MIG 1g.23gb |
| Swin-Tiny | 42 | 30 | 0.774 | 0.758 | 0.515 | NVIDIA B200 MIG 1g.23gb |
| Swin-Tiny | 43 | 30 | 0.775 | 0.761 | 0.526 | NVIDIA B200 MIG 1g.23gb |
| Swin-Tiny | 44 | 30 | 0.783 | 0.769 | 0.549 | NVIDIA B200 MIG 1g.23gb |
