# Controlled Comparison of ResNet-50, ConvNeXt-Tiny and Swin-Tiny for Building Damage Assessment on xBD

**Benchmark report** · MSc Computer Science, 3rd semester · 10 December 2026

---

## Summary

- **Research question.** Under a controlled training setup, how do a classic CNN (ResNet-50), a modern CNN (ConvNeXt-Tiny) and a Vision Transformer (Swin-Tiny) compare in building damage assessment in terms of predictive performance, inference efficiency and spatial attribution?
- **Setup.** One shared Siamese-FPN decoder; only the encoder changes. Trained on the official xBD *train* + *tier3* splits (9,168 image pairs, 19 disasters), checkpoints selected on *hold*, scored once on the official *test* split (933 pairs). Three seeds per backbone, 30 epochs, 9 runs in total.
- **Predictive performance.** ConvNeXt-Tiny scored highest (composite 0.774 ± 0.006), followed by Swin-Tiny (0.763 ± 0.006) and ResNet-50 (0.716 ± 0.038). Both modern backbones beat ResNet-50 on every seed, in both training rounds. ConvNeXt-Tiny led Swin-Tiny on every seed, by about 0.01.
- **Minor damage is the weak point for all three.** Its F1 is 0.46–0.56. Most of the errors are minor-damage pixels predicted as *no damage* or as background, not as major damage.
- **Efficiency.** All three models cost almost the same compute (≈ 550 GMAC per 1024 × 1024 pair), because the shared decoder dominates. Measured speed still differs: ResNet-50 is 2.6–3× faster than the others on the B200 GPU (1.3–1.4× on a laptop GPU), and ConvNeXt-Tiny is about 3× slower than the others on a laptop CPU.
- **Spatial attribution.** At the last decoder layer, 58–64% of the Seg-Grad-CAM energy falls inside building footprints, which cover 9.8% of the image. That is 10–11× what chance would give. In deeper layers it drops to near chance, and it tracks *where* buildings are rather than *which* damage class the model assigns.

---

## 1. Background and scope

We moved to this study after the SAR checks agreed in our earlier correspondence. In the Palu experiment, Sentinel-1 amplitude change reached an AUC of 0.815 at the 100 m neighbourhood level but an F1 of only 0.38 at building level, across 11,771 footprints. In addition, the post-event OpenStreetMap deletions in Nepal could not be trusted as damage labels. We therefore switched to xBD: 0.8 m optical imagery with building polygons and four damage classes.

The study compares three encoders under identical conditions. The Streamlit dashboard and API are kept small and serve only as the software deliverable; they are not part of the evaluation.

## 2. Method

### 2.1 Data and splits

| Purpose | xBD split | Image pairs | Disasters |
| :-- | :-- | :-: | :-: |
| Training | *train* (tier1) + *tier3* | 9,168 | 19 |
| Checkpoint selection | *hold* | 933 | 10 |
| Final scores (used once) | *test* | 933 | 10 |

Each pair is a 1024 × 1024 pre- and post-disaster image. The labels have five classes: background, no damage, minor damage, major damage and destroyed. Pixels outside these classes are ignored.

The official *test* split contains only the 10 tier1 disasters. All scores below therefore measure performance on disasters that also appear in training; they do not measure generalisation to new events (see Section 5).

An earlier **preliminary benchmark** trained on tier1 only, using an 80/10/10 split within each disaster. Its results are given in Section 3.1 as a consistency check.

### 2.2 Model

All three backbones share one **Siamese Feature Pyramid Network**.

- **Encoder.** The pre- and post-disaster images pass through the *same* encoder, with shared weights. Features are taken from four stages (stride 4, 8, 16, 32) and projected to 256 channels.
- **Fusion.** At each stage the network concatenates [pre, post, |post − pre|] and applies a convolution.
- **Decoder.** A top-down FPN pathway merges the four levels. They are upsampled to stride 4, concatenated, and passed to a segmentation head with 5 output classes.

| Encoder | timm weights | Encoder params | Full model params |
| :-- | :-- | :-: | :-: |
| ResNet-50 | `resnet50.a1_in1k` | 23.5 M | 36.3 M |
| ConvNeXt-Tiny | `convnext_tiny.fb_in1k` | 27.8 M | 40.0 M |
| Swin-Tiny | `swin_tiny_patch4_window7_224` | 27.5 M | 39.7 M |

The shared decoder adds about 12.5 M parameters to every model. All three encoders are ImageNet-1K pretrained, but with different recipes: ResNet-50 uses the modern timm "A1" recipe. Some of the differences we measure may therefore come from pretraining rather than from architecture.

### 2.3 Training

Training was identical for all runs:

- **Input and augmentation:** random 512 × 512 crops, horizontal and vertical flips, 90° rotations.
- **Optimisation:** AdamW (learning rate 1.5 × 10⁻⁴, weight decay 10⁻⁴), cosine decay to 10⁻⁶, batch size 8, 30 epochs, fp16 mixed precision, gradient clipping at 1.0.
- **Loss:** Focal loss (γ = 2, class weights 0.2 / 1 / 2 / 2 / 2) plus multi-class Dice loss, with equal weight.
- **Checkpoint selection:** validation on *hold* at epochs 1, 5, 10, 15, 20, 25 and 30. The checkpoint with the best validation composite is the one tested.
- **Seeds:** 42, 43, 44.
- **Hardware:** NVIDIA B200 MIG 1g.23gb slice on UCloud.

The cosine schedule has no warm-up, which differs from our plan. One Swin-Tiny run (seed 44) diverged at epoch 5 because of an fp16 overflow. We discarded it and reran it with identical settings.

### 2.4 Evaluation

- **Accuracy.** All metrics are computed per pixel on the full 1024 × 1024 test tiles:
  - localisation F1 (building vs background);
  - per-class damage F1 on ground-truth building pixels;
  - their harmonic mean;
  - the xView2 composite, 0.3 × localisation F1 + 0.7 × harmonic damage F1.

  We compute these with our own implementation of the xView2 formula, not the official scoring script.

- **Uncertainty.** We report mean ± standard deviation over the three seeds. Two significance tests are used:
  - a paired bootstrap over test tiles (2,000 resamples), which captures test-set variation;
  - a paired t-test over seeds, which captures training variation.

- **Efficiency.** We report parameters, multiply-accumulate operations (MACs), and the median latency per 1024 × 1024 pair at batch size 1 and fp32, on:
  - the B200 MIG slice;
  - an Apple M4 laptop (10-core CPU, 16 GB), on both its GPU and its CPU.

- **Spatial attribution.** We compute Seg-Grad-CAM for the building classes at three depths: the last decoder layer (head), and the fusion layers at stride 16 and stride 32. For each, the **Energy-Based Pointing Game (EBPG)** gives the share of attribution energy inside ground-truth footprints. We compare it with the footprints' share of the image, which is what chance would give.

  This uses all 541 test tiles where buildings cover at least 0.5% of the area. As planned, we treat attribution as a diagnostic, not as proof of how the model reasons.

## 3. Results

### 3.1 Predictive performance

**Table 1 – Official test split, mean ± std over 3 seeds (30 epochs)**

| Encoder | Localisation F1 | Damage F1 (harmonic) | Damage F1 (macro) | **Composite** |
| :-- | :-: | :-: | :-: | :-: |
| ResNet-50 | 0.846 ± 0.006 | 0.660 ± 0.051 | 0.708 ± 0.035 | **0.716 ± 0.038** |
| ConvNeXt-Tiny | 0.862 ± 0.002 | 0.737 ± 0.009 | 0.762 ± 0.007 | **0.774 ± 0.006** |
| Swin-Tiny | 0.859 ± 0.001 | 0.721 ± 0.009 | 0.752 ± 0.005 | **0.763 ± 0.006** |

**Table 2 – Per-class damage F1 (30 epochs)**

| Encoder | No damage | Minor | Major | Destroyed |
| :-- | :-: | :-: | :-: | :-: |
| ResNet-50 | 0.907 | 0.460 | 0.643 | 0.823 |
| ConvNeXt-Tiny | 0.919 | 0.560 | 0.746 | 0.823 |
| Swin-Tiny | 0.911 | 0.530 | 0.743 | 0.823 |

The gaps sit almost entirely in **minor** and **major** damage. All three encoders score the same on *destroyed* (0.823) and within 0.012 on *no damage*.

**Table 3 – Composite score of each run, and the result of training for 20 epochs instead of 30**

| Encoder | Seed 42 | Seed 43 | Seed 44 | 30-epoch mean | 20-epoch mean |
| :-- | :-: | :-: | :-: | :-: | :-: |
| ResNet-50 | 0.672 | 0.740 | 0.735 | 0.716 ± 0.038 | 0.719 ± 0.004 |
| ConvNeXt-Tiny | 0.771 | 0.781 | 0.771 | 0.774 ± 0.006 | 0.773 ± 0.006 |
| Swin-Tiny | 0.758 | 0.761 | 0.769 | 0.763 ± 0.006 | 0.761 ± 0.003 |

**Table 4 – Are the differences significant? (composite score)**

| Comparison | Mean difference | Bootstrap 95% CI (test tiles) | Paired t-test over seeds, 30 ep. | Same test, 20 ep. |
| :-- | :-: | :-: | :-: | :-: |
| ConvNeXt-Tiny − Swin-Tiny | +0.012 | [+0.004, +0.020] | p = 0.16 | p = 0.06 |
| ConvNeXt-Tiny − ResNet-50 | +0.059 | [+0.045, +0.074] | p = 0.10 | p = 0.012 |
| Swin-Tiny − ResNet-50 | +0.047 | [+0.034, +0.061] | p = 0.14 | p = 0.012 |

How to read Tables 3 and 4:

- **The ranking is stable.** Both modern encoders beat ResNet-50 on every seed, in both training rounds: 12 out of 12 paired comparisons. The margins range from +0.02 to +0.10.
- **The ConvNeXt-Tiny vs Swin-Tiny gap is small.** It is consistent in direction (6 of 6 seeds) and holds up against test-set variation. With three seeds, however, it is not significant against seed-to-seed variation. The fair summary is "slightly ahead", not "clearly better".
- **One weak ResNet-50 run widens its spread at 30 epochs.** Seed 42 scored 0.672 on test and 0.674 on validation, against 0.715 for the same seed at 20 epochs; its major-damage F1 was 0.54 against about 0.69 for the other seeds. Training was otherwise normal. This run is why the seed-level tests at 30 epochs do not reach p < 0.05, while at 20 epochs both ResNet gaps do (p = 0.012). This suggests ResNet-50 is the most sensitive of the three to the seed and the training schedule.
- **Training longer than 20 epochs changes nothing.** The means move by 0.003 at most. The **preliminary benchmark** (tier1 only, internal split) gave the same order: ConvNeXt-Tiny 0.767, Swin-Tiny 0.762, ResNet-50 0.704.

### 3.2 Minor damage

**Table 5 – Where ground-truth minor-damage pixels end up (share of those pixels, mean over seeds)**

| Encoder | → background | → no damage | → **minor** | → major | → destroyed |
| :-- | :-: | :-: | :-: | :-: | :-: |
| ResNet-50 | 17.0% | 26.1% | **41.0%** | 15.4% | 0.5% |
| ConvNeXt-Tiny | 15.1% | 23.4% | **51.3%** | 9.9% | 0.3% |
| Swin-Tiny | 15.5% | 20.4% | **49.9%** | 13.8% | 0.3% |

Even the best model labels only about half of the minor-damage pixels correctly. Most errors go *downwards*: to no damage (20–26%) or to background (15–17%). Errors upwards to major damage are less common (10–15%).

Minor damage also depends strongly on the event. In the test split it scores close to zero for every encoder on the Mexico earthquake (≤ 0.01), Midwest flooding (≤ 0.05), the SoCal fire (≤ 0.03) and the Santa Rosa wildfire (≤ 0.05). It reaches 0.70–0.78 on Hurricane Matthew.

### 3.3 Inference efficiency

**Table 6 – Cost and speed per 1024 × 1024 pre/post pair (batch 1, fp32, median)**

| Encoder | MACs | B200 MIG (GPU) | Apple M4 GPU (MPS) | Apple M4 CPU (10 cores) | M4 GPU memory* |
| :-- | :-: | :-: | :-: | :-: | :-: |
| ResNet-50 | 547 G | **46 ms** (21.9 pairs/s) | **0.61 s** | **2.5 s** | 2.3 GB |
| ConvNeXt-Tiny | 552 G | 118 ms (8.5 pairs/s) | 0.85 s | 7.5 s | 2.2 GB |
| Swin-Tiny | 563 G | 139 ms (7.2 pairs/s) | 0.78 s | 2.7 s | 3.3 GB |

\* Memory allocated by the Metal driver after inference: an approximate upper bound, not a precise peak.

- **Compute is almost equal.** All three models need about 550 GMACs. The two encoder passes account for only about 35% of that; the shared decoder, running at stride 4, accounts for the rest.
- **Speed differs anyway.** The differences come from how efficiently each encoder's operations run on the hardware. ResNet-50's standard convolutions are the fastest everywhere. ConvNeXt-Tiny's 7 × 7 depthwise convolutions run particularly slowly on the CPU (7.5 s).
- **Every model is usable offline.** All three can process a full tile on a laptop CPU in under 8 seconds. For time-critical batch processing, ResNet-50 is 2.6–3× faster on the B200 GPU at a cost of about 0.05 composite.

### 3.4 Spatial attribution

**Table 7 – Seg-Grad-CAM energy inside building footprints (541 test tiles, mean over seeds; footprints cover 9.8% of the image)**

| Encoder | Head layer | Fusion, stride 16 | Fusion, stride 32 | Head: ratio to chance (median) | Head: correlation with localisation precision (ρ) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| ResNet-50 | 58.0% | 30.4% | 14.4% | 9.7× | +0.28 |
| ConvNeXt-Tiny | 64.4% | 43.6% | 16.6% | 11.0× | +0.35 |
| Swin-Tiny | 59.4% | 29.4% | 10.3% | 10.1× | +0.27 |

- **At the head layer, attribution concentrates on buildings.** All three encoders put most of the attribution inside footprints, about 10× what chance would give. ConvNeXt-Tiny concentrates it most.
- **Deeper layers lose this.** At stride 32 the share falls to 1.1–1.7× chance.
- **The measure mostly tracks building detection.** At the head layer, EBPG correlates weakly with localisation precision (ρ ≈ 0.3). This means it mainly shows *where the model finds buildings*, not *why it assigns a damage class*.

EBPG measures where the attribution lands, not whether the model actually depends on those pixels. We therefore make no claims about the models' reasoning.

## 4. Answer to the research question

1. **Predictive performance.** The modern encoders, ConvNeXt-Tiny and Swin-Tiny, beat the classic ResNet-50 by about 0.05 composite. Almost all of the gain comes from minor and major damage. ConvNeXt-Tiny and Swin-Tiny are close, with ConvNeXt-Tiny slightly but consistently ahead. A *modern convolutional* encoder therefore matches or beats the transformer here. As the plan anticipated, the useful contrast is classic vs modern design, not convolution vs attention.
2. **Inference efficiency.** In operations the three are almost equal, because the shared decoder dominates. In speed they are not: ResNet-50 is the fastest everywhere, and ConvNeXt-Tiny is the slowest on a CPU. The choice is a trade-off between about 0.05 composite and a 2.6–3× speed-up on the B200 GPU.
3. **Spatial attribution.** At the shallow layer, Seg-Grad-CAM concentrates on buildings for all three encoders, at about 10× chance. It does not separate them meaningfully, and it explains building detection rather than damage grading.

## 5. Limitations

- **Seen disasters only.** All test disasters also appear in training, so these results do not measure transfer to new events. A held-out-event split is the main remaining experiment.
- **Three seeds.** That is enough to show consistent direction, but not to call the ConvNeXt-Tiny vs Swin-Tiny gap significant. The single ResNet-50 outlier also shows how much one run can move a three-seed mean.
- **Pixel-level scoring.** We score pixels with our own implementation of the xView2 formula, so the numbers are not directly comparable with leaderboard results from the official script. We do not report building-level (per-polygon) scores.
- **Pretraining is not identical** across encoders (Section 2.2).
- **Latency depends on the hardware and software tested.** The figures come from one GPU slice and one laptop (PyTorch 2.15 on the laptop). We used no compilation, quantisation or batching.
- **Attribution is a diagnostic.** We ran no faithfulness test, such as deleting or inserting the highest-attributed pixels.

## 6. Corrections to our pilot report

The full runs changed several statements from our pilot email, which used ResNet-50 trained on 400 pairs for 5 epochs:

| Pilot statement | Corrected by the full benchmark |
| :-- | :-- |
| Minor-damage F1 is 0.000 | 0.46–0.56 after full training. It is near zero only for certain events (Section 3.2). |
| Minor damage is consistently classified as major | Most errors go to *no damage* and background. Only 10–15% go to major (Table 5). |
| EBPG "confirms" attribution is locked onto structures | True only at the head layer. Even there it reflects building localisation, not damage reasoning (Section 3.4). |
| 1024² inference takes ~1.99 s on CPU | 2.5 s for the final ResNet-50 model; 2.7–7.5 s across the three encoders. |
| Backbones of ~25–28 M parameters | Correct for the encoders (23.5–27.8 M). The full models are 36–40 M because of the shared decoder. |

## 7. Next steps

1. **Held-out-event generalisation:** train on some events and test on unseen ones, as planned "if time and compute allow".
2. **Minor damage:** test one targeted change, an ordinal loss or oversampling of minor-damage examples, and evaluate it on minor-damage F1 and per-event results.
3. **Dashboard:** keep it at its current scope (model selection, overlays, per-class areas, Grad-CAM, latency) as the software deliverable.

---

### Appendix – Individual runs (30 epochs)

| Encoder | Seed | Best epoch (val) | Validation composite | Test composite | Test minor F1 |
| :-- | :-: | :-: | :-: | :-: | :-: |
| ResNet-50 | 42 | 20 | 0.674 | 0.672 | 0.402 |
| ResNet-50 | 43 | 25 | 0.751 | 0.740 | 0.492 |
| ResNet-50 | 44 | 25 | 0.749 | 0.735 | 0.486 |
| ConvNeXt-Tiny | 42 | 30 | 0.773 | 0.771 | 0.549 |
| ConvNeXt-Tiny | 43 | 20 | 0.782 | 0.781 | 0.577 |
| ConvNeXt-Tiny | 44 | 20 | 0.780 | 0.771 | 0.555 |
| Swin-Tiny | 42 | 30 | 0.774 | 0.758 | 0.515 |
| Swin-Tiny | 43 | 30 | 0.775 | 0.761 | 0.526 |
| Swin-Tiny | 44 | 30 | 0.783 | 0.769 | 0.549 |

Code, checkpoints, per-run evaluation files and training histories are kept with the project repository (`ucloud_xbd_benchmark/`, models in `xbd_models_e30/`).
