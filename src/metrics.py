import torch
import numpy as np

CLASS_NAMES = ["background", "no_damage", "minor_damage", "major_damage", "destroyed"]

# Label value for invalid/artifact mask pixels (anything outside 0..4). Excluded from loss and metrics.
IGNORE_INDEX = 255

class XBDMetrics:
    """
    Standardized pixel-level metrics following the official xView2 scoring rules:
      - Localization F1: buildings (classes 1-4) vs background (class 0) over all image pixels.
      - Damage F1: computed per class (1-4) ONLY on ground-truth building pixels.
      - Harmonic Damage Score: harmonic mean of the four damage class F1 scores.
      - Composite Score: 0.3 * Localization F1 + 0.7 * Harmonic Damage F1.
    """
    def __init__(self, num_classes=5):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        # Rows = Ground Truth, Columns = Prediction
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, preds, targets):
        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()

        p = preds.flatten().astype(np.int64)
        t = targets.flatten().astype(np.int64)
        valid = (t >= 0) & (t < self.num_classes) & (p >= 0) & (p < self.num_classes)
        hist = np.bincount(self.num_classes * t[valid] + p[valid], minlength=self.num_classes ** 2)
        self.confusion_matrix += hist.reshape(self.num_classes, self.num_classes)

    @staticmethod
    def _f1(tp, fp, fn):
        denom = 2 * tp + fp + fn
        return float(2 * tp / denom) if denom > 0 else 0.0

    def compute(self):
        cm = self.confusion_matrix

        # 1. Localization F1: any building class vs background across all pixels
        tp_loc = cm[1:, 1:].sum()
        fp_loc = cm[0, 1:].sum()
        fn_loc = cm[1:, 0].sum()
        f1_loc = self._f1(tp_loc, fp_loc, fn_loc)

        # 2. Damage F1: evaluated exclusively on building ground-truth pixels (rows 1..4)
        per_class_f1 = {}
        support = {}
        for c in range(1, self.num_classes):
            tp = cm[c, c]
            fp = cm[1:, c].sum() - tp  # predicted c on building pixels of a different true class
            fn = cm[c, :].sum() - tp   # true c predicted as something else (including background)
            per_class_f1[CLASS_NAMES[c]] = self._f1(tp, fp, fn)
            support[CLASS_NAMES[c]] = int(cm[c, :].sum())

        f1_values = list(per_class_f1.values())

        # Harmonic mean across the 4 damage categories (xView2 standard)
        # If any class F1 is 0, harmonic mean strictly approaches 0.
        f1_damage_harmonic = len(f1_values) / sum(1.0 / (f + 1e-6) for f in f1_values)
        f1_damage_macro = float(np.mean(f1_values))
        composite = 0.3 * f1_loc + 0.7 * f1_damage_harmonic

        return {
            "f1_localization": float(f1_loc),
            "f1_damage_harmonic": float(f1_damage_harmonic),
            "f1_damage_macro_mean": float(f1_damage_macro),
            "xview2_style_composite": float(composite),
            "per_class_f1": per_class_f1,
            "gt_pixel_support": support,
            "confusion_matrix": cm.tolist()
        }


def compute_ebpg(attribution_map, building_mask):
    """
    Energy-Based Pointing Game (EBPG):
    Calculates the proportion of non-negative attribution energy that lands inside building footprints.
    Score = sum(attribution * building_mask) / sum(attribution).
    """
    if isinstance(attribution_map, torch.Tensor):
        attribution_map = attribution_map.detach().cpu().numpy()
    if isinstance(building_mask, torch.Tensor):
        building_mask = building_mask.detach().cpu().numpy()

    attribution_map = np.clip(attribution_map, 0, None)
    total_energy = attribution_map.sum() + 1e-12
    inside_energy = (attribution_map * (building_mask > 0)).sum()
    return float(inside_energy / total_energy)
