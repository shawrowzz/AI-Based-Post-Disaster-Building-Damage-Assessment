import torch
import torch.nn as nn
import torch.nn.functional as F


def _valid_mask(targets, num_classes):
    """True where the label is a real class (0..num_classes-1); False for IGNORE_INDEX/artifacts."""
    return (targets >= 0) & (targets < num_classes)


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0, ignore_index=None):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index  # class channel to skip (e.g. 0 = background)

    def forward(self, logits, targets):
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        # Ignored/invalid pixels are removed from both prediction and target (also avoids one_hot CUDA assert)
        valid = _valid_mask(targets, num_classes)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        targets_one_hot = F.one_hot(safe_targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
        valid_f = valid.unsqueeze(1).float()
        probs = probs * valid_f
        targets_one_hot = targets_one_hot * valid_f

        dice_total = 0.0
        classes_counted = 0

        for c in range(num_classes):
            if self.ignore_index is not None and c == self.ignore_index:
                continue

            p = probs[:, c, :, :]
            t = targets_one_hot[:, c, :, :]

            intersection = (p * t).sum()
            union = p.sum() + t.sum()

            dice_c = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_total += (1.0 - dice_c)
            classes_counted += 1

        return dice_total / max(classes_counted, 1)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # Tensor of class weights

    def forward(self, logits, targets):
        valid = _valid_mask(targets, logits.shape[1])
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        ce_loss = F.cross_entropy(logits, safe_targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        valid_f = valid.float()
        if self.alpha is not None:
            w = self.alpha.to(logits.device)[safe_targets] * valid_f
            return (focal_loss * w).sum() / w.sum().clamp_min(1e-8)
        return (focal_loss * valid_f).sum() / valid_f.sum().clamp_min(1.0)


class OrdinalDistanceLoss(nn.Module):
    """
    Ordinal distance penalty loss for damage severity (classes 1..4: no_damage -> destroyed).
    Penalizes predictions proportionally to |y_true - y_pred| on the severity scale.
    """
    def __init__(self, weight=0.5):
        super().__init__()
        self.weight = weight

    def forward(self, logits, targets):
        # Only evaluate on building pixels (classes 1-4)
        building_mask = (targets > 0) & (targets < 5)  # excludes IGNORE_INDEX
        if not building_mask.any():
            return torch.tensor(0.0, device=logits.device)

        probs = F.softmax(logits, dim=1) # [B, 5, H, W]
        damage_probs = probs[:, 1:, :, :] # [B, 4, H, W]
        # Renormalize over building classes
        damage_probs = damage_probs / damage_probs.sum(dim=1, keepdim=True).clamp_min(1e-6)

        # Expected damage level E[Y] where 0=no_damage, 1=minor, 2=major, 3=destroyed
        levels = torch.tensor([0.0, 1.0, 2.0, 3.0], device=logits.device).view(1, 4, 1, 1)
        expected_level = (damage_probs * levels).sum(dim=1) # [B, H, W]

        true_level = (targets - 1).float() # [B, H, W], values 0..3 for buildings
        loss = F.l1_loss(expected_level[building_mask], true_level[building_mask])
        return self.weight * loss


class XBDLoss(nn.Module):
    """
    Standard loss for the Siamese-FPN benchmark:
      Loss = focal_weight * FocalLoss + dice_weight * MultiClassDiceLoss (+ optional ordinal_loss)
    """
    def __init__(self, focal_weight=1.0, dice_weight=1.0, ordinal_weight=0.0,
                 gamma=2.0, class_weights=None, ignore_bg_dice=True):
        super().__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.ordinal_weight = ordinal_weight

        self.focal = FocalLoss(gamma=gamma, alpha=class_weights)
        self.dice = DiceLoss(ignore_index=0 if ignore_bg_dice else None)
        self.ordinal = OrdinalDistanceLoss(weight=ordinal_weight) if ordinal_weight > 0 else None

    def forward(self, logits, targets):
        loss = self.focal_weight * self.focal(logits, targets) + self.dice_weight * self.dice(logits, targets)
        if self.ordinal is not None:
            loss = loss + self.ordinal(logits, targets)
        return loss
