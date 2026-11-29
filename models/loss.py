"""
models/loss.py
--------------
Single Responsibility: compute how wrong the model's predictions are.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Matches the clamp used in models/decode.py so the box the loss
# optimises is the same box that gets decoded at inference time.
_TW_CLAMP = 4.0


def _focal_bce_sum(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float,
    gamma: float,
) -> torch.Tensor:
    """
    Focal Loss, summed over elements:
    FL = alpha_t * (1 - p_t)^gamma * BCE. Confidently-correct cells
    (p_t near 1) contribute almost nothing, so the gradient budget is
    spent on the hard, near-boundary examples instead of being averaged
    away over thousands of easy background cells.
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return (alpha_t * (1.0 - p_t).pow(gamma) * bce).sum()


class DetectionLoss(nn.Module):
    """
    Combined confidence + coordinate regression loss.

    Each term is normalised by the NUMBER OF CELLS IT APPLIES TO (the
    count of True entries in obj_mask / noobj_mask), not just by batch
    size. This matters because the number of background (noobj) cells
    scales with grid_size^2 -- at 624px (78x78 grid) there are ~2.25x
    more background cells than at 416px (52x52 grid), while the number
    of object cells stays roughly constant (it's just the number of
    deer in the image). Dividing only by batch size let the noobj loss
    term grow with resolution, making "suppress confidence everywhere"
    an increasingly cheap way to minimise loss as image_size went up --
    this is what caused recall to collapse when image_size was raised
    from 416 to 624 (61% recall -> 15% recall on otherwise-similar
    runs). Normalising by count instead makes each term a true average
    that doesn't depend on grid resolution.

    Args:
        lambda_coord (float): Weight for bounding-box coordinate loss (default 5.0).
        lambda_noobj (float): Weight applied to negative-cell confidence loss (default 0.5).
        use_focal_loss (bool): Replace plain BCE on confidence with Focal Loss. Addresses the
            non-bimodal confidence histogram: with plain BCE the many easy
            background cells dominate the confidence gradient, so the model
            never learns a sharp deer/background decision boundary.
        focal_alpha (float): Focal Loss class-balance weight for POSITIVE cells (negatives
            get 1 - alpha). 0.25 is the common default. lambda_noobj is
            still applied on top, keeping the "missed fawn costs more than
            a false alarm" asymmetry configurable independently.
        focal_gamma (float): Focal Loss focusing exponent. 0 reduces to (alpha-weighted)
            BCE; 2.0 is the common default.
        use_giou_loss (bool): Replace smooth L1 on (tx, ty, tw, th) with a GIoU loss between
            the decoded predicted and target boxes -- a regression target
            aligned with the evaluation metric. Requires `anchors`.
        anchors (torch.Tensor, optional): Anchor priors of shape (A, 2) (normalised w, h), needed to decode boxes for the
            GIoU loss. Ignored when use_giou_loss is False.
        xy_extended (bool): Decode predicted xy offsets as 2*sigmoid - 0.5 instead of plain
            sigmoid. Must be True when targets were built with
            neighbour-cell assignment (offsets outside [0, 1]); must match
            DeerDetector's extended_offsets flag.
    """

    def __init__(
        self,
        lambda_coord: float = 5.0,
        lambda_noobj: float = 0.5,
        use_focal_loss: bool = False,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        use_giou_loss: bool = False,
        anchors: torch.Tensor = None,
        xy_extended: bool = False,
    ):
        super().__init__()
        if use_giou_loss and anchors is None:
            raise ValueError("use_giou_loss=True requires the `anchors` tensor "
                             "to decode boxes (pass DEFAULT_ANCHORS).")
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        self.use_focal_loss = use_focal_loss
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.use_giou_loss = use_giou_loss
        self.xy_extended = xy_extended
        if anchors is not None:
            self.register_buffer("anchors", anchors.clone())
        else:
            self.anchors = None

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        obj_mask: torch.Tensor,
        noobj_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """Compute the weighted detection loss for one batch.

        Args:
            predictions (torch.Tensor): Raw model output of shape (B, A, G, G, 5).
            targets (torch.Tensor): Targets of the same shape from the target builder.
            obj_mask (torch.Tensor): Boolean (B, A, G, G), True where a deer is assigned.
            noobj_mask (torch.Tensor): Boolean (B, A, G, G), True for background cells.

        Returns:
            tuple: The total loss (lambda_coord * coord + obj + lambda_noobj *
            noobj, each averaged over the cells it applies to) and a dict of
            the three components as floats, for logging.
        """
        pred_conf = predictions[..., 4]
        tgt_conf = targets[..., 4]

        # Counts of cells each term actually applies to. Clamped to at
        # least 1 to avoid division by zero on an all-background batch
        # (no object cells at all -- coord_loss/obj_loss would be 0/0
        # without this guard).
        n_obj   = max(int(obj_mask.sum().item()), 1)
        n_noobj = max(int(noobj_mask.sum().item()), 1)

        if self.use_giou_loss:
            coord_loss = self._giou_coord_loss(predictions, targets, obj_mask) / n_obj
        else:
            pred_xy = torch.sigmoid(predictions[..., 0:2])
            if self.xy_extended:
                pred_xy = pred_xy * 2.0 - 0.5
            pred_wh = predictions[..., 2:4]
            coord_loss = (
                F.smooth_l1_loss(pred_xy[obj_mask], targets[..., 0:2][obj_mask], reduction="sum")
                + F.smooth_l1_loss(pred_wh[obj_mask], targets[..., 2:4][obj_mask], reduction="sum")
            ) / n_obj

        if self.use_focal_loss:
            obj_loss = _focal_bce_sum(
                pred_conf[obj_mask], tgt_conf[obj_mask],
                self.focal_alpha, self.focal_gamma,
            ) / n_obj
            noobj_loss = _focal_bce_sum(
                pred_conf[noobj_mask], tgt_conf[noobj_mask],
                self.focal_alpha, self.focal_gamma,
            ) / n_noobj
        else:
            obj_loss = F.binary_cross_entropy_with_logits(
                pred_conf[obj_mask], tgt_conf[obj_mask], reduction="sum"
            ) / n_obj
            noobj_loss = F.binary_cross_entropy_with_logits(
                pred_conf[noobj_mask], tgt_conf[noobj_mask], reduction="sum"
            ) / n_noobj

        total_loss = (
            self.lambda_coord * coord_loss
            + obj_loss
            + self.lambda_noobj * noobj_loss
        )

        components = {
            "coord_loss": coord_loss.item(),
            "obj_loss":   obj_loss.item(),
            "noobj_loss": noobj_loss.item(),
        }

        return total_loss, components

    def _giou_coord_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        obj_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Sum of (1 - GIoU) over object cells (caller divides by n_obj).

        Predicted and target boxes for a given cell/anchor share that
        cell's origin, so both are decoded in CELL units: centres in
        [0, 1] within the cell, sizes as normalised w/h times the grid
        size G. The shared (gx, gy) offset cancels out of the geometry.
        """
        if int(obj_mask.sum().item()) == 0:
            return predictions.sum() * 0.0  # keeps the graph, contributes nothing

        G = predictions.shape[3]
        A = self.anchors.shape[0]
        anchors = self.anchors.to(predictions.device)
        anchor_wh = anchors.view(1, A, 1, 1, 2).expand(*obj_mask.shape, 2)[obj_mask]

        p = predictions[obj_mask]
        t = targets[obj_mask]

        pred_cx = torch.sigmoid(p[:, 0])
        pred_cy = torch.sigmoid(p[:, 1])
        if self.xy_extended:
            pred_cx = pred_cx * 2.0 - 0.5
            pred_cy = pred_cy * 2.0 - 0.5
        pred_w = torch.exp(torch.clamp(p[:, 2], -_TW_CLAMP, _TW_CLAMP)) * anchor_wh[:, 0] * G
        pred_h = torch.exp(torch.clamp(p[:, 3], -_TW_CLAMP, _TW_CLAMP)) * anchor_wh[:, 1] * G

        tgt_cx, tgt_cy = t[:, 0], t[:, 1]
        tgt_w = torch.exp(t[:, 2]) * anchor_wh[:, 0] * G
        tgt_h = torch.exp(t[:, 3]) * anchor_wh[:, 1] * G

        giou = _giou_cxcywh(
            pred_cx, pred_cy, pred_w, pred_h,
            tgt_cx, tgt_cy, tgt_w, tgt_h,
        )
        return (1.0 - giou).sum()


def _giou_cxcywh(cx1, cy1, w1, h1, cx2, cy2, w2, h2) -> torch.Tensor:
    """Elementwise Generalised IoU between two sets of (cx, cy, w, h) boxes."""
    eps = 1e-7

    x1_min, x1_max = cx1 - w1 / 2, cx1 + w1 / 2
    y1_min, y1_max = cy1 - h1 / 2, cy1 + h1 / 2
    x2_min, x2_max = cx2 - w2 / 2, cx2 + w2 / 2
    y2_min, y2_max = cy2 - h2 / 2, cy2 + h2 / 2

    inter_w = (torch.minimum(x1_max, x2_max) - torch.maximum(x1_min, x2_min)).clamp(min=0)
    inter_h = (torch.minimum(y1_max, y2_max) - torch.maximum(y1_min, y2_min)).clamp(min=0)
    inter = inter_w * inter_h
    union = w1 * h1 + w2 * h2 - inter
    iou = inter / (union + eps)

    # Smallest enclosing box -- the GIoU penalty pulls non-overlapping
    # boxes together, giving a useful gradient even at IoU = 0 (common
    # for sub-cell-size deer boxes early in training).
    enclose_w = torch.maximum(x1_max, x2_max) - torch.minimum(x1_min, x2_min)
    enclose_h = torch.maximum(y1_max, y2_max) - torch.minimum(y1_min, y2_min)
    enclose_area = enclose_w * enclose_h

    return iou - (enclose_area - union) / (enclose_area + eps)
