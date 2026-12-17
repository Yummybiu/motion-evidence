"""Temporal pose adaptor and controlled interventions for paired video QA.

The tokenizer owns the placeholder ID. Resolve it from the tokenizer actually
used by the language model, and reserve eight slots in one prompt.
"""
from contextlib import contextmanager

import torch
from torch import nn

SLOTS = 8
JOINTS = 12
CHANNELS = JOINTS * 6 + 2


def _joints(features):
    if features.ndim != 2 or features.shape[1] != CHANNELS or len(features) == 0:
        raise ValueError("Expected [T, 74] pose features")
    return features[:, :72].view(len(features), JOINTS, 6)


def _velocity(features):
    joints = _joints(features)
    joints[..., 2:4] = 0
    dt = features[1:, 73].clamp_min(1e-4)
    diff = joints[1:, :, :2] - joints[:-1, :, :2]
    valid = joints[1:, :, 5] * joints[:-1, :, 5]
    joints[1:, :, 2:4] = (diff / dt[:, None, None]).clamp(-4, 4) * valid[..., None]
    return features


def encode_tracks(xy, confidence, visible, times, image_side=384):
    """Build the pilot's 74 channels from 12 body joints on a padded square.

    Inputs are torch tensors. xy is [T,12,2] in pixels, confidence and
    visible are [T,12]. times contains clip-relative seconds from frame PTS.
    Supply COCO joints 5 through 16 in order, with no face keypoints.
    """
    if xy.ndim != 3 or xy.shape[1:] != (JOINTS, 2) or not len(xy):
        raise ValueError("Expected [T, 12, 2] body coordinates")
    if confidence.shape != xy.shape[:2] or visible.shape != xy.shape[:2]:
        raise ValueError("Confidence and visibility must match the body tracks")
    if visible.dtype != torch.bool or image_side <= 0:
        raise ValueError("Use a boolean visibility mask and positive image side")
    t = times.to(device=xy.device, dtype=torch.float32)
    if t.shape != (len(xy),) or not t.isfinite().all() or t[0] < 0 or (t.diff() <= 0).any():
        raise ValueError("Use strictly increasing clip-relative times")
    out = xy.new_zeros((len(xy), CHANNELS), dtype=torch.float32)
    j = _joints(out)
    j[..., :2] = (xy.float() / image_side).clamp(-1, 2).masked_fill(~visible[..., None], 0)
    j[..., 4] = confidence.clamp(0, 1).masked_fill(~visible, 0)
    j[..., 5] = visible
    out[:, 72] = t / 8
    out[1:, 73] = t.diff()
    if not out.isfinite().all():
        raise ValueError("Non-finite visible pose")
    return _velocity(out)


def intervene(features, condition, donor=None):
    """Preserve the recipient clock. Recompute velocities after changing a track."""
    out = features.clone()
    j = _joints(out)
    if condition == "real":
        return out
    if condition == "reversed":
        out[:, :72] = features[:, :72].flip(0)
    elif condition == "swapped":
        if donor is None:
            raise ValueError("A swap needs another clip")
        _joints(donor)
        idx = torch.linspace(0, len(donor) - 1, len(features), device=donor.device)
        out[:, :72] = donor[idx.round().long(), :72]
    elif condition == "static":
        mask = j[..., 5].clone()
        count = mask.sum(0).clamp_min(1)
        j[..., :2] = (j[..., :2] * mask[..., None]).sum(0) / count[:, None]
        j[..., 4] = (j[..., 4] * mask).sum(0) / count
        j[..., 5] = mask.any(0)
    else:
        raise ValueError("Use real, reversed, swapped or static before projection")
    return _velocity(out)


class MotionEncoder(nn.Module):
    """Project [batch, T, 74] into eight vectors per video."""
    def __init__(self, hidden_size=2048):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(CHANNELS, 128, 3, padding=1), nn.GELU(),
            nn.Conv1d(128, 128, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool1d(SLOTS),
        )
        self.project = nn.Linear(128, hidden_size)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, features):
        return self.project(self.temporal(features.transpose(1, 2)).transpose(1, 2))


@contextmanager
def motion_slots(embedding, token_id, vectors):
    """Replace only pose placeholders during prefill of a single-video prompt.

    vectors is [8, hidden_size]. Use zeros or a training-only mean here for
    token-level controls. The hook is removed even if the model call fails.
    """
    if vectors.ndim != 2 or vectors.shape[0] != SLOTS:
        raise ValueError("Supply eight motion vectors")
    calls = []

    def replace(module, args, output):
        ids = args[0]
        if ids.ndim != 2 or ids.shape[1] <= 1:
            return output
        selected = ids == token_id
        if not selected.any():
            return output
        if ids.shape[0] != 1 or selected.sum().item() != SLOTS:
            raise ValueError("Expected a single prompt with eight placeholders")
        if output.shape[-1] != vectors.shape[-1]:
            raise ValueError("Projection width does not match the embedding")
        result = output.clone()
        result[selected] = vectors.to(output)
        calls.append(True)
        return result

    handle = embedding.register_forward_hook(replace)
    try:
        yield
        if not calls:
            raise RuntimeError("Prompt never used the motion placeholders")
    finally:
        handle.remove()
