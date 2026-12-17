"""Separate the starting position from the motion predicted by a 2D forecaster."""
import numpy as np


def anchor(forecast, model_now, observed_now, visible):
    """Move visible joints to their measured origin and preserve predicted motion.

    forecast: [people, future_steps, joints, 2], in source-image pixels.
    model_now: [people, joints, 2], a query at the final history timestamp.
    observed_now: same layout. Unseen joints can contain NaNs.
    visible: [people, joints], True only for a fresh measurement at that time.

    The time-zero query and every future query must use the same history.
    This function has no access to future observations.
    """
    future = np.asarray(forecast, dtype=np.float64)
    now = np.asarray(model_now, dtype=np.float64)
    measured = np.asarray(observed_now, dtype=np.float64)
    valid = np.asarray(visible)
    if future.ndim != 4 or future.shape[-1] != 2 or future.shape[1] == 0:
        raise ValueError("Expected [people, steps, joints, 2] with at least one step")
    shape = (future.shape[0], future.shape[2], 2)
    if now.shape != shape or measured.shape != shape or valid.shape != shape[:2]:
        raise ValueError("Origin, measurement and visibility must match the forecast")
    if valid.dtype != np.bool_:
        raise TypeError("Use a boolean mask, not a confidence score")
    if not np.isfinite(measured[valid]).all() or not np.isfinite(now[valid]).all():
        raise ValueError("A visible joint needs two finite origins")
    shift = np.zeros_like(now)
    shift[valid] = measured[valid] - now[valid]
    return future + shift[:, None, :, :]


def point_errors(predictions, truth, visible_now, visible_at_target):
    """Return matched Euclidean errors [valid points, methods] for one horizon.

    predictions has shape [people, joints, methods, 2]. Reject a missing
    prediction on a scorable joint instead of silently changing one denominator.
    """
    pred, target = np.asarray(predictions, float), np.asarray(truth, float)
    if target.ndim != 3 or target.shape[-1] != 2:
        raise ValueError("Expected [people, joints, 2] targets")
    if pred.ndim != 4 or pred.shape[:2] != target.shape[:2] or pred.shape[-1] != 2:
        raise ValueError("Predictions and targets must refer to the same joints")
    masks = [np.asarray(x) for x in (visible_now, visible_at_target)]
    if any(m.dtype != np.bool_ or m.shape != target.shape[:2] for m in masks):
        raise ValueError("Both visibility masks must be boolean [people, joints]")
    keep = masks[0] & masks[1]
    errors = np.linalg.norm(pred[keep] - target[keep][:, None, :], axis=-1)
    if not np.isfinite(errors).all():
        raise ValueError("Non-finite coordinates in the matched scoring set")
    return errors
