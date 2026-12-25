"""
Approximate wound-related footprint from Grad-CAM saliency on the analysis frame.

This is not clinical segmentation: it reports the extent of high model attention
on the same resized image used for classification (typically 224×224).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def estimate_wound_area_from_gradcam(heatmap: np.ndarray) -> Dict[str, Any]:
    """
    Binarize normalized Grad-CAM (values in ~[0, 1]) with an adaptive threshold.

    Returns percent of frame covered, pixel counts, and frame dimensions.
    """
    if heatmap is None or getattr(heatmap, "size", 0) == 0:
        return {
            "percent": 0.0,
            "pixels": 0,
            "total_pixels": 0,
            "threshold": 0.0,
            "frame_height": 0,
            "frame_width": 0,
        }

    h, w = int(heatmap.shape[0]), int(heatmap.shape[1])
    total = h * w
    flat = heatmap.astype(np.float64).ravel()
    mx = float(np.max(flat))
    if mx <= 1e-8:
        return {
            "percent": 0.0,
            "pixels": 0,
            "total_pixels": total,
            "threshold": 0.0,
            "frame_height": h,
            "frame_width": w,
        }

    mean = float(np.mean(flat))
    std = float(np.std(flat))
    t1 = mean + 0.5 * std
    t2 = 0.35 * mx
    thresh = float(np.clip(max(t1, t2, 0.12 * mx), 0.1, 0.85))
    mask = heatmap >= thresh
    pixels = int(np.count_nonzero(mask))
    pct = 100.0 * pixels / total if total else 0.0

    return {
        "percent": round(pct, 2),
        "pixels": pixels,
        "total_pixels": total,
        "threshold": round(thresh, 4),
        "frame_height": h,
        "frame_width": w,
    }
