"""Motion features from frame differencing within a burst.

For each frame (letterboxed cache image, padding excluded):

1. greyscale + Gaussian blur (suppresses sensor noise and JPEG artefacts);
2. global-brightness normalisation: every frame is scaled so its mean content brightness is
   ``target_mean`` (gain capped at ``max_gain``). This removes flash / auto-exposure / cloud
   changes between frames *and* puts dark IR-night frames on the same contrast scale as day
   frames, so one ``diff_threshold`` works for both; then the absolute difference with each
   neighbouring frame in the same burst (previous / next by ``frame_num``);
3. **three-frame differencing:** with two neighbours keep the pixel-wise *minimum* of the two
   differences, so an object that is only in a neighbour (its "ghost") is suppressed and only
   what is in *this* frame remains; frames with one neighbour use that difference;
4. threshold + morphological opening (removes isolated noisy pixels), ignoring the top and
   bottom strips of the content where the camera overlays its timestamp / frame counter / logo
   (they change between frames of every burst);
5. features: ``changed_frac`` (share of content pixels changed) and ``largest_blob_frac``
   (largest connected component, as a share of content pixels).

Frames in single-frame bursts have no neighbour: ``has_motion = 0`` and both features 0
(not a fake motion score); the fusion model sees the indicator.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

FEATURES = ("changed_frac", "largest_blob_frac", "mean_diff")


@dataclass(frozen=True)
class MotionParams:
    """Fixed before looking at validation results (see configs/motion.yaml)."""

    blur_sigma: float = 1.5  # Gaussian sigma in pixels at the cache size
    diff_threshold: float = 20.0  # grey levels after normalising the mean to target_mean
    open_kernel: int = 3  # square opening kernel (pixels); 0/1 = no opening
    target_mean: float = 128.0  # content mean brightness after normalisation
    max_gain: float = 4.0  # cap on the normalisation gain (near-black frames: noise)
    min_brightness: float = 1.0  # below this mean brightness no rescaling is done
    exclude_top: float = 0.0  # share of content height ignored at the top (overlay strip)
    exclude_bottom: float = 0.0  # share of content height ignored at the bottom

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MotionParams:
        return cls(**{k: d[k] for k in asdict(cls()) if k in d})


def preprocess(rgb: np.ndarray, sigma: float) -> np.ndarray:
    """``(H, W, 3)`` uint8 RGB -> blurred float32 greyscale."""
    import cv2

    grey = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.GaussianBlur(grey, (0, 0), sigma) if sigma > 0 else grey


def scale_to(grey: np.ndarray, mask: np.ndarray, mean: float, p: MotionParams) -> np.ndarray:
    """Scale ``grey`` so its mean inside ``mask`` is ``mean`` (unchanged if nearly black)."""
    m = float(grey[mask].mean())
    return grey if m < p.min_brightness else grey * (mean / m)


def normalise(grey: np.ndarray, mask: np.ndarray, p: MotionParams) -> np.ndarray:
    """Scale ``grey`` towards mean ``p.target_mean`` with gain at most ``p.max_gain``."""
    m = float(grey[mask].mean())
    if m < p.min_brightness:
        return grey
    return grey * min(p.target_mean / m, p.max_gain)


def difference_map(
    frame: np.ndarray, neighbours: Sequence[np.ndarray], mask: np.ndarray, p: MotionParams
) -> np.ndarray:
    """Brightness-normalised absolute difference (min over neighbours); 0 outside ``mask``."""
    if not neighbours:
        raise ValueError("difference_map needs at least one neighbour")
    f = normalise(frame, mask, p)  # frame -> target brightness (gain capped)
    ref = float(f[mask].mean())
    diffs = [np.abs(f - scale_to(n, mask, ref, p)) for n in neighbours]  # neighbours matched
    d = np.minimum.reduce(diffs) if len(diffs) > 1 else diffs[0]
    return np.where(mask, d, 0.0).astype(np.float32)


def motion_mask(diff: np.ndarray, mask: np.ndarray, p: MotionParams) -> np.ndarray:
    """Binary changed-pixel mask: threshold then opening, restricted to ``mask``."""
    import cv2

    binary = ((diff > p.diff_threshold) & mask).astype(np.uint8)
    if p.open_kernel > 1:
        k = np.ones((p.open_kernel, p.open_kernel), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    return binary.astype(bool)


def mask_features(changed: np.ndarray, diff: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """``changed_frac``, ``largest_blob_frac`` (shares of content pixels) and ``mean_diff``."""
    import cv2

    area = int(mask.sum())
    n, _, stats, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8), connectivity=8)
    largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    return {
        "changed_frac": float(changed.sum()) / area,
        "largest_blob_frac": largest / area,
        "mean_diff": float(diff[mask].mean()),
    }


def content_mask(
    shape: tuple[int, int],
    box: tuple[int, int, int, int],
    exclude_top: float = 0.0,
    exclude_bottom: float = 0.0,
) -> np.ndarray:
    """Boolean ``shape`` mask, True inside ``box = (left, top, right, bottom)`` minus the top
    / bottom ``exclude_*`` shares of the box height (camera overlay strips)."""
    m = np.zeros(shape, bool)
    left, top, right, bottom = box
    h = bottom - top
    m[top + round(h * exclude_top) : bottom - round(h * exclude_bottom), left:right] = True
    if not m.any():
        raise ValueError("content mask is empty")
    return m


def burst_features(
    frames: Sequence[np.ndarray], box: tuple[int, int, int, int], p: MotionParams
) -> list[dict[str, float]]:
    """Features for every frame of one burst (``frames`` ordered by ``frame_num``).

    All frames must share the letterbox ``box`` (same camera / image size).
    """
    grey = [preprocess(f, p.blur_sigma) for f in frames]
    mask = content_mask(grey[0].shape, box, p.exclude_top, p.exclude_bottom)
    out = []
    for i, g in enumerate(grey):
        nbrs = [grey[j] for j in (i - 1, i + 1) if 0 <= j < len(grey)]
        if not nbrs:
            out.append({"has_motion": 0, "n_neighbours": 0, **dict.fromkeys(FEATURES, 0.0)})
            continue
        d = difference_map(g, nbrs, mask, p)
        feats = mask_features(motion_mask(d, mask, p), d, mask)
        out.append({"has_motion": 1, "n_neighbours": len(nbrs), **feats})
    return out
