import hashlib
from typing import Dict, List, Optional, Tuple

import numpy as np


def frame_key(frame: np.ndarray) -> Optional[str]:
    if frame is None or not hasattr(frame, "tobytes"):
        return None
    try:
        return hashlib.blake2b(np.ascontiguousarray(frame).tobytes(), digest_size=16).hexdigest()
    except Exception:
        return None
QUARTERS = ("top_left", "top_right", "bottom_left", "bottom_right")


def cell_key(cell: np.ndarray) -> Optional[str]:
    return frame_key(cell)


def split_quarters(cell: np.ndarray) -> Dict[str, np.ndarray]:
    h, w = cell.shape[0] // 2, cell.shape[1] // 2
    return {
        "top_left": cell[:h, :w],
        "top_right": cell[:h, w:],
        "bottom_left": cell[h:, :w],
        "bottom_right": cell[h:, w:],
    }


def _distinct_per_row(values: np.ndarray) -> np.ndarray:
    ordered = np.sort(values, axis=1)
    return 1 + (np.diff(ordered, axis=1) != 0).sum(axis=1)


def shade_bank(images: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pixels = np.stack([np.asarray(image).reshape(-1) for image in images]).astype(np.int64)
    shade_index = np.stack([np.unique(row, return_inverse=True)[1] for row in pixels]).astype(np.int64)
    return pixels, shade_index, _distinct_per_row(pixels)


def shade_candidates(bank: Tuple[np.ndarray, np.ndarray, np.ndarray], piece: np.ndarray,
                     min_shades: int = 2, ordered: bool = True) -> np.ndarray:
    pixels, shade_index, n_shades = bank
    p = np.asarray(piece).reshape(-1).astype(np.int64)
    p_index = np.unique(p, return_inverse=True)[1].astype(np.int64)
    n_p = int(p_index.max()) + 1
    # A single-shade piece is a recolouring of anything, so too few shades match nothing.
    if n_p < min_shades or len(pixels) == 0:
        return np.zeros(0, dtype=np.int64)
    valid = n_shades >= min_shades
    if not valid.any():
        return np.zeros(0, dtype=np.int64)
    v_idx = np.flatnonzero(valid)
    # piece = g(bank piece): each bank shade becomes one piece shade, in order
    forward = np.zeros(len(pixels), dtype=bool)
    f_ok = _distinct_per_row(shade_index[v_idx] * 256 + p[None, :]) == n_shades[v_idx]
    if ordered and f_ok.any():
        f_sub = v_idx[f_ok]
        f_ord = np.all(np.diff(p[np.argsort(pixels[f_sub], axis=1, kind="stable")], axis=1) >= 0, axis=1)
        forward[f_sub] = f_ord
    else:
        forward[v_idx] = f_ok
    # bank piece = g(piece): each piece shade becomes one bank shade, in order
    backward = np.zeros(len(pixels), dtype=bool)
    b_idx = v_idx[~forward[v_idx]]
    if len(b_idx):
        b_ok = _distinct_per_row(p_index[None, :] * 256 + pixels[b_idx]) == n_p
        if ordered and b_ok.any():
            b_sub = b_idx[b_ok]
            b_ord = np.all(np.diff(pixels[b_sub][:, np.argsort(p, kind="stable")], axis=1) >= 0, axis=1)
            backward[b_sub] = b_ord
        else:
            backward[b_idx] = b_ok
    ok = valid & (forward | backward)
    if not ok.any():
        return np.zeros(0, dtype=np.int64)
    kept = np.where(ok, np.minimum(n_shades, n_p), -1)
    return np.flatnonzero(kept == kept.max())
