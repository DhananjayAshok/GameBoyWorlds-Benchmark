from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterable, Optional, Tuple

import numpy as np

from execution.perception.pokemon.battle import BANNER_TOP, has_bottom_location_banner
from execution.perception.pokemon.grid import GRID_SKIP, LEFT_COL, TOP_ROW

if TYPE_CHECKING:
    from .model import Cell

PLAYER_COL, PLAYER_ROW = -LEFT_COL, TOP_ROW          # screen column/row of local (0, 0)

# A move is placed by pixel matching only if at most this fraction of pixels differ at the best shift.
PIXEL_THRESHOLD = 0.12
# A move is placed by edge matching only if at most this fraction of edge positions disagree.
STRUCTURE_THRESHOLD = 0.25
# Frames with fewer edge pixels than this are blank (a fade, a black transition frame).
MIN_EDGE_DENSITY = 0.02
# Step counts whose best shifts differ by less than this are treated as indistinguishable.
AMBIGUITY_MARGIN = 0.03
# How far, in pixels, a frame may be caught off the cell grid mid-scroll (a step scrolls 16 px).
PX_SLACK = 7
# Shifts that leave less than this fraction of the screen overlapping are not scored.
MIN_OVERLAP = 0.3
# Screen box of the player sprite (y0, y1, x0, x1), generous upward because the sprite can sit a few px high.
PLAYER_BOX = (PLAYER_ROW * GRID_SKIP - 6, (PLAYER_ROW + 1) * GRID_SKIP,
              PLAYER_COL * GRID_SKIP, (PLAYER_COL + 1) * GRID_SKIP)
# Screen-space unit of each direction, in pixels per cell: (+x right, +y DOWN).
SCREEN_UNIT: Dict[str, Cell] = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
# A screen that scrolled with no move pressed is searched this many cells each way.
SCRIPTED_MAX_STEPS = 6
# A cell whose pixels are all at or below this level is black.
BLACK_LEVEL = 60
# A screen is off the 16px grid only if its best alignment beats the next best by this much.
GRID_MARGIN = 0.02
GRID_RELATIVE_MARGIN = 0.15


def _screen(frame: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.squeeze(np.asarray(frame)))


def _uniqueness(a: np.ndarray, dx: int, dy: int, size: int) -> float:
    a = a[dy:, dx:]
    h, w = (a.shape[0] // size) * size, (a.shape[1] // size) * size
    blocks = a[:h, :w].reshape(h // size, size, w // size, size).swapaxes(1, 2).reshape(-1, size * size)
    return len({b.tobytes() for b in blocks}) / len(blocks)


def grid_offset(frame: np.ndarray) -> Optional[Cell]:
    a = _screen(frame)
    if has_bottom_location_banner(a):
        a = a[:BANNER_TOP]
    fine = sorted((_uniqueness(a, dx, dy, 8), (dx, dy)) for dy in range(0, 8, 2) for dx in range(0, 8, 2))
    if (fine[1][0] - fine[0][0] < GRID_MARGIN
            and fine[1][0] - fine[0][0] < GRID_RELATIVE_MARGIN * max(fine[0][0], 1e-6)):
        return None
    bx, by = fine[0][1]
    coarse = sorted((_uniqueness(a, dx, dy, GRID_SKIP), (dx, dy)) for dx in (bx, bx + 8) for dy in (by, by + 8))
    if coarse[1][0] - coarse[0][0] < GRID_MARGIN:
        return None
    return coarse[0][1]


def _still_lit(piece: np.ndarray, prior: np.ndarray) -> np.ndarray:
    new, prior, half = np.squeeze(piece), np.squeeze(prior), GRID_SKIP // 2
    lit = np.zeros(new.shape, dtype=bool)
    for qy in (0, half):
        for qx in (0, half):
            q = (slice(qy, qy + half), slice(qx, qx + half))
            new_black = new[q].max() <= BLACK_LEVEL and new[q].min() == new[q].max()
            prior_black = prior[q].max() <= BLACK_LEVEL and prior[q].min() == prior[q].max()
            lit[q] = not new_black or prior_black
    return lit


def grid_residual(shift: Cell) -> Cell:
    return tuple(-d if d <= GRID_SKIP // 2 else GRID_SKIP - d for d in shift)


def _local_cells(a: np.ndarray, shift: Cell = (0, 0)) -> Iterable[Tuple[Cell, np.ndarray]]:
    dx, dy = shift
    ci, cj = int(dx > GRID_SKIP // 2), int(dy > GRID_SKIP // 2)
    for row in range((a.shape[0] - dy) // GRID_SKIP):
        for col in range((a.shape[1] - dx) // GRID_SKIP):
            piece = a[dy + row * GRID_SKIP:dy + (row + 1) * GRID_SKIP, dx + col * GRID_SKIP:dx + (col + 1) * GRID_SKIP]
            yield (col + ci + LEFT_COL, TOP_ROW - (row + cj)), piece


def pixel_diff(before: np.ndarray, after: np.ndarray, sx: int, sy: int) -> Optional[float]:
    # after[y, x] is compared with before[y + sy, x + sx]: screen space, +x right, +y down
    a, b = _screen(before), _screen(after)
    h, w = a.shape
    if abs(sx) >= w or abs(sy) >= h:
        return None
    ny, nx = slice(max(0, -sy), h - max(0, sy)), slice(max(0, -sx), w - max(0, sx))
    oy, ox = slice(max(0, sy), h - max(0, -sy)), slice(max(0, sx), w - max(0, -sx))
    new, old = b[ny, nx], a[oy, ox]
    if new.size < MIN_OVERLAP * a.size:
        return None
    keep = np.ones(new.shape, dtype=bool)
    y0, y1, x0, x1 = PLAYER_BOX
    for oy0, ox0 in ((0, 0), (-sy, -sx)):            # the sprite now, and where it was before
        r0, r1 = y0 + oy0 - ny.start, y1 + oy0 - ny.start
        c0, c1 = x0 + ox0 - nx.start, x1 + ox0 - nx.start
        keep[max(0, r0):max(0, r1), max(0, c0):max(0, c1)] = False
    diff_mask = (new != old) & keep
    if sx % 8 == 0 and sy % 8 == 0 and ny.start % 8 == 0 and nx.start % 8 == 0:
        bh, bw = new.shape[0] // 8, new.shape[1] // 8
        if bh > 0 and bw > 0:
            nb = new[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).swapaxes(1, 2)
            ob = old[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).swapaxes(1, 2)
            kb = keep[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).swapaxes(1, 2)
            db = diff_mask[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).swapaxes(1, 2)
            active = db.any(axis=(2, 3)) & kb.all(axis=(2, 3))
            if active.any():
                act_nb = nb[active]
                act_ob = ob[active]
                matched = np.zeros(act_nb.shape[0], dtype=bool)
                for shift_x in range(1, 8):
                    shifted = np.concatenate((act_ob[:, :, -shift_x:], act_ob[:, :, :-shift_x]), axis=2)
                    matched |= (shifted == act_nb).all(axis=(1, 2))
                if matched.any():
                    rs, cs = np.nonzero(active)
                    db[rs[matched], cs[matched]] = False
    return float(diff_mask[keep].mean())


def edges(frame: np.ndarray) -> np.ndarray:
    a = _screen(frame)
    e = np.zeros(a.shape, dtype=bool)
    e[:, :-1] |= a[:, 1:] != a[:, :-1]
    e[:-1, :] |= a[1:, :] != a[:-1, :]
    return e


def has_structure(frame: np.ndarray) -> bool:
    return edges(frame).mean() >= MIN_EDGE_DENSITY


def structure_diff(before_edges: np.ndarray, after_edges: np.ndarray, sx: int, sy: int) -> Optional[float]:
    a, b = before_edges, after_edges
    h, w = a.shape
    if abs(sx) >= w or abs(sy) >= h:
        return None
    ny, nx = slice(max(0, -sy), h - max(0, sy)), slice(max(0, -sx), w - max(0, sx))
    oy, ox = slice(max(0, sy), h - max(0, -sy)), slice(max(0, sx), w - max(0, -sx))
    new, old = b[ny, nx], a[oy, ox]
    if new.size < MIN_OVERLAP * a.size:
        return None
    keep = np.ones(new.shape, dtype=bool)
    y0, y1, x0, x1 = PLAYER_BOX
    for oy0, ox0 in ((0, 0), (-sy, -sx)):
        r0, r1 = y0 + oy0 - ny.start, y1 + oy0 - ny.start
        c0, c1 = x0 + ox0 - nx.start, x1 + ox0 - nx.start
        keep[max(0, r0 - 1):max(0, r1 + 1), max(0, c0 - 1):max(0, c1 + 1)] = False
    either = (new | old) & keep
    n = int(either.sum())
    if n == 0:
        return None
    return float(((new ^ old) & keep).sum() / n)


def _transition_scrolled_along(
    before: np.ndarray,
    after: np.ndarray,
    passed_frames: Optional[Iterable[np.ndarray]],
    ux: int,
    uy: int,
) -> Optional[bool]:
    if passed_frames is None or (ux, uy) == (0, 0):
        return None
    frames = [before]
    for pf in passed_frames:
        if pf is None:
            continue
        p = _screen(pf)
        if p.shape[0] > before.shape[0]:
            p = p[:before.shape[0]]
        if p.shape == before.shape:
            frames.append(p)
    if len(frames) < 2:
        return None
    if not np.array_equal(frames[-1], after):
        frames.append(after)
    for idx in range(1, len(frames)):
        prev_f, cur_f = frames[idx - 1], frames[idx]
        d0 = pixel_diff(prev_f, cur_f, 0, 0)
        if d0 is None or d0 <= 0.04:
            continue
        best_sub = None
        for s in (-14, -12, -10, -8, -6, -4, -2, 2, 4, 6, 8, 10, 12, 14):
            ds = pixel_diff(prev_f, cur_f, ux * s, uy * s)
            if ds is not None and (best_sub is None or ds < best_sub):
                best_sub = ds
        if best_sub is not None and best_sub <= PIXEL_THRESHOLD and d0 >= best_sub + 0.05:
            return True
    return False


def register(before: np.ndarray, after: np.ndarray, direction: Optional[str], max_steps: int,
             reported: Optional[int] = None, residual: Cell = (0, 0),
             passed_frames: Optional[Iterable[np.ndarray]] = None,
             ) -> Optional[Tuple[Cell, Cell, bool]]:
    a, b = _screen(before), _screen(after)
    if has_bottom_location_banner(a) or has_bottom_location_banner(b):
        a, b = a[:BANNER_TOP], b[:BANNER_TOP]
    # pixel matching first; edge matching is the fallback that survives palette changes
    for structural in (False, True):
        placed = _register(
            a,
            b,
            direction,
            max_steps,
            reported,
            residual,
            structural=structural,
            passed_frames=passed_frames,
        )
        if placed is not None:
            ux, uy = SCREEN_UNIT.get(direction, (0, 0))
            return (ux * placed[0], -uy * placed[0]), placed[1], structural
        if not structural and direction not in SCREEN_UNIT:
            scripted = _register_scripted(a, b, residual)
            if scripted is not None:
                return scripted[0], scripted[1], False
    return None


def _register_scripted(before: np.ndarray, after: np.ndarray, residual: Cell) -> Optional[Tuple[Cell, Cell]]:
    far, near = SCRIPTED_MAX_STEPS * GRID_SKIP + PX_SLACK, GRID_SKIP + PX_SLACK
    coarse_best: Dict[Cell, float] = {}
    for kx in range(-SCRIPTED_MAX_STEPS, SCRIPTED_MAX_STEPS + 1):
        for ky in range(-SCRIPTED_MAX_STEPS, SCRIPTED_MAX_STEPS + 1):
            if (kx, ky) == (0, 0) or min(abs(kx), abs(ky)) > 1:
                continue
            sx = GRID_SKIP * kx - residual[0]
            sy = GRID_SKIP * ky - residual[1]
            diff = pixel_diff(before, after, sx, sy)
            if diff is not None:
                coarse_best[(kx, ky)] = diff
    if not coarse_best or min(coarse_best.values()) > 0.35:
        return None
    best: Dict[Cell, Tuple[float, Cell]] = {}
    for sx in range(-far, far + 1):
        for sy in range(-far, far + 1):
            if (sx, sy) == (0, 0) or min(abs(sx), abs(sy)) > near:
                continue
            kx, ky = int(round((sx + residual[0]) / GRID_SKIP)), int(round((sy + residual[1]) / GRID_SKIP))
            if coarse_best.get((kx, ky), 1.0) > 0.35:
                continue
            rx, ry = sx + residual[0] - GRID_SKIP * kx, sy + residual[1] - GRID_SKIP * ky
            if abs(rx) > PX_SLACK or abs(ry) > PX_SLACK:
                continue
            diff = pixel_diff(before, after, sx, sy)
            if diff is not None and ((kx, ky) not in best or diff < best[(kx, ky)][0]):
                best[(kx, ky)] = (diff, (rx, ry))
    if not best:
        return None
    k = min(best, key=lambda c: best[c][0])
    diff, new_residual = best[k]
    if diff > PIXEL_THRESHOLD or sum(d <= diff + AMBIGUITY_MARGIN for d, _ in best.values()) > 1:
        return None
    return (k[0], -k[1]), new_residual


def _sprite_turned(before: np.ndarray, after: np.ndarray) -> bool:
    if before.shape != after.shape or before.shape[0] < 80 or before.shape[1] < 80:
        return False
    a = before[64:80, 64:80].astype(int)
    b = after[64:80, 64:80].astype(int)
    return int((np.abs(a - b) > 40).sum()) >= 20


def _is_periodic_open_step(before: np.ndarray, after: np.ndarray, ux: int, uy: int) -> bool:
    if (ux, uy) == (0, 0):
        return False
    self_diff = pixel_diff(before, before, ux * GRID_SKIP, uy * GRID_SKIP)
    if self_diff is None or self_diff > 0.005:
        return False
    step_diff = pixel_diff(before, after, ux * GRID_SKIP, uy * GRID_SKIP)
    if step_diff is None or step_diff > 0.005:
        return False
    r_ahead, c_ahead = (PLAYER_ROW + uy) * GRID_SKIP, (PLAYER_COL + ux) * GRID_SKIP
    r_behind, c_behind = (PLAYER_ROW - uy) * GRID_SKIP, (PLAYER_COL - ux) * GRID_SKIP
    ahead = before[r_ahead:r_ahead + GRID_SKIP, c_ahead:c_ahead + GRID_SKIP]
    behind = before[r_behind:r_behind + GRID_SKIP, c_behind:c_behind + GRID_SKIP]
    if ahead.shape != (GRID_SKIP, GRID_SKIP) or behind.shape != (GRID_SKIP, GRID_SKIP):
        return False
    if int(ahead.max()) <= int(ahead.min()):
        return False
    return float((ahead != behind).mean()) <= 0.05


def _register(before: np.ndarray, after: np.ndarray, direction: Optional[str], max_steps: int,
              reported: Optional[int], residual: Cell, structural: bool,
              passed_frames: Optional[Iterable[np.ndarray]] = None) -> Optional[Tuple[int, Cell]]:
    if direction in SCREEN_UNIT:
        ux, uy = SCREEN_UNIT[direction]
        cap = max_steps
        span = range(-PX_SLACK, cap * GRID_SKIP + PX_SLACK + 1)
    else:
        ux, uy, span = 0, 0, range(-PX_SLACK, PX_SLACK + 1)
    eb, ea = (edges(before), edges(after)) if structural else (None, None)
    threshold = STRUCTURE_THRESHOLD if structural else PIXEL_THRESHOLD
    best_by_k: Dict[int, Tuple[float, int]] = {}
    settled_non_dir = False
    settled_perp_by_k: Dict[int, bool] = {}
    perp_rx = residual[0] if ux == 0 else 0
    perp_ry = residual[1] if uy == 0 else 0
    for s in span:
        if not (ux or uy or s == 0):
            continue
        diff = (structure_diff(eb, ea, ux * s, uy * s) if structural
                else pixel_diff(before, after, ux * s, uy * s))
        used_perp_settle = False
        if (ux or uy) and (perp_rx != 0 or perp_ry != 0):
            p_diff = (
                structure_diff(eb, ea, ux * s - perp_rx, uy * s - perp_ry)
                if structural
                else pixel_diff(before, after, ux * s - perp_rx, uy * s - perp_ry)
            )
            if p_diff is not None and (diff is None or p_diff < diff):
                diff = p_diff
                used_perp_settle = True
        elif not (ux or uy) and s == 0 and residual != (0, 0):
            s_diff = (
                structure_diff(eb, ea, -residual[0], -residual[1])
                if structural
                else pixel_diff(before, after, -residual[0], -residual[1])
            )
            if s_diff is not None and (diff is None or s_diff < diff):
                diff = s_diff
                settled_non_dir = True
        if diff is None:
            continue
        # s = 16 k + (residual_after - residual_before) along the axis, |residual| <= PX_SLACK
        along_before = residual[0] * ux + residual[1] * uy
        k = int(round((s + along_before) / GRID_SKIP))
        if abs(s + along_before - GRID_SKIP * k) > PX_SLACK:
            continue
        if k not in best_by_k or diff < best_by_k[k][0]:
            best_by_k[k] = (diff, s)
            settled_perp_by_k[k] = used_perp_settle
    if not best_by_k:
        return None
    k_best = min(best_by_k, key=lambda k: best_by_k[k][0])
    diff, s = best_by_k[k_best]
    if diff > threshold or k_best < 0:
        return None
    scrolled_along = (
        _transition_scrolled_along(before, after, passed_frames, ux, uy)
        if not structural and residual == (0, 0)
        else None
    )
    periodic_step = (
        not structural
        and residual == (0, 0)
        and 1 in best_by_k
        and _is_periodic_open_step(before, after, ux, uy)
        and scrolled_along is not False
    )
    runner_up_diff = min((d for k, (d, _) in best_by_k.items() if k != k_best and k >= 0), default=1.0)
    clear_pixel_winner = not structural and k_best > 0 and (runner_up_diff - diff >= 0.008)
    if periodic_step and reported == 0 and not clear_pixel_winner:
        k_best = 1
        diff, s = best_by_k[1]
    elif (
        not clear_pixel_winner
        and reported is not None
        and reported in best_by_k
        and best_by_k[reported][0] <= threshold
        and (best_by_k[reported][0] <= diff + 0.005 or (k_best == 0 and best_by_k[reported][0] <= diff + AMBIGUITY_MARGIN))
    ):
        k_best = reported
        diff, s = best_by_k[k_best]
    elif not clear_pixel_winner:
        tied = [k for k, (d, _) in best_by_k.items() if d <= diff + AMBIGUITY_MARGIN and k >= 0]
        if len(tied) > 1:
            if reported is not None and reported in tied:
                k_best = reported
                s = best_by_k[k_best][1]
            elif reported is None and max_steps == 1 and 0 in tied:
                if periodic_step and 1 in tied and not _sprite_turned(before, after):
                    k_best = 1
                    diff, s = best_by_k[1]
                elif best_by_k[0][0] <= diff + 0.002:
                    k_best = 0
                    s = best_by_k[0][1]
                elif not set(tied) <= {0, 1}:
                    return None
            else:
                return None
    along_after = s + (residual[0] * ux + residual[1] * uy) - GRID_SKIP * k_best
    new_residual = (0, 0) if (not (ux or uy) and settled_non_dir) else (residual[0], residual[1])
    perp_cleared = settled_perp_by_k.get(k_best, False)
    if ux:
        new_residual = (along_after * ux, 0 if perp_cleared else residual[1])
    elif uy:
        new_residual = (0 if perp_cleared else residual[0], along_after * uy)
    return k_best, new_residual
