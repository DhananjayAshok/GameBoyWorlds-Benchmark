from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from execution.artifact import StrategistArtifact, update
from execution.perception.matching import cell_key, shade_bank, shade_candidates, split_quarters
from execution.perception.pokemon.battle import (
    has_bottom_dialogue_box,
    has_bottom_location_banner,
    has_modal_preview_box,
    is_battle_screen,
    is_blank_or_fade_frame,
    is_wavy_scanline_wipe_against,
)
from execution.perception.pokemon.grid import GRID_SKIP
from execution.perception.pokemon.navigation import (BUILDING_WALL_INTERIOR_DESC_PATTERN, LEDGE_LEFT, LEDGE_TAGS,
                                                     STAIR_STEP_DESCRIPTION_PATTERN,
                                                     WALKABLE_TAGS,
                                                     classify_cell_from_quarters,
                                                     infer_spatial_patterned_floor_cells,
                                                     is_ridge_stair_step_cell,
                                                     is_walkable_pattern_learnable)
from execution.perception.pokemon.tiles import (WALKED_GROUND, WALKED_RELABEL_TAGS, TileRecognizer,
                                                filter_cell_warp_quarter_tags, is_solid_shade_piece,
                                                normalize_tabletop_tag)

from .registration import (BLACK_LEVEL, _local_cells, _screen, _still_lit, grid_offset, grid_residual, has_structure,
                           pixel_diff, register)

Cell = Tuple[int, int]

QUARTERS = ("top_left", "top_right", "bottom_left", "bottom_right")
DIRECTIONS: Dict[str, Cell] = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}

WALKABLE, BLOCKED, LEDGE, UNKNOWN, OCCUPIED = "walkable", "blocked", "ledge", "unknown", "occupied"
# What kind of place an area is, as the strategist judged when naming it.
OUTDOORS, BUILDING, CAVE = "outdoors", "building", "cave"
AREA_KINDS = (OUTDOORS, BUILDING, CAVE)

BLACKOUT_CELLS = 3
WHITE_LEVEL = 240
DARK_LEVEL = 100
BRIGHT_LEVEL = 150
TRANSITION_FLASH_CELLS = 40
IRIS_WIPE_CELLS = 30
MIN_MID_TONE_CELLS = 10
MAX_STEP_FILL = 8
WALKED_CELLS_NEEDED = 2
RARE_PATTERN_CELLS = 2
UNTRIED_OBJECTS_SHOWN = 4
UNTRIED_OFFERS_PER_AREA = 8
SURF_TEXT = re.compile(r"\bsurf", re.IGNORECASE)
# A cell counts as unchanged by a wipe if at most this fraction of its pixels changed.
WIPE_CELL_CHANGE = 0.2
# A wipe leaves at least this many unchanged cells for every changed one; a new room changes nearly all.
WIPE_SAME_RATIO = 2
# Re-localisation needs this many matching cells (fewer on a screen with little content).
RELOCALISE_MIN_CELLS = 30
# A cell picture votes for at most this many places it appears in a segment.
RELOCALISE_MAX_FANOUT = 25
# Re-localisation needs this fraction of the screen cells that land on mapped cells to match.
RELOCALISE_MIN_FRACTION = 0.7
# This many of the best-voted placements are checked cell by cell before one is accepted.
RELOCALISE_CANDIDATES = 5
# Placements matching within this fraction of the best are a close call.
RELOCALISE_CLOSE_CALL = 0.8
# A close call is settled only by a placement matching this many more distinctive cells than every other.
DISTINCTIVE_LEAD = 2
# A cell picture is distinctive if it appears at most this many times in the segment.
DISTINCTIVE_MAX_COPIES = 2
# Two ends of door links this close (in squares, either way) count as the same door.
DOOR_REACH = 1
# A non-door warp endpoint snaps to a unique nearby door component within this radius.
DOOR_SNAP_REACH = 4
PLACE_SPAN = 10
EXIT_APPROACH_REACH = 2
# Re-localisation onto a known warp destination accepts this overall fraction when the core around the door matches.
RELOCALISE_WARP_MIN_FRACTION = 0.6
RELOCALISE_WARP_CORE_RADIUS = 2
# A verdict on merging two differently named areas stands until their overlap grows this many times larger.
MERGE_REJUDGE_GROWTH = 1.5
# Consecutive unplaceable free-roam frames before a new segment is opened.
LOST_PATIENCE = 3
# A segment younger than this many placements keeps checking whether it overlaps an older one.
MERGE_WINDOW = 40
# Two segments are merged at the end of an episode only if they share this many matching cells.
CONSOLIDATE_MIN_CELLS = 30
# Merging also needs at least this fraction of the overlap to match.
CONSOLIDATE_MIN_AGREEMENT = 0.6
# Merging also needs the best offset to have this many times the votes of any other.
CONSOLIDATE_MARGIN = 1.5
# Failing that margin (repeating scenery), the best offset needs at least this many votes.
CONSOLIDATE_MIN_VOTES = 10
# Failing that margin, the best offset's agreement must also beat the rival offset's by this much.
CONSOLIDATE_AGREEMENT_LEAD = 0.2
DOOR_TAGS = {"entrance", "staircase", "elevator"}
NEIGHBOURS_8 = tuple((ox, oy) for ox in (-1, 0, 1) for oy in (-1, 0, 1) if (ox, oy) != (0, 0))
# A segment is only named once the player has been placed in it this many times.
MIN_NAME_OBSERVATIONS = 3
# A segment is (re)named at the end of an episode once its map has grown by this many pixels: about two screens.
RENAME_GROWTH_PIXELS = 2 * 90 * 16 * 16


def is_door(c: "MapCell") -> bool:
    tags = set(c.tags)
    if not (tags & DOOR_TAGS) or "obstacle" in tags or (c.kind == UNKNOWN and "unknown" in tags):
        return False
    if tags == {"staircase"} and c.pixels is not None and c.pixels.size == GRID_SKIP * GRID_SKIP:
        p = np.squeeze(c.pixels)
        if (
            int(p.max()) < 140
            and int((p <= BLACK_LEVEL).sum()) >= 110
            and float((p == p[:, ::-1]).mean()) < 0.45
            and float((p == p[::-1, :]).mean()) < 0.45
        ):
            return False
    return True


_QUARTER_RANK_CACHE: Dict[bytes, bytes] = {}
_QUARTER_RECOLOUR_CACHE: Dict[Tuple[bytes, bytes], bool] = {}
_MAX_QUARTER_CACHE = 32768


def _quarter_rank_signature(pixels: Optional[np.ndarray]) -> Optional[Tuple[bytes, ...]]:
    if pixels is None or pixels.size != GRID_SKIP * GRID_SKIP:
        return None
    p = np.squeeze(pixels)
    if int(p.min()) == int(p.max()):
        return None
    if len(_QUARTER_RANK_CACHE) > _MAX_QUARTER_CACHE:
        _QUARTER_RANK_CACHE.clear()
    quarters = split_quarters(p)
    sigs = []
    for q in QUARTERS:
        qp = quarters[q]
        key = qp.tobytes()
        sig = _QUARTER_RANK_CACHE.get(key)
        if sig is None:
            u, idx = np.unique(qp.reshape(-1), return_inverse=True)
            if len(u) == 1:
                sig = b"D" if int(u[0]) <= BLACK_LEVEL else b"L"
            else:
                idx2d = idx.astype(np.uint8).reshape(qp.shape)
                min_roll = min(np.roll(idx2d, s, axis=1).tobytes() for s in range(idx2d.shape[1]))
                sig = bytes([len(u)]) + min_roll
            _QUARTER_RANK_CACHE[key] = sig
        sigs.append(sig)
    return tuple(sigs)


def _quarter_recolour_matches(
    h1: Optional[str], h2: Optional[str], p1: Optional[np.ndarray], p2: Optional[np.ndarray]
) -> bool:
    if h1 is not None and h1 == h2:
        return True
    if p1 is None or p2 is None:
        return False
    b1 = np.asarray(p1).tobytes()
    b2 = np.asarray(p2).tobytes()
    if b1 == b2:
        return True
    key = (b1, b2)
    cached = _QUARTER_RECOLOUR_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_QUARTER_RECOLOUR_CACHE) > _MAX_QUARTER_CACHE:
        _QUARTER_RECOLOUR_CACHE.clear()
    a, b = np.asarray(p1).reshape(-1), np.asarray(p2).reshape(-1)
    u1, idx1 = np.unique(a, return_inverse=True)
    u2, idx2 = np.unique(b, return_inverse=True)
    if len(u1) == 1 and len(u2) == 1:
        res = (int(u1[0]) <= BLACK_LEVEL) == (int(u2[0]) <= BLACK_LEVEL)
    elif len(u1) < 2 or len(u2) < 2:
        res = False
    elif len(u1) == len(u2) and np.array_equal(idx1, idx2):
        res = True
    else:
        a2d = np.squeeze(np.asarray(p1))
        b2d = np.squeeze(np.asarray(p2))
        if (
            len(u1) == len(u2)
            and a2d.ndim == 2
            and a2d.shape == b2d.shape
            and any(
                np.array_equal(
                    np.roll(idx2.reshape(b2d.shape), s, axis=1),
                    idx1.reshape(a2d.shape),
                )
                for s in range(1, b2d.shape[1])
            )
        ):
            res = True
        else:
            bank = shade_bank([p2])
            res = len(shade_candidates(bank, p1, min_shades=2, ordered=True)) > 0
    _QUARTER_RECOLOUR_CACHE[key] = res
    _QUARTER_RECOLOUR_CACHE[(b2, b1)] = res
    return res


def _cells_match(
    hashes1: Tuple[Optional[str], ...],
    pixels1: Optional[np.ndarray],
    cell2: "MapCell",
) -> bool:
    if cell2.hashes == hashes1:
        return True
    if pixels1 is None or cell2.pixels is None:
        return False
    q1 = split_quarters(pixels1)
    q2 = split_quarters(cell2.pixels)
    return all(
        _quarter_recolour_matches(hashes1[i], cell2.hashes[i], q1[q], q2[q])
        for i, q in enumerate(QUARTERS)
    )


def classify(tags: Iterable[str]) -> str:
    tags = set(tags)
    if "npc" in tags:
        return OCCUPIED
    if tags <= WALKABLE_TAGS:
        return WALKABLE
    if tags <= WALKABLE_TAGS | LEDGE_TAGS:
        return LEDGE
    if "unknown" in tags and (tags - {"unknown"}) <= WALKABLE_TAGS | LEDGE_TAGS:
        return UNKNOWN
    return BLOCKED


_NON_PROPER_PLACE_WORDS = {
    "a", "an", "the", "this", "that", "in", "on", "at", "to", "from", "into",
    "for", "of", "by", "with", "and", "or", "where", "when", "while", "go",
    "head", "walk", "follow", "north", "south", "east", "west", "pokemon", "pokémon",
    "quiet", "small", "big", "large", "old", "new", "little", "peaceful",
}


def extract_locality_from_sign_text(raw_text: Optional[str]) -> Optional[Tuple[str, Optional[str]]]:
    if not raw_text or not raw_text.strip():
        return None
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return None
    joined = " ".join(lines)
    if re.search(r"\btrainer\s+tips\b", joined, re.IGNORECASE):
        return None
    for i, ln in enumerate(lines):
        m_route = re.match(r"^(?:welcome\s+to\s+)?(route\s+\d+[a-z]?)[.!]*$", ln, re.IGNORECASE)
        if m_route:
            parts = m_route.group(1).split()
            norm_r = f"Route {parts[1].upper()}"
            rest = " ".join(lines[:i] + lines[i + 1:]).strip()
            return norm_r, (rest if rest else None)
    town_matches: List[Tuple[int, str]] = []
    for i, ln in enumerate(lines):
        cleaned_ln = re.sub(r"^welcome\s+to\s+", "", ln, flags=re.IGNORECASE).strip()
        m_town = re.match(
            r"^([A-Za-z][A-Za-z.'-]+(?:\s+[A-Za-z][A-Za-z.'-]+)?)\s+(Town|City|Village|Island|Plateau|Canyon|Forest|Woods|Park)[.!]*$",
            cleaned_ln,
            re.IGNORECASE,
        )
        if not m_town:
            continue
        prefix_words = m_town.group(1).split()
        if any(w.lower().rstrip(".") in _NON_PROPER_PLACE_WORDS for w in prefix_words):
            continue
        place_name = " ".join(w.capitalize() for w in prefix_words) + " " + m_town.group(2).capitalize()
        town_matches.append((i, place_name))
    uniq_names = list(dict.fromkeys(name for _, name in town_matches))
    if len(uniq_names) == 1:
        idx, name = town_matches[0]
        rest = " ".join(lines[:idx] + lines[idx + 1:]).strip()
        return name, (rest if rest else None)
    return None


def extract_town_from_indoor_info(name: Optional[str], description: Optional[str]) -> Optional[str]:
    candidates: List[str] = []
    if name:
        m0 = re.match(
            r"^\s*([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)?)\s+(City|Town|Village|Island|Plateau)\b",
            name,
        )
        if m0:
            pw = m0.group(1).split()
            if not any(w.lower().rstrip(".") in _NON_PROPER_PLACE_WORDS for w in pw):
                return " ".join(w.capitalize() for w in pw) + " " + m0.group(2).capitalize()
    for text in (name or "", description or ""):
        for m in re.finditer(
            r"\b(?:in|of|into|to|at)\s+([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)?)\s+(City|Town|Village|Island|Plateau)\b",
            text,
        ):
            pw = m.group(1).split()
            if any(w.lower().rstrip(".") in _NON_PROPER_PLACE_WORDS for w in pw):
                continue
            cand = " ".join(w.capitalize() for w in pw) + " " + m.group(2).capitalize()
            if cand not in candidates:
                candidates.append(cand)
    if len(candidates) == 1:
        return candidates[0]
    return None


@dataclass
class SegmentInfo:
    name: Optional[str] = None
    description: Optional[str] = None
    episode: Optional[int] = None
    step: Optional[int] = None
    aliases: List[Tuple[str, Optional[str]]] = field(default_factory=list)
    named_pixels: int = 0
    explored: Optional[int] = None
    kind: Optional[str] = None
    needs_merge_rename: bool = False
    localities: List[Dict[str, Any]] = field(default_factory=list)

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("localities", [])


@dataclass
class MapCell:
    kind: str
    tags: Tuple[str, ...]
    hashes: Tuple[Optional[str], ...]
    first_seen: int
    last_seen: int
    pixels: Optional[np.ndarray] = None
    prior: Optional[Tuple[Any, ...]] = None


class GlobalMap(StrategistArtifact):
    """Segments of global grid, the player's place on them, and the bookkeeping to explain both."""

    FATAL_PROGRAMMING_ERRORS = (RecursionError, NameError, AttributeError, TypeError)

    # Set by MappingEnvironment to the tile recognizer's palette-independent hash; not saved.
    _TRANSIENT = (
        "canonical_hash",
        "_seg_index_cache",
        "_overlap_cache",
        "_npcs",
        "_tile_lookup",
        "_norm_tile_tag_cache",
        "_refresh_seg_sigs",
        "_refresh_known_hashes",
        "_refresh_global_sig",
        "_consolidate_sig",
        "_consolidate_pair_cache",
        "_trail_transitions_cache_key",
        "_trail_transitions_cache_val",
        "_warp_anchored_cache_key",
        "_warp_anchored_cache_val",
        "_door_labels_cache_key",
        "_door_labels_cache_val",
        "_door_list_cache",
        "_side_gatehouse_cache",
        "_recessed_south_door_cache",
        "_reachable_cells_cache",
        "_frontier_cache",
        "_warned_once",
    )
    canonical_hash: Optional[Callable[[np.ndarray], Optional[str]]] = None
    _npcs: Optional[Any] = None
    _tile_lookup: Optional[Dict[str, Any]] = None

    def _warn_once(self, key: str, message: str) -> None:
        from utils import log_warn

        warned = getattr(self, "_warned_once", None)
        if warned is None:
            warned = set()
            self._warned_once = warned
        if key not in warned:
            warned.add(key)
            log_warn(message)

    def _invalidate_query_caches(self) -> None:
        self._seg_index_cache = {}
        self._overlap_cache = {}
        self._consolidate_pair_cache = {}
        self._trail_transitions_cache_key = None
        self._warp_anchored_cache_key = None
        self._door_labels_cache_key = None
        self._door_list_cache = {}
        self._side_gatehouse_cache = {}
        self._recessed_south_door_cache = {}
        self._reachable_cells_cache = {}
        self._frontier_cache = {}

    def attach_npcs(self, npcs: Optional[Any]) -> None:
        self._npcs = npcs
        self._sync_guarded_refusal_targets_from_npcs()

    def _sync_guarded_refusal_targets_from_npcs(self) -> None:
        npcs = getattr(self, "_npcs", None)
        if npcs is None or not hasattr(npcs, "conversations"):
            return
        guarded: Dict[int, set] = {}
        self.guarded_refusal_targets = guarded
        try:
            for conv in npcs.conversations.values():
                c_target = getattr(conv, "target", None)
                c_seg = getattr(conv, "segment", None)
                if c_target is None or c_seg is None:
                    continue
                txt = f"{getattr(conv, 'text', '') or ''} {getattr(conv, 'summary', '') or ''}"
                if not self.GUARD_REFUSAL_DIALOGUE_PATTERN.search(txt):
                    continue
                r_seg, r_target = self.resolve(c_seg, c_target)
                gap = self._chokepoint_gap_cells(r_seg, r_target)
                if len(gap) > 2:
                    continue
                if len(gap) == 1:
                    seg = self.segments[r_seg] if 0 <= r_seg < len(self.segments) else {}
                    tx, ty = r_target
                    horiz_walled = (
                        seg.get((tx - 1, ty)) is not None
                        and seg[(tx - 1, ty)].kind == BLOCKED
                        and seg.get((tx + 1, ty)) is not None
                        and seg[(tx + 1, ty)].kind == BLOCKED
                    )
                    vert_walled = (
                        seg.get((tx, ty - 1)) is not None
                        and seg[(tx, ty - 1)].kind == BLOCKED
                        and seg.get((tx, ty + 1)) is not None
                        and seg[(tx, ty + 1)].kind == BLOCKED
                    )
                    if not (horiz_walled or vert_walled):
                        continue
                guarded.setdefault(r_seg, set()).add(r_target)
            for si_idx, seg in enumerate(self.segments):
                if si_idx < len(getattr(self, "blocked_cells", ())):
                    for g, mc in seg.items():
                        if getattr(mc, "kind", None) == OCCUPIED:
                            self.blocked_cells[si_idx].discard(g)
        except self.FATAL_PROGRAMMING_ERRORS:
            raise
        except Exception as e:  # noqa: BLE001
            self._warn_once(
                f"sync_guarded:{type(e).__name__}",
                f"GlobalMap._sync_guarded_refusal_targets_from_npcs skipped: {type(e).__name__}: {e}",
            )

    def cell_facility_sign_label(self, segment: Optional[int], cell: Cell) -> Optional[str]:
        lookup = getattr(self, "_tile_lookup", None)
        if not lookup:
            return None
        si = self.segment if segment is None else segment
        si = self.resolve(si, (0, 0))[0]
        seg = self.segments[si] if 0 <= si < len(self.segments) else {}
        c = seg.get(cell)
        if c is None or not c.hashes:
            return None
        descs = [
            (getattr(lookup.get(h), "description", "") or "").lower()
            for h in c.hashes
            if h and h in lookup
        ]
        if any("mart" in d for d in descs):
            return "Poké Mart sign"
        if any("pokemon center" in d or "pokémon center" in d or "poke center" in d for d in descs):
            return "Pokémon Center sign"
        if any("gym" in d for d in descs):
            return "Gym sign"
        return None

    def door_facility_facade_label(self, segment: Optional[int], door_cells: Sequence[Cell]) -> Optional[str]:
        lookup = getattr(self, "_tile_lookup", None)
        if not lookup or not door_cells:
            return None
        si = self.segment if segment is None else segment
        si = self.resolve(si, (0, 0))[0]
        seg = self.segments[si] if 0 <= si < len(self.segments) else {}
        if not seg:
            return None
        for dc in door_cells:
            for ox in range(-3, 4):
                for oy in range(0, 3):
                    if (ox, oy) == (0, 0):
                        continue
                    c = seg.get((dc[0] + ox, dc[1] + oy))
                    if c is None or c.kind != BLOCKED or not c.hashes:
                        continue
                    for h in c.hashes:
                        t = lookup.get(h) if h else None
                        desc = (getattr(t, "description", "") or "").lower()
                        if "gym" in desc and any(
                            w in desc for w in ("building", "sign", "roof", "wall", "exterior", "facade")
                        ):
                            return "Gym sign"
        return None

    GUARD_REFUSAL_DIALOGUE_PATTERN = re.compile(
        r"\b(?:"
        r"off[-\s]+limits"
        r"|cannot\s+(?:pass|enter|go\s+through|let\s+you)"
        r"|can['’]?t\s+(?:pass|enter|go\s+through|let\s+you)"
        r"|not\s+allowed\s+(?:in|inside|beyond|past|through|to\s+enter|to\s+pass)"
        r"|no\s+entry"
        r"|you['’]?ll\s+have\s+to\s+leave"
        r"|turn\s+back"
        r"|may\s+not\s+(?:pass|enter)"
        r"|without\b[^.?!]{0,40}\bbadge"
        r")\b",
        re.IGNORECASE,
    )

    def _chokepoint_gap_cells(self, segment: int, target: Cell) -> set:
        seg = self.segments[segment] if 0 <= segment < len(self.segments) else {}
        if not seg:
            return {target}
        tx, ty = target
        x0, x1 = tx, tx
        while (x0 - tx) > -2 and (x0 - 1, ty) in seg and seg[(x0 - 1, ty)].kind != BLOCKED and not is_door(seg[(x0 - 1, ty)]):
            x0 -= 1
        while (x1 - tx) < 2 and (x1 + 1, ty) in seg and seg[(x1 + 1, ty)].kind != BLOCKED and not is_door(seg[(x1 + 1, ty)]):
            x1 += 1
        if 1 <= (x1 - x0 + 1) <= 2:
            left_c = seg.get((x0 - 1, ty))
            right_c = seg.get((x1 + 1, ty))
            if left_c is not None and left_c.kind == BLOCKED and right_c is not None and right_c.kind == BLOCKED:
                return {(x, ty) for x in range(x0, x1 + 1)}
        y0, y1 = ty, ty
        while (y0 - ty) > -2 and (tx, y0 - 1) in seg and seg[(tx, y0 - 1)].kind != BLOCKED and not is_door(seg[(tx, y0 - 1)]):
            y0 -= 1
        while (y1 - ty) < 2 and (tx, y1 + 1) in seg and seg[(tx, y1 + 1)].kind != BLOCKED and not is_door(seg[(tx, y1 + 1)]):
            y1 += 1
        if 1 <= (y1 - y0 + 1) <= 2:
            bot_c = seg.get((tx, y0 - 1))
            top_c = seg.get((tx, y1 + 1))
            if bot_c is not None and bot_c.kind == BLOCKED and top_c is not None and top_c.kind == BLOCKED:
                return {(tx, y) for y in range(y0, y1 + 1)}
        return {target}

    def record_guarded_chokepoint(self, target: Optional[Cell] = None, direction: Optional[str] = None) -> bool:
        if not self.current or self.pos is None:
            return False
        si, cur_pos = self.resolve(self.segment, self.pos)
        if target is None:
            if direction not in DIRECTIONS:
                return False
            dx, dy = DIRECTIONS[direction]
            target = (cur_pos[0] + dx, cur_pos[1] + dy)
        else:
            _, target = self.resolve(self.segment, target)
        gap = self._chokepoint_gap_cells(si, target)
        if len(gap) > 2:
            return False
        seg = self.segments[si] if 0 <= si < len(self.segments) else {}
        if len(gap) == 1:
            tx, ty = target
            horiz_walled = (
                seg.get((tx - 1, ty)) is not None
                and seg[(tx - 1, ty)].kind == BLOCKED
                and seg.get((tx + 1, ty)) is not None
                and seg[(tx + 1, ty)].kind == BLOCKED
            )
            vert_walled = (
                seg.get((tx, ty - 1)) is not None
                and seg[(tx, ty - 1)].kind == BLOCKED
                and seg.get((tx, ty + 1)) is not None
                and seg[(tx, ty + 1)].kind == BLOCKED
            )
            if not (horiz_walled or vert_walled):
                return False
        guarded = getattr(self, "guarded_refusal_targets", None)
        if guarded is None:
            guarded = {}
            self.guarded_refusal_targets = guarded
        guarded.setdefault(si, set()).add(target)
        return True

    def guarded_passage_cells(self, segment: Optional[int] = None) -> set:
        si = self.segment if segment is None else segment
        try:
            si = self.resolve(si, (0, 0))[0]
        except self.FATAL_PROGRAMMING_ERRORS:
            raise
        except Exception as e:  # noqa: BLE001
            self._warn_once(
                f"guarded_resolve:{type(e).__name__}",
                f"GlobalMap.guarded_passage_cells resolve skipped: {type(e).__name__}: {e}",
            )
            return set()
        seg = self.segments[si] if 0 <= si < len(self.segments) else {}
        if not seg:
            return set()
        visits = self.visits[si] if 0 <= si < len(self.visits) else {}
        targets: set = set()
        guarded = getattr(self, "guarded_refusal_targets", None) or {}
        for r_seg, t_set in guarded.items():
            try:
                resolved_seg, _ = self.resolve(r_seg, (0, 0))
            except self.FATAL_PROGRAMMING_ERRORS:
                raise
            except Exception as e:  # noqa: BLE001
                self._warn_once(
                    f"guarded_rseg:{type(e).__name__}",
                    f"GlobalMap.guarded_passage_cells target resolve skipped: {type(e).__name__}: {e}",
                )
                continue
            if resolved_seg == si:
                for t in t_set:
                    targets.add(self.resolve(r_seg, t)[1])
        npcs = getattr(self, "_npcs", None)
        if npcs is not None and hasattr(npcs, "conversations"):
            try:
                for conv in npcs.conversations.values():
                    c_target = getattr(conv, "target", None)
                    c_seg = getattr(conv, "segment", None)
                    if c_target is None or c_seg is None:
                        continue
                    r_seg, r_target = self.resolve(c_seg, c_target)
                    if r_seg != si:
                        continue
                    txt = f"{getattr(conv, 'text', '') or ''} {getattr(conv, 'summary', '') or ''}"
                    if self.GUARD_REFUSAL_DIALOGUE_PATTERN.search(txt):
                        targets.add(r_target)
            except self.FATAL_PROGRAMMING_ERRORS:
                raise
            except Exception as e:  # noqa: BLE001
                self._warn_once(
                    f"guarded_conv:{type(e).__name__}",
                    f"GlobalMap.guarded_passage_cells conversation scan skipped: {type(e).__name__}: {e}",
                )
        if not targets:
            return set()
        cur_pos = (
            self.resolve(self.segment, self.pos)[1]
            if getattr(self, "pos", None) is not None and self.resolve(self.segment, self.pos)[0] == si
            else None
        )
        mark_squares: set = set()
        if npcs is not None and hasattr(npcs, "map_people"):
            try:
                for mark in npcs.map_people(self, si, filter_compact_props=False):
                    if not getattr(mark, "stale", False) and getattr(mark, "square", None) is not None:
                        mark_squares.add(mark.square)
            except self.FATAL_PROGRAMMING_ERRORS:
                raise
            except Exception as e:  # noqa: BLE001
                self._warn_once(
                    f"guarded_people:{type(e).__name__}",
                    f"GlobalMap.guarded_passage_cells map_people skipped: {type(e).__name__}: {e}",
                )
        out: set = set()
        for t in targets:
            gap = self._chokepoint_gap_cells(si, t)
            if any(visits.get(g, 0) > 0 or (cur_pos is not None and g == cur_pos) for g in gap):
                continue
            if any(g in seg and is_door(seg[g]) for g in gap):
                continue
            if cur_pos is not None and all(-4 <= g[0] - cur_pos[0] <= 5 and -4 <= g[1] - cur_pos[1] <= 4 for g in gap):
                if not any(
                    (g in seg and seg[g].kind == OCCUPIED) or g in mark_squares
                    for g in gap
                ):
                    continue
            out.update(gap)
        return out

    def stationary_npc_squares(self, segment: Optional[int] = None) -> set:
        npcs = getattr(self, "_npcs", None)
        if npcs is None or not hasattr(npcs, "map_people"):
            return set()
        si = self.segment if segment is None else segment
        try:
            si = self.resolve(si, (0, 0))[0]
            seg = self.segments[si] if 0 <= si < len(self.segments) else {}
            visits = self.visits[si] if 0 <= si < len(self.visits) else {}
            cur_pos = (
                self.resolve(self.segment, self.pos)[1]
                if getattr(self, "pos", None) is not None and self.resolve(self.segment, self.pos)[0] == si
                else None
            )
            out: set = set()
            for mark in npcs.map_people(self, si, filter_compact_props=False):
                if getattr(mark, "stale", False):
                    continue
                earlier = getattr(mark, "earlier", None)
                if earlier and getattr(mark, "kind", None) != "trainer":
                    continue
                sq = getattr(mark, "square", None)
                if sq is None or sq == cur_pos or visits.get(sq, 0) > 0:
                    continue
                c = seg.get(sq)
                if c is not None and is_door(c):
                    continue
                out.add(sq)
            return out
        except self.FATAL_PROGRAMMING_ERRORS:
            raise
        except Exception as e:  # noqa: BLE001
            self._warn_once(
                f"stationary_npc:{type(e).__name__}",
                f"GlobalMap.stationary_npc_squares skipped: {type(e).__name__}: {e}",
            )
            return set()

    def _cell_hashes(self, quarters: Dict[str, np.ndarray]) -> Tuple[Optional[str], ...]:
        hash_of = self.canonical_hash or cell_key
        return tuple(hash_of(quarters[q]) for q in QUARTERS)

    def __init__(self) -> None:
        self.segments: List[Dict[Cell, MapCell]] = [{}]
        self.segment = 0
        self.pos: Cell = (0, 0)
        self.anchor: Optional[np.ndarray] = None
        self.residual: Cell = (0, 0)
        self.lost = 0
        self.faded = False
        self.in_battle = False
        self.battle_place: Optional[Tuple[int, Cell]] = None
        self.battle_start_step: int = 0
        self.since_battle_moved: bool = True
        self.merged_into: Dict[int, Tuple[int, Cell]] = {}
        self.pending: Optional[Tuple[str, int, Optional[int]]] = None
        self.step = 0
        self.visits: List[Counter] = [Counter()]
        self.trail: List[Tuple[int, int, Cell]] = []
        self.new_cells_by_episode: Dict[int, int] = {}
        self.new_places_by_episode: Dict[int, int] = {}
        self._places_before: Optional[int] = None
        self._episode_start_step = 0
        self.exit_tries: Dict[Tuple[int, int, int], int] = {}
        self._new_this_episode = 0
        self.stats: Counter = Counter()
        self.exploring_until: Optional[int] = None
        self.segment_born = 0
        self.segment_born_id = 0
        self.warps: List[Tuple[int, int, Cell, int, Cell]] = []
        self.warp_moves: List[Optional[str]] = []
        self.fade_direction: Optional[str] = None
        self.routes: List[Dict[str, Any]] = []
        self.segment_info: Dict[int, SegmentInfo] = {0: SegmentInfo()}
        self.naming_queue: List[Dict[str, Any]] = []
        self.merge_verdicts: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.seen_entrances: Optional[set] = set()
        self.defeats: List[Dict[str, Any]] = []
        self.defeat_return: Optional[Dict[str, Any]] = None
        self.ledge_patterns: set = set()
        # Building survey (buildings.py): what the last task was sent for, and tries that got no nearer to it.
        self.survey_aim: Optional[Dict[str, Any]] = None
        self.survey_tries: Counter = Counter()
        self.left_ledge_patterns: set = set()
        self.walk_patterns: set = set()
        self.walked_tiles: Dict[str, set] = {}
        self.probed: Dict[int, set] = {}
        self.offered: Dict[int, Dict[Cell, int]] = {}
        self.offer_episode = 0
        self.surf_used = False
        self.blocked_cells: List[set] = [set()]
        self.blocked_moves: List[Dict[Cell, set]] = [{}]
        self.healed_shifts: List[Dict[str, Any]] = []
        self.last_defeat_battle_start_step: int = 0

    def _sanitize_post_defeat_state(self) -> None:
        if len(self.defeats) >= 2:
            deduped: List[Dict[str, Any]] = [self.defeats[0]]
            for d2 in self.defeats[1:]:
                d1 = deduped[-1]
                s1, p1 = self.resolve(d1["segment"], d1["pos"])
                s2, p2 = self.resolve(d2["segment"], d2["pos"])
                t1, t2 = int(d1.get("step", 0)), int(d2.get("step", 0))
                if (s1, p1) == (s2, p2) and t2 >= t1:
                    between = [self.resolve(s, p) for t, s, p in self.trail if t1 < t <= t2]
                    if between and all(rs != s1 for rs, _ in between):
                        if self.stats.get("defeats", 0) > len(deduped):
                            self.stats["defeats"] -= 1
                        continue
                deduped.append(d2)
            self.defeats = deduped
        if self.faded and not self.in_battle and self.defeats and self.trail and self.pos is not None:
            last_d = self.defeats[-1]
            d_step = int(last_d.get("step", 0))
            d_place = self.resolve(last_d["segment"], last_d["pos"])
            cur_place = self.resolve(self.segment, self.pos)
            last_t, last_s, last_p = self.trail[-1]
            if (
                last_t >= d_step
                and self.resolve(last_s, last_p) == cur_place
                and cur_place != d_place
            ):
                self.faded = False
                self.fade_direction = None

    def _sanitize_unplaced_post_warp_state(self) -> None:
        from execution.perception.pokemon.battle import is_pokedex_or_fullscreen_card_screen

        if (
            self.trail
            and self.pos is not None
            and 0 <= self.segment < len(self.segments)
            and self.segments[self.segment]
        ):
            last_t = int(self.trail[-1][0])
            if self.step > last_t:
                seg = self.segments[self.segment]
                overwritten = [g for g, c in seg.items() if c.last_seen > last_t]
                with_prior = [g for g in overwritten if getattr(seg[g], "prior", None) is not None]
                if with_prior:
                    for g in overwritten:
                        c = seg.get(g)
                        if c is None:
                            continue
                        pr = getattr(c, "prior", None)
                        if pr is not None and len(pr) >= 6:
                            seg[g] = MapCell(*pr[:6])
                        elif c.first_seen > last_t:
                            seg.pop(g, None)
                        else:
                            c.last_seen = last_t
                    p_dir = self.pending[0] if (self.pending and self.pending[0] in DIRECTIONS) else None
                    stepped_pos = (
                        (self.pos[0] + DIRECTIONS[p_dir][0], self.pos[1] + DIRECTIONS[p_dir][1])
                        if p_dir in DIRECTIONS
                        else self.pos
                    )
                    d_here = self._door_at(self.segment, self.pos)
                    d_step = self._door_at(self.segment, stepped_pos)
                    if (
                        (d_here in seg and is_door(seg[d_here]) and max(abs(d_here[0] - self.pos[0]), abs(d_here[1] - self.pos[1])) <= DOOR_REACH)
                        or (d_step in seg and is_door(seg[d_step]) and max(abs(d_step[0] - stepped_pos[0]), abs(d_step[1] - stepped_pos[1])) <= DOOR_REACH)
                    ):
                        self.faded = True
                        if p_dir in DIRECTIONS:
                            self.fade_direction = p_dir
                    self._invalidate_query_caches()
        for si in range(len(self.segments)):
            if si == 0 or si == self.segment or si in self.merged_into or not self.segments[si]:
                continue
            seg_si = self.segments[si]
            if len(seg_si) > 95 or len(self.visits[si]) > 1:
                continue
            im = np.zeros((144, 160), dtype=np.uint8)
            for (x, y), mc in seg_si.items():
                r = 4 - y
                c = x + 4
                if 0 <= r < 9 and 0 <= c < 10 and mc.pixels is not None:
                    im[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16] = mc.pixels
            if not is_pokedex_or_fullscreen_card_screen(np.stack([im] * 3, axis=-1)):
                continue
            si_steps = [t for t, s, _ in self.trail if s == si]
            if not si_steps:
                continue
            t_min, t_max = min(si_steps), max(si_steps)
            before = [(t, s, p) for t, s, p in self.trail if s != si and t < t_min]
            after = [(t, s, p) for t, s, p in self.trail if s != si and t > t_max]
            target_sp = (after[0][1], after[0][2]) if after else ((before[-1][1], before[-1][2]) if before else None)
            if target_sp is None:
                continue
            target_seg, target_pos = self.resolve(*target_sp)
            self.trail = [
                (t, target_seg, target_pos) if s == si else (t, s, p)
                for t, s, p in self.trail
            ]
            self.naming_queue = [e for e in self.naming_queue if e.get("segment") != si]
            self.segment_info.pop(si, None)
            self.merged_into[si] = (target_seg, target_pos)
            self.segments[si] = {}
            self.visits[si] = Counter()
            if si < len(self.blocked_cells):
                self.blocked_cells[si] = set()
            if si < len(self.blocked_moves):
                self.blocked_moves[si] = {}
            self._clean_warps()
            self._invalidate_query_caches()

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        self.__dict__.setdefault("new_places_by_episode", {})
        self.__dict__.setdefault("_places_before", None)
        self.__dict__.setdefault("_episode_start_step", self.__dict__.get("step", 0))
        self.__dict__.setdefault("exit_tries", {})
        self.__dict__.setdefault("defeats", [])
        self.__dict__.setdefault("defeat_return", None)
        self.__dict__.setdefault("seen_entrances", None)
        self.__dict__.setdefault("exploring_until", None)
        self.__dict__.setdefault("segment_born", 0)
        self.__dict__.setdefault("segment_born_id", len(self.segments) - 1)
        self.__dict__.setdefault("warps", [])
        self.__dict__.setdefault("warp_moves", [None] * len(self.warps))
        self.__dict__.setdefault("in_battle", False)
        self.__dict__.setdefault("battle_place", None)
        self.__dict__.setdefault("battle_start_step", 0)
        self.__dict__.setdefault("last_defeat_battle_start_step", 0)
        self.__dict__.setdefault("since_battle_moved", True)
        self.__dict__.setdefault("fade_direction", None)
        self.__dict__.setdefault("routes", [])
        self.__dict__.setdefault("segment_info", {})
        self.__dict__.setdefault("naming_queue", [])
        self.__dict__.setdefault("merge_verdicts", {})
        self.__dict__.setdefault("ledge_patterns", set())
        self.__dict__.setdefault("survey_aim", None)
        self.__dict__.setdefault("survey_tries", Counter())
        self.__dict__.setdefault("left_ledge_patterns", set())
        self.__dict__.setdefault("walk_patterns", set())
        self.__dict__.setdefault("walked_tiles", {})
        self.__dict__.setdefault("probed", {})
        self.__dict__.setdefault("offered", {})
        self.__dict__.setdefault("offer_episode", 0)
        self.__dict__.setdefault("surf_used", False)
        self.__dict__.setdefault("blocked_cells", [set() for _ in self.segments])
        while len(self.blocked_cells) < len(self.segments):
            self.blocked_cells.append(set())
        self.__dict__.setdefault("blocked_moves", [{} for _ in self.segments])
        while len(self.blocked_moves) < len(self.segments):
            self.blocked_moves.append({})
        self.__dict__.setdefault("healed_shifts", [])
        self._sanitize_post_defeat_state()
        self._sanitize_unplaced_post_warp_state()
        self._heal_post_defeat_shifts()
        for si in range(len(self.segments)):
            self._heal_drift_swaths(si)
        self._heal_aliased_merged_doors()
        self._heal_subcell_merged_overwrites()
        for si in range(len(self.segments)):
            self._heal_visited_ground(si)
        self._heal_aliased_merged_doors()
        self._clean_warps()
        for k in ("_refresh_seg_sigs", "_refresh_known_hashes", "_refresh_global_sig", "_consolidate_sig"):
            self.__dict__.pop(k, None)
        self._invalidate_query_caches()

    def _heal_drift_swaths(self, si: int) -> int:
        seg = self.segments[si] if 0 <= si < len(self.segments) else None
        if not seg or si in self.merged_into:
            return 0
        unique_support: Dict[Cell, int] = {}
        kind_diff_support: Dict[Cell, int] = {}
        onset_steps_by_shift: Dict[Cell, List[Tuple[int, int]]] = {}
        for (x, y), c in seg.items():
            pr = getattr(c, "prior", None)
            if pr is None or len(pr) < 6:
                continue
            pk, pt, ph, pfs, pls, ppix = pr[:6]
            if c.hashes == ph or c.last_seen - int(pls) < 500:
                continue
            matches = []
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    if (dx, dy) == (0, 0) or abs(dx) + abs(dy) > 3:
                        continue
                    nb = seg.get((x + dx, y + dy))
                    if nb is None:
                        continue
                    nb_pr = getattr(nb, "prior", None)
                    nb_ref = None
                    if nb_pr is not None and len(nb_pr) >= 6 and int(nb_pr[4]) <= int(pls) + 500:
                        nb_ref = MapCell(*nb_pr[:6])
                    elif nb.first_seen <= int(pls) + 500:
                        nb_ref = nb
                    if nb_ref is not None and _cells_match(c.hashes, c.pixels, nb_ref):
                        matches.append((dx, dy))
                        if (c.kind != pk or c.tags != pt) and not (len(set(c.hashes)) == 1 and len(set(ph)) == 1):
                            kind_diff_support[(dx, dy)] = kind_diff_support.get((dx, dy), 0) + 1
                            onset_steps_by_shift.setdefault((dx, dy), []).append((int(pls), int(c.last_seen)))
            if len(matches) == 1 and not (len(set(c.hashes)) == 1 and len(set(ph)) == 1):
                d = matches[0]
                unique_support[d] = unique_support.get(d, 0) + 1
        if not kind_diff_support or not unique_support:
            return self._heal_corridor_drift_swaths(si)
        top_kd = sorted(kind_diff_support.items(), key=lambda kv: -kv[1])
        top_uq = sorted(unique_support.items(), key=lambda kv: -kv[1])
        best_d, best_kd = top_kd[0]
        best_uq = unique_support.get(best_d, 0)
        second_kd = top_kd[1][1] if len(top_kd) > 1 else 0
        if not (best_kd >= 15 and best_uq >= 8 and best_kd >= 1.4 * second_kd and best_d == top_uq[0][0]):
            return self._heal_corridor_drift_swaths(si)
        dx, dy = best_d
        pairs = onset_steps_by_shift[best_d]
        ls_vals = sorted(ls for _, ls in pairs)
        t_drift = ls_vals[max(0, len(ls_vals) // 20)] - 50
        t_snap = None
        trail_list = getattr(self, "trail", ())
        for i in range(1, len(trail_list)):
            t0, s0, p0 = trail_list[i - 1]
            t1, s1, p1 = trail_list[i]
            if t1 < t_drift or t1 - t0 > 2:
                continue
            rs0, rp0 = self.resolve(s0, p0)
            rs1, rp1 = self.resolve(s1, p1)
            if rs0 == si and rs1 == si:
                ddx, ddy = rp1[0] - rp0[0], rp1[1] - rp0[1]
                if ddx != 0 and ddy != 0 and ((dx != 0 and ddx == dx) or (dy != 0 and ddy == dy)):
                    t_snap = t1
                    break
        t_end = (t_snap - 1) if t_snap is not None else self.step
        pre_stands: Counter = Counter()
        for t, s, p in trail_list:
            if t < t_drift:
                rs, rp = self.resolve(s, p)
                if rs == si:
                    pre_stands[rp] += 1
        snap_cells = {
            g: MapCell(
                c.kind,
                c.tags,
                c.hashes,
                c.first_seen,
                c.last_seen,
                c.pixels.copy() if c.pixels is not None else None,
                getattr(c, "prior", None),
            )
            for g, c in seg.items()
        }
        restored = set()
        for (x, y), c in snap_cells.items():
            pr = getattr(c, "prior", None)
            if pr is None or len(pr) < 6:
                continue
            pk, pt, ph, pfs, pls, ppix = pr[:6]
            if c.hashes == ph:
                continue
            nb = snap_cells.get((x + dx, y + dy))
            matched_shift = False
            if nb is not None:
                nb_pr = getattr(nb, "prior", None)
                nb_p = MapCell(*nb_pr[:6]) if (nb_pr is not None and len(nb_pr) >= 6) else None
                if _cells_match(c.hashes, c.pixels, nb) or (nb_p is not None and _cells_match(c.hashes, c.pixels, nb_p)):
                    matched_shift = True
            if int(pls) < t_drift and (t_drift <= c.last_seen <= t_end or matched_shift):
                seg[(x, y)] = MapCell(pk, pt, ph, pfs, int(pls), ppix)
                restored.add((x, y))
        projected = 0
        projected_doors: Dict[Cell, Cell] = {}
        for (x, y), c in snap_cells.items():
            if not (t_drift <= c.last_seen <= t_end):
                continue
            dst = (x + dx, y + dy)
            if is_door(c) and c.first_seen >= t_drift and (x, y) not in restored:
                dst_pre = snap_cells.get(dst)
                has_pre_support = (
                    (dst_pre is not None and dst_pre.first_seen < t_drift)
                    or pre_stands.get((dst[0], dst[1] - 1), 0) > pre_stands.get((x, y - 1), 0)
                )
                if not has_pre_support:
                    continue
            pr = getattr(c, "prior", None)
            was_shifted_obs = (x, y) in restored or c.first_seen >= t_drift or (pr is not None and c.hashes != pr[2])
            if not was_shifted_obs:
                continue
            if dst in restored:
                continue
            c_dst = seg.get(dst)
            if c_dst is not None and c_dst.last_seen > t_end:
                if is_door(c) and is_door(c_dst):
                    projected_doors[(x, y)] = dst
                continue
            if c_dst is not None and is_door(c_dst) and not is_door(c):
                continue
            if c_dst is None and (x, y) not in restored:
                continue
            if (
                c_dst is None
                or c_dst.first_seen >= t_drift
                or (is_door(c) and not is_door(c_dst))
                or (c.kind in (LEDGE, LEDGE_LEFT) and c_dst.kind == WALKABLE and c_dst.last_seen >= t_drift)
            ):
                first_s = min(c_dst.first_seen, c.first_seen) if c_dst is not None else c.first_seen
                seg[dst] = MapCell(c.kind, c.tags, c.hashes, first_s, c.last_seen, c.pixels)
                projected += 1
                if is_door(c):
                    projected_doors[(x, y)] = dst
        warp_pts_in_si = {
            self.resolve(s, p)[1]
            for _, wa, pa, wb, pb in self.warps
            for s, p in ((wa, pa), (wb, pb))
            if self.resolve(s, (0, 0))[0] == si and self.resolve(wa, (0, 0))[0] != self.resolve(wb, (0, 0))[0]
        }
        for pw in warp_pts_in_si:
            cw = seg.get(pw)
            if cw is not None and not is_door(cw) and self._door_at(si, pw) == pw:
                dst_w = (pw[0] + dx, pw[1] + dy)
                c_dst_w = seg.get(dst_w)
                if (
                    c_dst_w is not None
                    and pre_stands.get((dst_w[0], dst_w[1] - 1), 0) > pre_stands.get((pw[0], pw[1] - 1), 0)
                ):
                    if not is_door(c_dst_w):
                        seg[dst_w] = MapCell(
                            WALKABLE, ("entrance",), c_dst_w.hashes, c_dst_w.first_seen, c_dst_w.last_seen, c_dst_w.pixels
                        )
                    projected_doors[pw] = dst_w
        for src_d, dst_d in projected_doors.items():
            self.warps = [
                (
                    t,
                    (si if self.resolve(a, pa)[0] == si and self._door_at(si, self.resolve(a, pa)[1]) == src_d else a),
                    (dst_d if self.resolve(a, pa)[0] == si and self._door_at(si, self.resolve(a, pa)[1]) == src_d else pa),
                    (si if self.resolve(b, pb)[0] == si and self._door_at(si, self.resolve(b, pb)[1]) == src_d else b),
                    (dst_d if self.resolve(b, pb)[0] == si and self._door_at(si, self.resolve(b, pb)[1]) == src_d else pb),
                )
                for t, a, pa, b, pb in self.warps
            ]
            if src_d in seg and is_door(seg[src_d]):
                nb_grounds = [
                    seg[nb]
                    for ox, oy in DIRECTIONS.values()
                    for nb in [(src_d[0] + ox, src_d[1] + oy)]
                    if nb in seg and seg[nb].kind == WALKABLE and not is_door(seg[nb])
                ]
                if nb_grounds:
                    ref = nb_grounds[0]
                    seg[src_d] = MapCell(WALKABLE, ("ground",), ref.hashes, ref.first_seen, ref.last_seen, ref.pixels)
        if t_snap is None and self.segment == si and self.pos is not None:
            old_pos = self.pos
            self.pos = (self.pos[0] + dx, self.pos[1] + dy)
            if getattr(self, "_anchor_place", None) is not None and self._anchor_place[0] == si:
                ap = self._anchor_place[1]
                self._anchor_place = (si, (ap[0] + dx, ap[1] + dy))
            self.__dict__.setdefault("healed_shifts", [])
            self.healed_shifts.append({
                "segment": si,
                "from_step": t_drift,
                "to_step": self.step,
                "ox": dx,
                "oy": dy,
                "old_pos": old_pos,
                "new_pos": self.pos,
            })
        if t_snap is None and trail_list:
            self.trail = [
                (t, si, (self.resolve(s, p)[1][0] + dx, self.resolve(s, p)[1][1] + dy))
                if (t_drift <= t <= t_end and self.resolve(s, (0, 0))[0] == si)
                else (t, s, p)
                for t, s, p in trail_list
            ]
        return len(restored) + projected

    def _heal_corridor_drift_swaths(self, si: int) -> int:
        seg = self.segments[si] if 0 <= si < len(self.segments) else None
        if not seg or si in self.merged_into:
            return 0
        best_shift = None
        best_pair = None
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                if (dx, dy) == (0, 0) or abs(dx) + abs(dy) > 3:
                    continue
                aliased_doors = []
                overwritten_doors = []
                for (x, y), c in seg.items():
                    pr = getattr(c, "prior", None)
                    if pr is None or len(pr) < 6:
                        continue
                    pk, pt, ph, pfs, pls, ppix = pr[:6]
                    if pt == ("player",):
                        continue
                    pr_cell = MapCell(pk, pt, ph, pfs, int(pls), ppix)
                    if is_door(c) and not is_door(pr_cell):
                        nb = seg.get((x + dx, y + dy))
                        if (
                            nb is not None
                            and is_door(nb)
                            and nb.first_seen <= int(pls)
                            and _cells_match(c.hashes, c.pixels, nb)
                        ):
                            aliased_doors.append(((x, y), int(pls), int(c.last_seen), pr_cell, nb))
                    elif not is_door(c) and is_door(pr_cell):
                        nb_rev = seg.get((x - dx, y - dy))
                        if nb_rev is not None and is_door(nb_rev) and _cells_match(ph, ppix, nb_rev):
                            overwritten_doors.append(((x, y), int(pls), int(c.last_seen), pr_cell, nb_rev))
                if aliased_doors and overwritten_doors:
                    score = (len(aliased_doors) + len(overwritten_doors), -abs(dx) - abs(dy))
                    if best_shift is None or score > best_shift[0]:
                        best_shift = (score, (dx, dy))
                        best_pair = (aliased_doors, overwritten_doors)
        if best_shift is None or best_pair is None:
            return 0
        dx, dy = best_shift[1]
        aliased_doors, overwritten_doors = best_pair
        t_drift = max(pls for _, pls, _, _, _ in aliased_doors + overwritten_doors)
        ref_door = aliased_doors[0][4]
        ref_wall = aliased_doors[0][3]
        snap_cells = {
            g: MapCell(
                c.kind,
                c.tags,
                c.hashes,
                c.first_seen,
                c.last_seen,
                c.pixels.copy() if c.pixels is not None else None,
                getattr(c, "prior", None),
            )
            for g, c in seg.items()
        }
        door_rows = {g[1] for g, _, _, _, _ in aliased_doors + overwritten_doors}
        door_cols = {g[0] for g, _, _, _, _ in aliased_doors + overwritten_doors}
        for wt, wa, pa, wb, pb in self.warps:
            if wt < t_drift:
                continue
            for s_w, p_w in ((wa, pa), (wb, pb)):
                rs_w, rp_w = self.resolve(s_w, p_w)
                if rs_w == si and rp_w in snap_cells and not is_door(snap_cells[rp_w]):
                    if (dy == 0 and rp_w[1] in door_rows) or (dx == 0 and rp_w[0] in door_cols):
                        cw = snap_cells[rp_w]
                        snap_cells[rp_w] = MapCell(
                            ref_door.kind,
                            ref_door.tags,
                            ref_door.hashes,
                            cw.first_seen,
                            cw.last_seen,
                            ref_door.pixels.copy() if ref_door.pixels is not None else None,
                        )
        restored = set()
        for (x, y), c in snap_cells.items():
            if c.first_seen >= t_drift:
                continue
            pr = getattr(c, "prior", None)
            if pr is not None and len(pr) >= 6:
                pk, pt, ph, pfs, pls, ppix = pr[:6]
                if pt != ("player",) and int(pls) <= t_drift and c.hashes != ph:
                    seg[(x, y)] = MapCell(pk, pt, ph, pfs, int(pls), ppix)
                    restored.add((x, y))
        for g_ov, pls, _ls, _pr_cell, _ in overwritten_doors:
            g_rev = (g_ov[0] - dx, g_ov[1] - dy)
            c_ov_cur = snap_cells.get(g_ov)
            c_rev_cur = snap_cells.get(g_rev)
            if c_rev_cur is not None and c_rev_cur.first_seen < t_drift:
                wall_src = c_ov_cur if (c_ov_cur is not None and not is_door(c_ov_cur)) else ref_wall
                seg[g_rev] = MapCell(
                    wall_src.kind,
                    wall_src.tags,
                    wall_src.hashes,
                    c_rev_cur.first_seen,
                    min(int(pls), c_rev_cur.last_seen),
                    wall_src.pixels.copy() if wall_src.pixels is not None else None,
                )
                restored.add(g_rev)
        for g, c in snap_cells.items():
            if c.first_seen >= t_drift:
                seg.pop(g, None)
        projected = 0
        for (x, y), c in sorted(snap_cells.items(), key=lambda kv: (kv[1].first_seen, kv[1].last_seen)):
            if c.last_seen < t_drift:
                continue
            dst = (x + dx, y + dy)
            c_dst = seg.get(dst)
            if c_dst is not None and c_dst.first_seen < t_drift:
                continue
            first_s = min(c_dst.first_seen, c.first_seen) if c_dst is not None else max(t_drift, c.first_seen)
            seg[dst] = MapCell(
                c.kind,
                c.tags,
                c.hashes,
                first_s,
                c.last_seen,
                c.pixels.copy() if c.pixels is not None else None,
            )
            projected += 1
        new_warps = []
        for wt, wa, pa, wb, pb in self.warps:
            if wt >= t_drift:
                ra, rpa = self.resolve(wa, pa)
                rb, rpb = self.resolve(wb, pb)
                if ra == si:
                    pa_s = (rpa[0] + dx, rpa[1] + dy)
                    d_pa = self._door_at(si, pa_s)
                    if d_pa in seg and is_door(seg[d_pa]) and max(abs(d_pa[0] - pa_s[0]), abs(d_pa[1] - pa_s[1])) <= 1:
                        pa_s = d_pa
                    wa, pa = si, pa_s
                if rb == si:
                    pb_s = (rpb[0] + dx, rpb[1] + dy)
                    d_pb = self._door_at(si, pb_s)
                    if d_pb in seg and is_door(seg[d_pb]) and max(abs(d_pb[0] - pb_s[0]), abs(d_pb[1] - pb_s[1])) <= 1:
                        pb_s = d_pb
                    wb, pb = si, pb_s
            new_warps.append((wt, wa, pa, wb, pb))
        self.warps = new_warps
        trail_list = getattr(self, "trail", ())
        if trail_list:
            self.trail = [
                (t, si, (self.resolve(s, p)[1][0] + dx, self.resolve(s, p)[1][1] + dy))
                if (t >= t_drift and self.resolve(s, (0, 0))[0] == si)
                else (t, s, p)
                for t, s, p in trail_list
            ]
            new_visits: Counter = Counter()
            si_pts = [self.resolve(s, p)[1] for _, s, p in self.trail if self.resolve(s, (0, 0))[0] == si]
            for idx, p1 in enumerate(si_pts):
                new_visits[p1] += 1
                if idx > 0:
                    p0 = si_pts[idx - 1]
                    ddx, ddy = p1[0] - p0[0], p1[1] - p0[1]
                    dist = abs(ddx) + abs(ddy)
                    if (ddx == 0) != (ddy == 0) and 1 < dist <= MAX_STEP_FILL:
                        sx = (ddx > 0) - (ddx < 0)
                        sy = (ddy > 0) - (ddy < 0)
                        for k in range(1, dist):
                            mid = (p0[0] + sx * k, p0[1] + sy * k)
                            c_mid = seg.get(mid)
                            if c_mid is None or c_mid.kind != BLOCKED:
                                new_visits[mid] += 1
            if si < len(self.visits):
                self.visits[si] = new_visits
        if self.segment == si and self.pos is not None:
            old_pos = self.pos
            self.pos = (self.pos[0] + dx, self.pos[1] + dy)
            if getattr(self, "_anchor_place", None) is not None and self._anchor_place[0] == si:
                ap = self._anchor_place[1]
                self._anchor_place = (si, (ap[0] + dx, ap[1] + dy))
            self.__dict__.setdefault("healed_shifts", [])
            self.healed_shifts.append({
                "segment": si,
                "from_step": t_drift,
                "to_step": self.step,
                "ox": dx,
                "oy": dy,
                "old_pos": old_pos,
                "new_pos": self.pos,
            })
        self._invalidate_query_caches()
        return len(restored) + projected

    def _is_traversed_dark_walkway_cell(self, si: int, pos: Cell, mc: Optional[MapCell] = None) -> bool:
        if self.info(si).kind == OUTDOORS:
            return False
        seg = self.segments[si] if 0 <= si < len(self.segments) else None
        if not seg:
            return False
        seg_blocked = self.blocked_cells[si] if si < len(self.blocked_cells) else set()
        if pos in seg_blocked:
            return False
        c = seg.get(pos) if mc is None else mc
        if c is None or is_door(c):
            return False
        if set(c.tags or ()) & {"sign", "interactable object", "pc", "water", "ledge", "right_ledge", "left_ledge", "item", "npc"}:
            return False
        if c.pixels is None or getattr(c.pixels, "shape", None) != (16, 16):
            return False
        if int(c.pixels[:12, :].min()) != int(c.pixels[:12, :].max()):
            return False
        return "ground" in (c.tags or ()) or int(c.pixels[:12, :].max()) > 0

    def _heal_visited_ground(self, si: int) -> int:
        seg = self.segments[si] if 0 <= si < len(self.segments) else None
        if not seg or si >= len(self.visits):
            return 0
        seg_blocked = self.blocked_cells[si] if si < len(self.blocked_cells) else set()
        for _, t_si, t_pos in getattr(self, "trail", ()):
            rs, rp = self.resolve(t_si, t_pos)
            if rs != si or rp in seg_blocked or self.visits[si].get(rp, 0) > 0:
                continue
            mc = seg.get(rp)
            if mc is not None and not is_door(mc) and (
                mc.kind in (WALKABLE, UNKNOWN)
                or "ground" in mc.tags
                or self._can_learn_walkable(mc.tags, mc.hashes, mc.pixels)
                or self._is_traversed_dark_walkway_cell(si, rp, mc)
            ):
                self.visits[si][rp] = 1
        restored = 0
        trail_list = getattr(self, "trail", ())
        for idx in range(1, len(trail_list)):
            t0, s0, p0 = trail_list[idx - 1]
            t1, s1, p1 = trail_list[idx]
            if t1 - t0 != 1:
                continue
            rs0, rp0 = self.resolve(s0, p0)
            rs1, rp1 = self.resolve(s1, p1)
            if rs0 != si or rs1 != si:
                continue
            dx = rp1[0] - rp0[0]
            dy = rp1[1] - rp0[1]
            dist = abs(dx) + abs(dy)
            if (dx == 0) == (dy == 0) or not (1 < dist <= MAX_STEP_FILL):
                continue
            c0, c1 = seg.get(rp0), seg.get(rp1)
            if c0 is None or c1 is None:
                continue

            def _is_blocked_ground_cell(pos: Cell) -> bool:
                mc = seg.get(pos)
                return (
                    mc is not None
                    and "ground" in (mc.tags or ())
                    and "obstacle" not in (mc.tags or ())
                    and not bool(set(mc.tags or ()) & DOOR_TAGS)
                    and self._can_learn_walkable(mc.tags, mc.hashes, mc.pixels)
                )

            def _span_cell_ok(pos: Cell) -> bool:
                mc = seg.get(pos)
                if mc is None:
                    return False
                if mc.kind == WALKABLE or _is_blocked_ground_cell(pos):
                    return True
                pr = getattr(mc, "prior", None)
                return (
                    pr is not None
                    and len(pr) >= 6
                    and pr[0] == WALKABLE
                    and "ground" in (pr[1] or ())
                    and not bool(set(pr[1] or ()) & DOOR_TAGS)
                )

            if not ((c0.kind == WALKABLE and _span_cell_ok(rp1)) or (c1.kind == WALKABLE and _span_cell_ok(rp0))):
                continue
            sx = (dx > 0) - (dx < 0)
            sy = (dy > 0) - (dy < 0)
            span = [(rp0[0] + sx * i, rp0[1] + sy * i) for i in range(dist + 1)]
            if any(seg.get(m) is None or (m in seg_blocked and not _is_blocked_ground_cell(m)) for m in span):
                continue
            non_ok = [m for m in span if not _span_cell_ok(m)]
            if len(non_ok) > 1:
                continue
            if len(non_ok) == 1:
                m_bad = non_ok[0]
                mc_bad = seg.get(m_bad)
                if (
                    m_bad in (rp0, rp1)
                    or c0.kind != WALKABLE
                    or c1.kind != WALKABLE
                    or mc_bad is None
                    or is_door(mc_bad)
                    or "water" in mc_bad.tags
                    or mc_bad.first_seen <= t1
                ):
                    continue
            ref_span_ground = c0 if (c0.kind == WALKABLE and not is_door(c0)) else (c1 if (c1.kind == WALKABLE and not is_door(c1)) else None)
            for mid in span:
                mc = seg.get(mid)
                if mid in seg_blocked and _is_blocked_ground_cell(mid):
                    seg_blocked.discard(mid)
                    self._clear_blocked_moves_to(si, mid)
                if mc is not None and mc.kind == BLOCKED:
                    pr = getattr(mc, "prior", None)
                    if (
                        pr is not None
                        and len(pr) >= 6
                        and pr[0] == WALKABLE
                        and "ground" in (pr[1] or ())
                        and not bool(set(pr[1] or ()) & DOOR_TAGS)
                    ):
                        pk, pt, ph, pfs, pls, ppix = pr[:6]
                        seg[mid] = MapCell(pk, pt, ph, pfs, pls, ppix)
                        restored += 1
                    elif _is_blocked_ground_cell(mid):
                        mc.kind = WALKABLE
                        self._learn_walkable(mc)
                        restored += 1
                    elif ref_span_ground is not None and mid not in (rp0, rp1) and mc.first_seen > t1:
                        seg[mid] = MapCell(
                            WALKABLE,
                            ("ground",),
                            ref_span_ground.hashes,
                            min(mc.first_seen, t1),
                            mc.last_seen,
                            ref_span_ground.pixels,
                        )
                        restored += 1
                if self.visits[si].get(mid, 0) == 0:
                    self.visits[si][mid] = 1
        for (lx, ly1), lc1 in list(seg.items()):
            if lc1.kind != LEDGE:
                continue
            for ldy in range(-DOOR_SNAP_REACH, DOOR_SNAP_REACH + 1):
                if ldy == 0:
                    continue
                ly2 = ly1 + ldy
                lc2 = seg.get((lx, ly2))
                if lc2 is None or lc2.kind == LEDGE:
                    continue
                lpr2 = getattr(lc2, "prior", None)
                if lpr2 is None or len(lpr2) < 5 or lpr2[0] != LEDGE:
                    continue
                pls2 = int(lpr2[4])
                for lox in (-1, 1):
                    nb_old = seg.get((lx + lox, ly2))
                    nb_new = seg.get((lx + lox, ly1))
                    if (
                        nb_old is not None
                        and nb_old.kind == LEDGE
                        and nb_old.last_seen <= pls2
                        and nb_new is not None
                        and nb_new.kind == WALKABLE
                        and nb_new.last_seen <= pls2
                    ):
                        seg[(lx + lox, ly1)] = MapCell(
                            nb_old.kind, nb_old.tags, nb_old.hashes, nb_new.first_seen, lc1.last_seen, nb_old.pixels
                        )
                        seg[(lx + lox, ly2)] = MapCell(
                            nb_new.kind, nb_new.tags, nb_new.hashes, nb_old.first_seen, lc1.last_seen, nb_new.pixels
                        )
                        restored += 1
        stand_counts: Counter = Counter()
        for _, t_si, t_pos in trail_list:
            rs_t, rp_t = self.resolve(t_si, t_pos)
            if rs_t == si:
                stand_counts[rp_t] += 1
        for d_pos, dc in list(seg.items()):
            if not is_door(dc):
                continue
            south = (d_pos[0], d_pos[1] - 1)
            cs = seg.get(south)
            if (
                cs is not None
                and cs.kind == BLOCKED
                and not is_door(cs)
                and south not in seg_blocked
                and stand_counts.get(south, 0) >= 2
            ):
                nb_grounds = [
                    seg[nb]
                    for ox, oy in DIRECTIONS.values()
                    for nb in [(south[0] + ox, south[1] + oy)]
                    if nb in seg and seg[nb].kind == WALKABLE and not is_door(seg[nb])
                ]
                if nb_grounds:
                    ref = nb_grounds[0]
                    seg[south] = MapCell(WALKABLE, ("ground",), ref.hashes, cs.first_seen, cs.last_seen, ref.pixels)
                    self.visits[si][south] = max(1, self.visits[si].get(south, 0))
                    restored += 1
        if self.info(si).kind != OUTDOORS and len(trail_list) >= 2:
            warp_steps = {wt for wt, _, _, _, _ in getattr(self, "warps", ())}
            defeat_steps = {int(d.get("step", 0)) for d in getattr(self, "defeats", ())}
            res_trail = [(t, *self.resolve(s, p)) for t, s, p in trail_list]
            for idx in range(1, len(res_trail)):
                t0, rs0, rp0 = res_trail[idx - 1]
                t1, rs1, rp1 = res_trail[idx]
                if rs0 != si or rs1 != si or rp0 == rp1:
                    continue
                if any(t0 < wt <= t1 for wt in warp_steps) or any(t0 < dt <= t1 for dt in defeat_steps):
                    continue
                dx = rp1[0] - rp0[0]
                dy = rp1[1] - rp0[1]
                dist = abs(dx) + abs(dy)
                if not (1 < dist <= 6):
                    continue
                if not (self._is_traversed_dark_walkway_cell(si, rp0) and self._is_traversed_dark_walkway_cell(si, rp1)):
                    continue
                sx = (dx > 0) - (dx < 0)
                sy = (dy > 0) - (dy < 0)
                chosen_span: List[Cell] = []
                if dx == 0 or dy == 0:
                    span = [(rp0[0] + sx * k, rp0[1] + sy * k) for k in range(dist + 1)]
                    if all(self._is_traversed_dark_walkway_cell(si, m) for m in span):
                        chosen_span = span
                else:
                    path_xy = (
                        [(rp0[0] + sx * k, rp0[1]) for k in range(abs(dx) + 1)]
                        + [(rp1[0], rp0[1] + sy * k) for k in range(1, abs(dy) + 1)]
                    )
                    path_yx = (
                        [(rp0[0], rp0[1] + sy * k) for k in range(abs(dy) + 1)]
                        + [(rp0[0] + sx * k, rp1[1]) for k in range(1, abs(dx) + 1)]
                    )
                    xy_ok = all(self._is_traversed_dark_walkway_cell(si, m) for m in path_xy)
                    yx_ok = all(self._is_traversed_dark_walkway_cell(si, m) for m in path_yx)
                    if xy_ok and not yx_ok:
                        chosen_span = path_xy
                    elif yx_ok and not xy_ok:
                        chosen_span = path_yx
                    elif xy_ok:
                        chosen_span = path_xy
                for mid in chosen_span:
                    mc_mid = seg.get(mid)
                    if mc_mid is not None and mc_mid.kind == BLOCKED:
                        mc_mid.kind = WALKABLE
                        mc_mid.tags = ("ground",)
                        restored += 1
                    if self.visits[si].get(mid, 0) == 0:
                        self.visits[si][mid] = 1
        if not self.visits[si]:
            return restored
        for g, cnt in self.visits[si].items():
            if cnt <= 0 or g in seg_blocked:
                continue
            c = seg.get(g)
            if (
                c is not None
                and c.kind == BLOCKED
                and not is_door(c)
                and (
                    (
                        "ground" in c.tags
                        and "obstacle" not in c.tags
                        and self._can_learn_walkable(c.tags, c.hashes, c.pixels)
                    )
                    or self._is_traversed_dark_walkway_cell(si, g, c)
                )
                and not (set(c.tags) & {"sign", "interactable object", "pc", "water", "ledge", "right_ledge", "left_ledge"})
            ):
                c.kind = WALKABLE
                c.tags = ("ground",)
                restored += 1
            elif (
                c is not None
                and c.kind == OCCUPIED
                and "ground" in c.tags
                and getattr(c, "prior", None) is not None
                and c.prior[0] == WALKABLE
            ):
                c.kind = WALKABLE
                c.tags = tuple(t for t in c.tags if t != "npc") or ("ground",)
                restored += 1
        if 0 <= si < len(getattr(self, "blocked_moves", ())):
            seg_moves = self.blocked_moves[si]
            for b_pos in list(seg_moves):
                kept_dirs = {
                    d for d in seg_moves[b_pos]
                    if d in DIRECTIONS
                    and (
                        (b_pos[0] + DIRECTIONS[d][0], b_pos[1] + DIRECTIONS[d][1]) in seg_blocked
                        or not self._is_uniform_walk_pattern_cell(
                            seg.get((b_pos[0] + DIRECTIONS[d][0], b_pos[1] + DIRECTIONS[d][1]))
                        )
                    )
                }
                if kept_dirs:
                    seg_moves[b_pos] = kept_dirs
                else:
                    seg_moves.pop(b_pos, None)
        if self.info(si).kind != OUTDOORS:
            return restored
        seen_box = {
            (vx + lx, vy + ly)
            for (vx, vy) in self.visits[si]
            for lx in range(-4, 6)
            for ly in range(-4, 5)
        }
        for _ in range(2):
            added_pass = 0
            for g in sorted(seen_box):
                if g in seg or g in seg_blocked:
                    continue
                nbrs = [seg.get((g[0] + dx, g[1] + dy)) for dx, dy in DIRECTIONS.values()]
                walkable_nbrs = sum(1 for c in nbrs if c is not None and c.kind == WALKABLE)
                mapped_nbrs = sum(1 for c in nbrs if c is not None)
                if walkable_nbrs >= 2 and mapped_nbrs >= 3:
                    seg[g] = MapCell(WALKABLE, ("ground",), (None, None, None, None), self.step, self.step, None)
                    restored += 1
                    added_pass += 1
            if not added_pass:
                break
        return restored

    @staticmethod
    def _can_learn_walkable(
        tags: Iterable[str],
        hashes: Optional[Tuple[Optional[str], ...]] = None,
        pixels: Optional[np.ndarray] = None,
        quarter_tags: Optional[Dict[str, str]] = None,
        quarter_descriptions: Optional[Dict[str, Optional[str]]] = None,
        quarter_images: Optional[Dict[str, Optional[np.ndarray]]] = None,
    ) -> bool:
        return is_walkable_pattern_learnable(
            tags,
            hashes=hashes,
            pixels=pixels,
            quarter_tags=quarter_tags,
            quarter_descriptions=quarter_descriptions,
            quarter_images=quarter_images,
        )

    def _classify(self, tags: Iterable[str], hashes: Tuple[Optional[str], ...]) -> str:
        tag_set = set(tags)
        kind = classify(tag_set)
        if kind == BLOCKED and hashes in self.ledge_patterns:
            return LEDGE
        if kind == BLOCKED and hashes in self.left_ledge_patterns:
            return LEDGE_LEFT
        if kind == BLOCKED and hashes in self.walk_patterns and self._can_learn_walkable(tag_set, hashes):
            return WALKABLE
        return kind

    def _note_walked_cells(self, base_pos: Cell, delta: Cell, reported: Optional[int]) -> None:
        lookup = getattr(self, "_tile_lookup", None)
        dist = abs(delta[0]) + abs(delta[1])
        if not lookup or self.anchor is None or (delta[0] == 0) == (delta[1] == 0) or dist > MAX_STEP_FILL:
            return
        sx = (delta[0] > 0) - (delta[0] < 0)
        sy = (delta[1] > 0) - (delta[1] < 0)
        pieces = dict(_local_cells(self.anchor))
        for i in (range(1, dist + 1) if dist == (reported or 1) else (dist,)):
            piece = pieces.get((sx * i, sy * i))
            if piece is None:
                continue
            place = (self.segment, (base_pos[0] + sx * i, base_pos[1] + sy * i))
            for tile_hash in set(self._cell_hashes(split_quarters(piece))):
                tile = lookup.get(tile_hash)
                if tile is None or is_solid_shade_piece(getattr(tile, "image", None)):
                    continue
                tag = self._normalized_tile_tag(tile_hash, tile)
                if tag not in WALKED_RELABEL_TAGS or (tag == "water" and self.surf_used):
                    continue
                self.walked_tiles.setdefault(tile_hash, set()).add(place)
        self._relabel_walked_tiles(lookup)

    def note_probe(self, place: Tuple[int, Cell], direction: str) -> None:
        if direction not in DIRECTIONS:
            return
        segment, pos = self.resolve(*place)
        dx, dy = DIRECTIONS[direction]
        self.probed.setdefault(segment, set()).add((pos[0] + dx, pos[1] + dy))

    def untried_objects(self, limit: int = UNTRIED_OBJECTS_SHOWN, register: bool = False) -> List[Cell]:
        seg = self.segments[self.segment]
        if not seg or self.pos is None:
            return []
        probed = self.probed.get(self.segment, set())
        reachable = self.reachable_cells(self.segment)
        counts = Counter(c.hashes for c in seg.values())
        found = []
        for cell, c in seg.items():
            if (c.kind != BLOCKED or is_door(c) or "npc" in (c.tags or ()) or None in c.hashes
                    or counts[c.hashes] > RARE_PATTERN_CELLS
                    or c.pixels is None or int(c.pixels.min()) == int(c.pixels.max())):
                continue
            around = [(cell[0] + dx, cell[1] + dy) for dx, dy in DIRECTIONS.values()]
            if cell in probed or any(near in probed for near in around):
                continue
            if any(near in reachable for near in around):
                found.append(cell)
        offered = self.offered.setdefault(self.segment, {})
        found = [cell for cell in found if offered.get(cell, self.offer_episode) >= self.offer_episode]
        found.sort(key=lambda cell: (cell not in offered, abs(cell[0] - self.pos[0]) + abs(cell[1] - self.pos[1])))
        room = max(0, UNTRIED_OFFERS_PER_AREA - sum(1 for cell in offered if cell not in found))
        found = found[:min(limit, room)]
        if register:
            for cell in found:
                offered.setdefault(cell, self.offer_episode)
        return found

    def _relabel_walked_tiles(self, lookup: Dict[str, Any]) -> None:
        relabelled = 0
        for tile_hash, places in self.walked_tiles.items():
            tile = lookup.get(tile_hash)
            if tile is not None and len(places) >= WALKED_CELLS_NEEDED and tile.description != WALKED_GROUND:
                tile.tag, tile.description = "ground", WALKED_GROUND
                relabelled += 1
        if relabelled:
            self.stats["walked_tiles_relabelled"] += relabelled
            self._refresh_global_sig = None
            self._refresh_seg_sigs = None

    def _learn_walkable(self, cell: "MapCell") -> int:
        pattern = cell.hashes
        if any(h is None for h in pattern) or not self._can_learn_walkable(cell.tags, pattern, cell.pixels):
            return 0
        self.ledge_patterns.discard(pattern)
        self.left_ledge_patterns.discard(pattern)
        relabelled = 0
        if pattern not in self.walk_patterns:
            self.walk_patterns.add(pattern)
            for si_other, other in enumerate(self.segments):
                seg_blk = self.blocked_cells[si_other] if si_other < len(self.blocked_cells) else set()
                for g_other, c in other.items():
                    if g_other not in seg_blk and c.kind == BLOCKED and c.hashes == pattern:
                        c.kind = WALKABLE
                        relabelled += 1
            self.stats["walk_patterns_learned"] += 1
            self.stats["walk_cells_relabelled"] += relabelled
        elif cell.kind == BLOCKED:
            cell.kind = WALKABLE
            relabelled += 1
        return relabelled

    def _learn_ledges(self, start: Cell, end: Cell, direction: Optional[str]) -> int:
        # a move down or left across exactly one cell mapped as blocked went over a ledge
        seg = self.segments[self.segment]
        if direction == "down" and start[0] == end[0] and start[1] - end[1] >= 2:
            path = [seg.get((start[0], y)) for y in range(start[1] - 1, end[1] - 1, -1)]
            target_set, target_kind = self.ledge_patterns, LEDGE
        elif direction == "left" and start[1] == end[1] and start[0] - end[0] >= 2:
            path = [seg.get((x, start[1])) for x in range(start[0] - 1, end[0] - 1, -1)]
            target_set, target_kind = self.left_ledge_patterns, LEDGE_LEFT
        else:
            return 0
        blocked = [i for i, c in enumerate(path) if c is not None and c.kind == BLOCKED]
        # the hop lands on the cell after the ledge, so the ledge is never the last cell of the move
        if len(blocked) != 1 or blocked[0] == len(path) - 1:
            return 0
        pattern = path[blocked[0]].hashes
        if any(h is None for h in pattern) or pattern in target_set:
            return 0
        target_set.add(pattern)
        self.walk_patterns.discard(pattern)
        relabelled = 0
        for other in self.segments:
            for c in other.values():
                if c.kind == BLOCKED and c.hashes == pattern:
                    c.kind = target_kind
                    relabelled += 1
        self.stats["ledges_learned"] += 1
        self.stats["ledge_cells_relabelled"] += relabelled
        return relabelled

    def record_blocked_step(
        self,
        direction: Optional[str] = None,
        cell: Optional[Cell] = None,
        source_cell: Optional[Cell] = None,
    ) -> Optional[Cell]:
        if not self.current or self.pos is None:
            return None
        while len(self.blocked_cells) <= self.segment:
            self.blocked_cells.append(set())
        while len(self.blocked_moves) <= self.segment:
            self.blocked_moves.append({})
        src = self.pos if source_cell is None else source_cell
        if cell is None:
            if direction not in DIRECTIONS:
                return None
            dx, dy = DIRECTIONS[direction]
            target = (src[0] + dx, src[1] + dy)
        else:
            target = cell
            if direction not in DIRECTIONS and src is not None:
                for d_name, (dx, dy) in DIRECTIONS.items():
                    if (src[0] + dx, src[1] + dy) == target:
                        direction = d_name
                        break
        if target == self.pos and source_cell is None:
            return None
        seg = self.segments[self.segment]
        c = seg.get(target)
        if c is not None and (is_door(c) or c.kind in (LEDGE, LEDGE_LEFT)):
            return None
        if self._is_uniform_walk_pattern_cell(c) and target not in self.blocked_cells[self.segment]:
            return None
        if self.visits[self.segment].get(target, 0) > 0:
            if (
                c is None
                or not c.hashes
                or len(c.hashes) != 4
                or None in c.hashes
                or (
                    ("obstacle" not in (c.tags or ()) or c.hashes in self.walk_patterns)
                    and self._can_learn_walkable(c.tags, c.hashes, c.pixels)
                )
            ):
                if c is not None and c.kind == WALKABLE and "obstacle" not in (c.tags or ()):
                    self._learn_walkable(c)
                return None
            self.visits[self.segment].pop(target, None)
        if direction in DIRECTIONS and src is not None and (c is None or c.kind != OCCUPIED):
            self.blocked_moves[self.segment].setdefault(src, set()).add(direction)
        self.blocked_cells[self.segment].add(target)
        if c is not None and c.kind == WALKABLE:
            c.kind = BLOCKED
            self.stats["empirical_blocked_cells"] += 1
        return target

    def record_interaction_outcome(
        self,
        direction: Optional[str],
        dialogue_text: Optional[str] = None,
        *,
        did_nothing: bool = False,
        tile_recognizer: Optional[Any] = None,
    ) -> bool:
        if not self.current or self.pos is None or direction not in DIRECTIONS:
            return False
        dx, dy = DIRECTIONS[direction]
        target = (self.pos[0] + dx, self.pos[1] + dy)
        seg = self.segments[self.segment]
        c = seg.get(target)
        if c is None:
            return False
        tile_lookup = (
            getattr(tile_recognizer, "_by_hash", None)
            if tile_recognizer is not None
            else getattr(self, "_tile_lookup", None)
        )
        text = (dialogue_text or "").strip()
        if SURF_TEXT.search(text):
            self.surf_used = True
        if text and self.GUARD_REFUSAL_DIALOGUE_PATTERN.search(text):
            self.record_guarded_chokepoint(target=target)
        if text and re.search(r"\bfruit[-\s]*bearing\s+tree\b", text, re.IGNORECASE):
            c.kind = BLOCKED
            c.tags = ("obstacle",)
            if isinstance(tile_lookup, dict) and c.hashes:
                for qh in c.hashes:
                    t = tile_lookup.get(qh)
                    if t is not None:
                        t.tag = "obstacle"
                        t.description = "fruit-bearing tree"
            return True
        if did_nothing and c.kind == BLOCKED and "interactable object" in (c.tags or ()) and "npc" not in (c.tags or ()):
            io_quarters = []
            if isinstance(tile_lookup, dict) and c.hashes:
                for qh in c.hashes:
                    t = tile_lookup.get(qh)
                    if t is not None and self._normalized_tile_tag(qh, t) == "interactable object":
                        io_quarters.append(t)
            if len(io_quarters) <= 1:
                new_tags = tuple(sorted((set(c.tags) - {"interactable object", "sign"}) | {"obstacle"}))
                c.tags = new_tags
                for t in io_quarters:
                    t.tag = "obstacle"
                return True
        return False

    def clear_traversed_step(self, prev_pos: Cell, new_pos: Cell, segment: Optional[int] = None) -> None:
        si = self.segment if segment is None else segment
        if not (0 <= si < len(self.segments)):
            return
        dx, dy = new_pos[0] - prev_pos[0], new_pos[1] - prev_pos[1]
        if (dx == 0 and dy == 0) or ((dx == 0) == (dy == 0)):
            return
        steps = abs(dx) + abs(dy)
        if steps > MAX_STEP_FILL:
            return
        sx = (dx > 0) - (dx < 0)
        sy = (dy > 0) - (dy < 0)
        step_dir = next((d for d, delta in DIRECTIONS.items() if delta == (sx, sy)), None)
        seg_blocked = self.blocked_cells[si] if si < len(self.blocked_cells) else None
        seg_moves = self.blocked_moves[si] if si < len(self.blocked_moves) else None
        cur = prev_pos
        for _ in range(steps):
            if seg_moves and step_dir in DIRECTIONS and cur in seg_moves:
                seg_moves[cur].discard(step_dir)
                if not seg_moves[cur]:
                    seg_moves.pop(cur, None)
            cur = (cur[0] + sx, cur[1] + sy)
            if seg_blocked is not None:
                seg_blocked.discard(cur)

    def _clear_blocked_moves_to(self, segment: int, target: Cell) -> None:
        if not (0 <= segment < len(getattr(self, "blocked_moves", ()))):
            return
        seg_moves = self.blocked_moves[segment]
        for d_name, (dx, dy) in DIRECTIONS.items():
            src = (target[0] - dx, target[1] - dy)
            if src in seg_moves and d_name in seg_moves[src]:
                seg_moves[src].discard(d_name)
                if not seg_moves[src]:
                    seg_moves.pop(src, None)

    def _is_uniform_walk_pattern_cell(self, c: Optional["MapCell"]) -> bool:
        if (
            c is None
            or not c.hashes
            or len(c.hashes) != 4
            or None in c.hashes
        ):
            return False
        in_wp = c.hashes in self.walk_patterns
        if in_wp and self._can_learn_walkable(c.tags, c.hashes, c.pixels):
            return True
        tile_lookup = getattr(self, "_tile_lookup", None)
        if isinstance(tile_lookup, dict):
            tiles = [tile_lookup.get(h) for h in c.hashes]
            if all(t is not None for t in tiles):
                raw_qtags = {
                    q: normalize_tabletop_tag(t.tag, t.description, getattr(t, "image", None))
                    for q, t in zip(QUARTERS, tiles)
                }
                qdescs = {q: t.description for q, t in zip(QUARTERS, tiles)}
                qtags = filter_cell_warp_quarter_tags(raw_qtags, qdescs)
                qimgs = {q: getattr(t, "image", None) for q, t in zip(QUARTERS, tiles)}
                if in_wp and self._can_learn_walkable(
                    set(qtags.values()),
                    hashes=c.hashes,
                    pixels=c.pixels,
                    quarter_tags=qtags,
                    quarter_descriptions=qdescs,
                    quarter_images=qimgs,
                ):
                    return True
                tag_set = set(qtags.values())
                if (
                    tag_set <= {"ground", "ground decoration"}
                    and sum(
                        1 for d in qdescs.values() if d and STAIR_STEP_DESCRIPTION_PATTERN.search(d)
                    ) >= 2
                ) or is_ridge_stair_step_cell((0, 0), {(0, 0): qtags}, {(0, 0): qdescs}):
                    return True
        return False

    def segment_blocked_moves(
        self,
        segment: Optional[int] = None,
        extra_blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
    ) -> Dict[Cell, set]:
        si = self.segment if segment is None else segment
        seg = self.segments[si] if 0 <= si < len(self.segments) else {}
        seg_blocked = self.blocked_cells[si] if 0 <= si < len(getattr(self, "blocked_cells", ())) else set()
        out: Dict[Cell, set] = {}
        if 0 <= si < len(getattr(self, "blocked_moves", ())):
            for b_pos, dirs in self.blocked_moves[si].items():
                valid_dirs = {
                    d for d in dirs
                    if d in DIRECTIONS
                    and (
                        (b_pos[0] + DIRECTIONS[d][0], b_pos[1] + DIRECTIONS[d][1]) in seg_blocked
                        or not self._is_uniform_walk_pattern_cell(
                            seg.get((b_pos[0] + DIRECTIONS[d][0], b_pos[1] + DIRECTIONS[d][1]))
                        )
                    )
                }
                if valid_dirs:
                    out.setdefault(b_pos, set()).update(valid_dirs)
        if extra_blocked_moves:
            for b_pos, dirs in extra_blocked_moves.items():
                valid_dirs = {
                    d for d in dirs
                    if d in DIRECTIONS
                    and (
                        (b_pos[0] + DIRECTIONS[d][0], b_pos[1] + DIRECTIONS[d][1]) in seg_blocked
                        or not self._is_uniform_walk_pattern_cell(
                            seg.get((b_pos[0] + DIRECTIONS[d][0], b_pos[1] + DIRECTIONS[d][1]))
                        )
                    )
                }
                if valid_dirs:
                    out.setdefault(b_pos, set()).update(valid_dirs)
        return out

    def local_blocked_cells(self) -> set:
        if not self.current or self.pos is None:
            return set()
        from .routes import blocked_target_cells

        px, py = self.pos
        out = set()
        if self.segment < len(self.blocked_cells):
            for gx, gy in self.blocked_cells[self.segment]:
                lx, ly = gx - px, gy - py
                if -4 <= lx <= 5 and -4 <= ly <= 4 and (lx, ly) != (0, 0):
                    out.add((lx, ly))
        seg_moves = self.segment_blocked_moves(self.segment)
        for gx, gy in blocked_target_cells(self, self.segment, seg_moves):
            lx, ly = gx - px, gy - py
            if -4 <= lx <= 5 and -4 <= ly <= 4 and (lx, ly) != (0, 0):
                out.add((lx, ly))
        return out

    def names_differ(self, a: int, b: int) -> bool:
        def norm(name: Optional[str]) -> Optional[str]:
            return None if name is None else " ".join(re.sub(r"[^\w\s]", "", name.lower()).split())
        na, nb = norm(self.info(a).name), norm(self.info(b).name)
        return na is not None and nb is not None and na != nb

    def info(self, segment: int) -> "SegmentInfo":
        return self.segment_info.setdefault(segment, SegmentInfo())

    def is_indoor_building_segment(self, segment: Optional[int] = None) -> bool:
        si = self.segment if segment is None else segment
        si = self.resolve(si, (0, 0))[0]
        kind = self.info(si).kind
        if kind == BUILDING:
            return True
        if kind in (OUTDOORS, CAVE):
            return False
        seg = self.segments[si] if 0 <= si < len(self.segments) else {}
        if not seg:
            return False
        if any(("tall grass" in c.tags or "water" in c.tags) for c in seg.values()):
            return False
        black_cells = sum(
            1
            for c in seg.values()
            if c.pixels is not None and int(c.pixels.max()) <= BLACK_LEVEL and int(c.pixels.min()) == int(c.pixels.max())
        )
        return black_cells >= 20

    def set_name(self, segment: int, name: Optional[str], description: Optional[str], kind: str,
                 episode: int) -> bool:
        info = self.info(segment)
        info.named_pixels = self.filled_pixels(segment)
        info.needs_merge_rename = False
        name, description = name or info.name, description or info.description
        if (name, description, kind) == (info.name, info.description, info.kind):
            return False
        if info.name is not None and name != info.name:
            info.aliases.append((info.name, info.description))
        info.name, info.description, info.kind, info.episode, info.step = name, description, kind, episode, self.step
        if kind == OUTDOORS and name:
            anchor_pos = self.pos if (self.segment == segment and self.pos is not None) else None
            if anchor_pos is None:
                trail_pts = [
                    self.resolve(s, p)[1]
                    for _, s, p in getattr(self, "trail", ())
                    if self.resolve(s, p)[0] == self.resolve(segment, (0, 0))[0]
                ]
                if trail_pts:
                    anchor_pos = trail_pts[-1]
            if anchor_pos is not None:
                self.record_outdoor_locality(segment, anchor_pos, name, description=description, episode=episode)
        return True

    def record_outdoor_locality(
        self,
        segment: Optional[int],
        pos: Optional[Cell],
        name: Optional[str],
        description: Optional[str] = None,
        episode: Optional[int] = None,
    ) -> bool:
        if not name or not name.strip():
            return False
        raw_seg = self.segment if segment is None else segment
        raw_pos = self.pos if pos is None else pos
        if raw_pos is None:
            return False
        r_seg, r_pos = self.resolve(raw_seg, raw_pos)
        info = self.info(r_seg)
        if info.kind not in (OUTDOORS, None):
            parent_seg, parent_pos = self.parent_with_pos(r_seg)
            if parent_seg is None or parent_pos is None:
                return False
            r_seg, r_pos = parent_seg, parent_pos
            info = self.info(r_seg)
        locs = getattr(info, "localities", None)
        if locs is None:
            locs = []
            info.localities = locs
        clean_name = name.strip()
        for entry in locs:
            if (entry.get("name") or "").strip().casefold() == clean_name.casefold() and tuple(entry.get("pos", ())) == r_pos:
                if description and not entry.get("description"):
                    entry["description"] = description
                return False
        locs.append({
            "name": clean_name,
            "pos": r_pos,
            "description": description,
            "episode": episode,
        })
        self._dirty = True
        return True

    def outdoor_localities(self, segment: Optional[int] = None) -> List[Dict[str, Any]]:
        si = self.resolve(self.segment if segment is None else segment, (0, 0))[0]
        if not (0 <= si < len(self.segments)) or not self.segments[si]:
            return []
        info = self.info(si)
        if info.kind != OUTDOORS:
            return []
        by_key: Dict[str, Dict[str, Any]] = {}

        def _add(name: Optional[str], pos: Optional[Cell], desc: Optional[str] = None) -> None:
            if not name or not name.strip() or pos is None:
                return
            clean_name = name.strip()
            key = clean_name.casefold()
            entry = by_key.get(key)
            if entry is None:
                entry = {"name": clean_name, "anchors": [], "description": desc, "buildings": []}
                by_key[key] = entry
            p_tuple = (int(pos[0]), int(pos[1]))
            if p_tuple not in entry["anchors"]:
                entry["anchors"].append(p_tuple)
            if desc and not entry.get("description"):
                entry["description"] = desc

        for loc in getattr(info, "localities", ()) or ():
            _add(loc.get("name"), loc.get("pos"), loc.get("description"))

        if info.name:
            init_pos: Optional[Cell] = None
            named_step = info.step if info.step is not None else 0
            trail_before = [
                self.resolve(s, p)[1]
                for t, s, p in getattr(self, "trail", ())
                if self.resolve(s, p)[0] == si and (named_step <= 0 or t <= named_step)
            ]
            if trail_before:
                init_pos = trail_before[-1]
            else:
                trail_any = [
                    self.resolve(s, p)[1]
                    for _, s, p in getattr(self, "trail", ())
                    if self.resolve(s, p)[0] == si
                ]
                if trail_any:
                    init_pos = trail_any[0]
                elif self.segment == si and self.pos is not None:
                    init_pos = self.pos
            if init_pos is not None:
                _add(info.name, init_pos, info.description)

        for _, a, pa, b, pb in getattr(self, "warps", ()):
            ra, rpa = self.resolve(a, pa)
            rb, rpb = self.resolve(b, pb)
            if ra == si and rb != si:
                indoor_si, out_pos = rb, rpa
            elif rb == si and ra != si:
                indoor_si, out_pos = ra, rpb
            else:
                continue
            b_info = self.info(indoor_si)
            if b_info.kind not in (BUILDING, None):
                continue
            t_name = extract_town_from_indoor_info(b_info.name, b_info.description)
            if t_name:
                _add(t_name, out_pos, None)
                entry = by_key.get(t_name.casefold())
                if entry is not None and b_info.name and b_info.name not in entry["buildings"]:
                    entry["buildings"].append(b_info.name)

        npcs = getattr(self, "_npcs", None)
        if npcs is not None:
            convs = getattr(npcs, "conversations", {}) or {}
            for sign in (getattr(npcs, "signs", {}) or {}).values():
                rseg, rsq = self.resolve(sign.segment, sign.square)
                if rseg != si:
                    continue
                for cid in getattr(sign, "conversations", ()) or ():
                    conv = convs.get(cid)
                    if conv is None or not getattr(conv, "text", None):
                        continue
                    parsed = extract_locality_from_sign_text(conv.text)
                    if parsed is not None:
                        loc_name, loc_desc = parsed
                        _add(loc_name, rsq, loc_desc)

        if len(by_key) > 1:
            for d in self.door_list(si):
                cells = d.get("cells") or []
                if not cells:
                    continue
                c0 = cells[0]
                dists = sorted(
                    (
                        min(abs(c0[0] - ax) + abs(c0[1] - ay) for ax, ay in entry["anchors"]),
                        key,
                    )
                    for key, entry in by_key.items()
                    if entry["anchors"]
                )
                if len(dists) >= 2 and dists[0][0] <= 28 and dists[1][0] - dists[0][0] >= 15:
                    best_entry = by_key[dists[0][1]]
                    if c0 not in best_entry["anchors"]:
                        best_entry["anchors"].append(c0)
                    lt = d.get("leads_to")
                    if lt is not None:
                        lt_name = self.info(self.resolve(lt, (0, 0))[0]).name
                        if lt_name and lt_name not in best_entry["buildings"]:
                            best_entry["buildings"].append(lt_name)

        return list(by_key.values())

    def has_multiple_outdoor_localities(self, segment: Optional[int] = None) -> bool:
        return len(self.outdoor_localities(segment)) > 1

    def resolve_outdoor_locality(self, segment: int, pos: Optional[Cell] = None) -> Optional[Dict[str, Any]]:
        r_seg = self.resolve(segment, (0, 0))[0]
        locs = self.outdoor_localities(r_seg)
        if not locs:
            return None
        if len(locs) == 1:
            return locs[0]
        r_pos: Optional[Cell] = None
        if pos is not None:
            _, r_pos = self.resolve(segment, pos)
        elif self.current and self.pos is not None:
            cur_seg, cur_pos = self.resolve(self.segment, self.pos)
            if cur_seg == r_seg:
                r_pos = cur_pos
            else:
                p_seg, p_pos = self.parent_with_pos(cur_seg)
                if p_seg == r_seg and p_pos is not None:
                    r_pos = p_pos
        if r_pos is None:
            trail_pts = [
                self.resolve(s, p)[1]
                for _, s, p in getattr(self, "trail", ())
                if self.resolve(s, p)[0] == r_seg
            ]
            if trail_pts:
                r_pos = trail_pts[-1]
        if r_pos is None:
            return locs[0]
        return min(
            locs,
            key=lambda l: min(
                (abs(r_pos[0] - ax) + abs(r_pos[1] - ay) for ax, ay in l["anchors"]),
                default=10**9,
            ),
        )

    def parent_with_pos(self, segment: int) -> Tuple[Optional[int], Optional[Cell]]:
        from .routes import _exits
        segment = self.resolve(segment, (0, 0))[0]
        if self.info(segment).kind not in (BUILDING, None):
            return None, None
        exits, seen, queue = _exits(self), {segment}, [segment]
        while queue:
            for e in exits.get(queue.pop(0), []):
                to, arrive = self.resolve(e["to"], e["arrive"])
                if to in seen:
                    continue
                seen.add(to)
                kind = self.info(to).kind
                if kind == OUTDOORS:
                    return to, arrive
                if kind in (BUILDING, None):
                    queue.append(to)
        return None, None

    def parent(self, segment: int) -> Optional[int]:
        return self.parent_with_pos(segment)[0]

    def door_destination_pos(
        self,
        from_segment: int,
        door_cells: Optional[Sequence[Cell]],
        to_segment: int,
    ) -> Optional[Cell]:
        r_from = self.resolve(from_segment, (0, 0))[0]
        r_to = self.resolve(to_segment, (0, 0))[0]
        cells = [self.resolve(from_segment, c)[1] for c in (door_cells or ()) if c is not None]
        best_pos: Optional[Cell] = None
        best_dist = 10**9
        for _, a, pa, b, pb in getattr(self, "warps", ()):
            ra, rpa = self.resolve(a, pa)
            rb, rpb = self.resolve(b, pb)
            if ra == r_from and rb == r_to:
                dep, arr = rpa, rpb
            elif rb == r_from and ra == r_to:
                dep, arr = rpb, rpa
            else:
                continue
            if not cells:
                return arr
            d = min(abs(dep[0] - c[0]) + abs(dep[1] - c[1]) for c in cells)
            if d < best_dist:
                best_dist = d
                best_pos = arr
        return best_pos if best_dist <= 4 else (best_pos if not cells else None)

    def parent_entrance_cue(self, segment: int, parent: Optional[int] = None) -> Optional[str]:
        segment = self.resolve(segment, (0, 0))[0]
        parent = self.parent(segment) if parent is None else parent
        if parent is None or not (0 <= parent < len(self.segments)):
            return None
        pseg = self.segments[parent]
        for _, a, pa, b, _ in self.warps:
            ra, rpa = self.resolve(a, pa)
            rb, _ = self.resolve(b, (0, 0))
            if ra != parent or rb != segment:
                continue
            for ox in range(-3, 4):
                for oy in range(-1, 2):
                    if (ox, oy) == (0, 0):
                        continue
                    nb = (rpa[0] + ox, rpa[1] + oy)
                    c = pseg.get(nb)
                    if c is not None and "sign" in c.tags:
                        lbl = self.cell_facility_sign_label(parent, nb)
                        if lbl:
                            return f"entered from doorway next to {lbl}"
        return None

    def place_label(self, segment: Optional[int] = None, pos: Optional[Cell] = None) -> str:
        raw_seg = self.segment if segment is None else segment
        raw_pos = (self.pos if (segment is None or segment == self.segment) else None) if pos is None else pos
        r_seg, r_pos = self.resolve(raw_seg, raw_pos) if raw_pos is not None else (self.resolve(raw_seg, (0, 0))[0], None)
        parent, parent_pos = self.parent_with_pos(r_seg)
        if parent is None:
            return self.area_label(r_seg, r_pos)
        cue = self.parent_entrance_cue(r_seg, parent) if not self.info(r_seg).name else None
        inside = f"inside {self.area_label(parent, parent_pos)}" + (f", {cue}" if cue else "")
        return f"{self.area_label(r_seg)} ({inside})"

    def place_description(self, segment: Optional[int] = None, pos: Optional[Cell] = None) -> Optional[str]:
        raw_seg = self.segment if segment is None else segment
        raw_pos = (self.pos if (segment is None or segment == self.segment) else None) if pos is None else pos
        r_seg, r_pos = self.resolve(raw_seg, raw_pos) if raw_pos is not None else (self.resolve(raw_seg, (0, 0))[0], None)
        info = self.info(r_seg)
        if info.kind == OUTDOORS and self.has_multiple_outdoor_localities(r_seg):
            loc = self.resolve_outdoor_locality(r_seg, r_pos)
            if loc is not None and (info.name is None or loc["name"].casefold() != info.name.strip().casefold()):
                all_locs = self.outdoor_localities(r_seg)
                others = [l["name"] for l in all_locs if l["name"].casefold() != loc["name"].casefold()]
                base_desc = (loc.get("description") or "").strip().rstrip(".")
                b_list = loc.get("buildings") or []
                extras: List[str] = []
                if others:
                    extras.append(f"on the contiguous outdoor overworld with {', '.join(others)}")
                if b_list:
                    extras.append(f"contains {', '.join(b_list)}")
                extra_note = f" ({'; '.join(extras)})" if extras else ""
                if base_desc:
                    return f"{base_desc}{extra_note}."
                return f"An outdoor area{extra_note}."
        return info.description

    def prune_routes(self) -> None:
        kept: List[Dict[str, Any]] = []
        for r in self.routes:
            targets = {self.resolve(t, (0, 0))[0] for t in r["targets"]}
            if self.segment in targets:
                continue
            from_step = int(r.get("step", 0) or 0)
            if from_step > 0 and any(
                t >= from_step and self.resolve(s, (0, 0))[0] in targets
                for t, s, _ in self.trail
            ):
                continue
            kept.append(r)
        self.routes = kept

    def filled_pixels(self, segment: int) -> int:
        return sum(c.pixels.size for c in self.segments[segment].values() if c.pixels is not None)

    def clear_routes(self) -> None:
        self.routes = []

    def take_naming_queue(self) -> List[Dict[str, Any]]:
        queue, self.naming_queue = self.naming_queue, []
        return queue

    def count(self, stat: str, by: int = 1) -> None:
        self.stats[stat] += by

    def aim_survey(self, aim: Optional[Dict[str, Any]]) -> None:
        self.survey_aim = aim

    def count_survey_try(self, key: Tuple) -> None:
        self.survey_tries[key] += 1

    def return_to_defeat(self, defeat: Dict[str, Any], episode: int) -> None:
        self.defeat_return = {"defeat": defeat, "episode": episode}

    def _visited_cells_count(self, segment: int) -> int:
        visits = self.visits[segment]
        if len(visits) <= 1 or len(visits) >= MIN_NAME_OBSERVATIONS:
            return len(visits)
        from .routes import walked_squares
        return max(len(visits), len(walked_squares(self, segment)))

    def _has_min_observations(self, segment: int) -> bool:
        return (
            sum(self.visits[segment].values()) >= MIN_NAME_OBSERVATIONS
            and self._visited_cells_count(segment) >= MIN_NAME_OBSERVATIONS
        )

    def _has_door_warp(self, segment: int) -> bool:
        si = self.resolve(segment, (0, 0))[0]
        for idx, (_, a, pa, b, pb) in enumerate(self.warps):
            m = self.warp_moves[idx] if idx < len(self.warp_moves) else None
            if self._is_scripted_cutscene_warp(a, pa, b, pb, m):
                continue
            ra, rpa = self.resolve(a, pa)
            rb, rpb = self.resolve(b, pb)
            if ra == rb or (ra != si and rb != si):
                continue
            da = self._door_at(ra, rpa)
            db = self._door_at(rb, rpb)
            seg_a = self.segments[ra] if 0 <= ra < len(self.segments) else {}
            seg_b = self.segments[rb] if 0 <= rb < len(self.segments) else {}
            ca = seg_a.get(da)
            cb = seg_b.get(db)
            if (ca is not None and is_door(ca)) or (cb is not None and is_door(cb)):
                return True
        return False

    def queue_grown(self, visited_segments: Optional[set] = None) -> None:
        queued = {entry["segment"] for entry in self.naming_queue}
        cur_seg = self.resolve(self.segment, (0, 0))[0] if self.current else None
        for si, seg in enumerate(self.segments):
            info = self.info(si)
            if (seg and si not in queued and si not in self.merged_into
                    and self._has_min_observations(si)
                    and (info.name is None or getattr(info, "needs_merge_rename", False))
                    and (
                        info.name is None
                        or si == cur_seg
                        or (visited_segments is not None and si in visited_segments)
                    )
                    and self.filled_pixels(si) - info.named_pixels >= RENAME_GROWTH_PIXELS):
                self.naming_queue.append({"segment": si, "exit": None, "step": self.step, "marker": None,
                                          "reason": "grew"})
                queued.add(si)
        if (self.current and self.segment not in queued and self.info(self.segment).name is None
                and self._has_min_observations(self.segment)):
            self.naming_queue.append({"segment": self.segment, "exit": None, "step": self.step, "marker": None,
                                      "reason": "here"})

    def mark_explored(self, episode: int) -> None:
        for si, seg in enumerate(self.segments):
            if not seg or si in self.merged_into:
                continue
            info = self.info(si)
            reach = self.reachable_cells(si)
            unentered = sum(1 for d in self.reachable_door_list(si, reach) if d["leads_to"] is None)
            done = bool(reach) and not self.frontier(si, reachable=reach) and unentered == 0
            if done and info.explored is None:
                info.explored = episode
                self.stats["segments_explored"] += 1
            elif not done:
                info.explored = None

    def observe(self, frame: np.ndarray, identified: Dict[Tuple[int, int, str], Any],
                shift: Cell = (0, 0), can_learn_walkable: bool = False,
                record_visit: bool = True) -> int:
        seg = self.segments[self.segment]
        a = _screen(frame)
        px, py = self.pos
        added = 0
        if shift != (0, 0) or has_bottom_dialogue_box(frame) or has_modal_preview_box(frame):
            if record_visit:
                self.visits[self.segment][self.pos] += 1
                self.trail.append((self.step, self.segment, self.pos))
            return 0
        masked_cells = {key[:2] for key in TileRecognizer.overlay_tile_keys(frame)} if shift == (0, 0) else set()
        quarter_tags: Dict[Cell, Dict[str, str]] = {}
        quarter_descriptions: Dict[Cell, Dict[str, Optional[str]]] = {}
        quarter_images: Dict[Cell, Dict[str, Optional[np.ndarray]]] = {}
        if shift == (0, 0):
            for (ix, iy, iq), tile in (identified or {}).items():
                img = getattr(tile, "image", None)
                quarter_tags.setdefault((ix, iy), {})[iq] = normalize_tabletop_tag(
                    tile.tag, tile.description, img
                )
                quarter_descriptions.setdefault((ix, iy), {})[iq] = tile.description
                quarter_images.setdefault((ix, iy), {})[iq] = img
            for cell in list(quarter_tags):
                quarter_tags[cell] = filter_cell_warp_quarter_tags(
                    quarter_tags[cell], quarter_descriptions.get(cell)
                )
        local_hashes_by_cell = {
            cell: {q: getattr(identified.get((cell[0], cell[1], q)), "hash", None) for q in QUARTERS}
            for cell in quarter_tags
        }
        patterned_floor_cells = infer_spatial_patterned_floor_cells(
            quarter_tags, quarter_descriptions, quarter_images, local_hashes_by_cell
        )
        for (x, y), piece in _local_cells(a, shift):
            if (x, y) in masked_cells and (x, y) != (0, 0):
                continue
            pixels = piece.copy()
            quarters = split_quarters(piece)
            hashes = self._cell_hashes(quarters)
            cell_q = quarter_tags.get((x, y))
            cell_d = quarter_descriptions.get((x, y))
            cell_imgs = quarter_images.get((x, y))
            if (x, y) == (0, 0):
                tags, kind = ("player",), WALKABLE
            elif shift != (0, 0):
                tags, kind = ("unknown",), UNKNOWN
            elif cell_q:
                kind, tags = classify_cell_from_quarters(
                    (x, y),
                    quarter_tags,
                    quarter_descriptions,
                    quarter_images,
                    hashes=hashes,
                    patterned_floor_cells=patterned_floor_cells,
                    ledge_patterns=self.ledge_patterns,
                    left_ledge_patterns=self.left_ledge_patterns,
                    walk_patterns=self.walk_patterns,
                    allow_player_overhang=True,
                    allow_player_cap=True,
                )
            else:
                tags = tuple(sorted({
                    normalize_tabletop_tag(
                        identified[(x, y, q)].tag,
                        identified[(x, y, q)].description,
                        getattr(identified[(x, y, q)], "image", None),
                    )
                    for q in QUARTERS if (x, y, q) in identified
                }))
                kind = self._classify(tags, hashes)
            g = (px + x, py + y)
            while len(self.blocked_cells) <= self.segment:
                self.blocked_cells.append(set())
            seg_blocked = self.blocked_cells[self.segment]
            is_uniform_piece = int(pixels.min()) == int(pixels.max())
            cell_learnable = self._can_learn_walkable(
                tags,
                hashes=hashes,
                pixels=pixels,
                quarter_tags=cell_q,
                quarter_descriptions=cell_d,
                quarter_images=cell_imgs,
            )
            old = seg.get(g)
            if (x, y) == (0, 0):
                seg_blocked.discard(g)
                self._clear_blocked_moves_to(self.segment, g)
            elif g in seg_blocked and kind == WALKABLE and not bool(set(tags) & DOOR_TAGS):
                if (
                    (None not in hashes and hashes in self.walk_patterns and cell_learnable)
                    or (old is not None and old.hashes != hashes and ("obstacle" in old.tags or "interactable object" in old.tags))
                ):
                    seg_blocked.discard(g)
                    self._clear_blocked_moves_to(self.segment, g)
                else:
                    kind = BLOCKED
            elif old is not None and old.kind == BLOCKED and kind == WALKABLE and old.hashes != hashes:
                self._clear_blocked_moves_to(self.segment, g)
            if old is None:
                if (
                    is_uniform_piece
                    and self.info(self.segment).kind == OUTDOORS
                    and (kind != WALKABLE or int(pixels.max()) <= BLACK_LEVEL)
                ):
                    continue
                seg[g] = MapCell(kind, tags, hashes, self.step, self.step, pixels)
                added += 1
                continue
            prev_last_seen = old.last_seen
            old.last_seen = self.step
            if is_uniform_piece and old.pixels is not None and int(old.pixels.min()) != int(old.pixels.max()):
                if old.kind == BLOCKED and kind == WALKABLE and (x, y) in patterned_floor_cells and g not in seg_blocked:
                    old.kind, old.tags = kind, tags
                continue
            # an NPC on a cell, or a tile not yet recognised, never overwrites what the cell was known to be
            if kind in (OCCUPIED, UNKNOWN) and old.kind not in (OCCUPIED, UNKNOWN):
                continue
            if is_door(old) and not bool(set(tags) & DOOR_TAGS) and any(
                self.resolve(a, pa) == (self.segment, g) or self.resolve(b, pb) == (self.segment, g)
                for _, a, pa, b, pb in self.warps
            ):
                continue
            if (x, y) == (0, 0) and old.kind != OCCUPIED:
                if can_learn_walkable and (
                    old.kind == BLOCKED
                    or (old.kind == WALKABLE and "obstacle" not in (old.tags or ()) and not is_door(old))
                ):
                    self._learn_walkable(old)
                if (
                    old.kind == BLOCKED
                    and g not in seg_blocked
                    and not is_door(old)
                    and self._is_traversed_dark_walkway_cell(self.segment, g, old)
                ):
                    old.kind = WALKABLE
                    old.tags = ("ground",)
                continue
            if (x, y) == (0, 1):
                if kind == WALKABLE:
                    if old.kind == WALKABLE:
                        # keep clean ground hashes/pixels at (0, 1) rather than overwriting with the player's cap overhang
                        continue
                    if old.hashes and len(set(old.hashes)) == 1 and None not in old.hashes:
                        old.kind, old.tags = kind, tags
                        continue
                elif (
                    old.kind == WALKABLE
                    and self.visits[self.segment].get(g, 0) > 0
                    and g not in seg_blocked
                    and (
                        cell_learnable
                        or self._is_traversed_dark_walkway_cell(self.segment, g, old)
                        or (
                            cell_q is not None
                            and cell_q.get("top_left") in WALKABLE_TAGS
                            and cell_q.get("top_right") in WALKABLE_TAGS
                            and bool(hashes)
                            and len(hashes) >= 2
                            and bool(old.hashes)
                            and len(old.hashes) >= 2
                            and hashes[:2] == old.hashes[:2]
                        )
                    )
                ):
                    continue
            if (
                old.kind == WALKABLE
                and not is_door(old)
                and self.visits[self.segment].get(g, 0) > 0
                and g not in seg_blocked
                and kind == BLOCKED
                and not bool(set(tags) & DOOR_TAGS)
                and (
                    cell_learnable
                    or ("ground" in old.tags and (abs(x) >= 3 or abs(y) >= 3))
                    or self._is_traversed_dark_walkway_cell(self.segment, g, old)
                )
            ):
                continue
            if (
                is_door(old)
                and kind == BLOCKED
                and not bool(set(tags) & DOOR_TAGS)
                and self.visits[self.segment].get(g, 0) == 0
                and self.visits[self.segment].get(self.pos, 0) == 0
                and (abs(x) >= 2 or abs(y) >= 2)
                and old.hashes != hashes
            ):
                continue
            if (
                old.kind == BLOCKED
                and "obstacle" in old.tags
                and kind == WALKABLE
                and not bool(set(tags) & DOOR_TAGS)
                and len(set(hashes)) == 1
                and hashes[0] is not None
                and self.visits[self.segment].get(g, 0) == 0
                and self.visits[self.segment].get(self.pos, 0) == 0
                and not (abs(x) <= 2 and abs(y) <= 2)
                and old.hashes != hashes
                and old.pixels is not None
                and int(old.pixels.min()) < int(old.pixels.max())
            ):
                continue
            if (
                old.kind not in (OCCUPIED, UNKNOWN)
                and old.hashes != hashes
                and prev_last_seen < self.step
            ):
                existing_prior = getattr(old, "prior", None)
                keep_canonical_prior = False
                if existing_prior is not None and len(existing_prior) >= 6:
                    ep_cell = MapCell(*existing_prior[:6])
                    if (
                        (ep_cell.kind in (WALKABLE, LEDGE, LEDGE_LEFT) or is_door(ep_cell))
                        and old.kind == BLOCKED
                        and not is_door(old)
                    ):
                        keep_canonical_prior = True
                    elif self.step - int(existing_prior[4]) > 600:
                        for sdx in range(-3, 4):
                            for sdy in range(-3, 4):
                                if (sdx, sdy) == (0, 0) or abs(sdx) + abs(sdy) > 3:
                                    continue
                                nb_s = seg.get((g[0] + sdx, g[1] + sdy))
                                if nb_s is None:
                                    continue
                                nb_pr = getattr(nb_s, "prior", None)
                                nb_p = MapCell(*nb_pr[:6]) if (nb_pr is not None and len(nb_pr) >= 6) else None
                                if _cells_match(old.hashes, old.pixels, nb_s) or (
                                    nb_p is not None and _cells_match(old.hashes, old.pixels, nb_p)
                                ):
                                    keep_canonical_prior = True
                                    break
                            if keep_canonical_prior:
                                break
                if (
                    existing_prior is None
                    or (is_door(old) and not bool(set(tags) & DOOR_TAGS))
                    or (not keep_canonical_prior and (self.step - int(existing_prior[4]) > 600))
                ):
                    old.prior = (
                        old.kind,
                        old.tags,
                        old.hashes,
                        old.first_seen,
                        prev_last_seen,
                        old.pixels.copy() if old.pixels is not None else None,
                    )
            if (
                kind == BLOCKED
                and not cell_learnable
                and "obstacle" in tags
                and self.visits[self.segment].get(g, 0) > 0
                and not self._is_traversed_dark_walkway_cell(self.segment, g, old)
            ):
                self.visits[self.segment].pop(g, None)
            old.kind, old.tags, old.hashes, old.pixels = kind, tags, hashes, pixels
        if record_visit:
            self.visits[self.segment][self.pos] += 1
            self.trail.append((self.step, self.segment, self.pos))
        self._new_this_episode += added
        self.stats["cells_added"] += added
        return added

    def on_step(self, frame: np.ndarray, identified, free_roam: bool, direction: Optional[str] = None,
                max_steps: int = 0, reported: Optional[int] = None, was_free_roam: bool = True,
                faded: bool = False, in_battle: bool = False,
                passed_frames: Optional[Iterable[np.ndarray]] = None) -> str:
        self.step += 1
        if in_battle or (not free_roam and is_battle_screen(frame)):
            defeat_in_current_battle = bool(
                self.in_battle
                and self.defeats
                and int(self.defeats[-1].get("step", 0)) >= max(
                    1,
                    int(getattr(self, "battle_start_step", 0)),
                    int(getattr(self, "last_defeat_battle_start_step", 0)),
                )
            )
            if not defeat_in_current_battle:
                if not self.in_battle or self.battle_place is None:
                    self.battle_place = self.resolve(self.segment, self.pos)
                    self.battle_start_step = self.step
                self.faded = False
                self.fade_direction = None
            self.in_battle = True
            self.since_battle_moved = False
            self.lost = 0
        elif free_roam and direction in DIRECTIONS and not self.in_battle:
            self.since_battle_moved = True
        if faded and (
            (not self.in_battle and self.since_battle_moved and (free_roam or was_free_roam))
            or (self.in_battle and free_roam and self.battle_place is None)
        ):
            # after a blank screen the position must be recognised from the map, not slid from the last frame
            self.faded = True
            if direction in DIRECTIONS:
                self.fade_direction = direction
        from execution.perception.pokemon.battle import is_pokedex_or_fullscreen_card_screen

        if not free_roam or is_pokedex_or_fullscreen_card_screen(frame):
            # remember a move under way so the next free-roam frame is placed relative to the last good one
            if was_free_roam and direction in DIRECTIONS:
                self.pending = (direction, max_steps, reported)
            self.fade_direction = None
            self.stats["not_free_roam"] += 1
            return "not_free_roam"
        if not has_structure(frame):
            if direction in DIRECTIONS:
                self.pending = (direction, max_steps, reported)
            self.stats["blank_frames"] += 1
            return "blank"
        if self.anchor is None:
            shift = self._grid_shift(frame)
            self.anchor, self.residual = _screen(frame), grid_residual(shift)
            self._anchor_place = (self.segment, self.pos)
            self._anchor_pending = None
            self.in_battle = False
            self.observe(frame, identified, shift)
            return "start"
        was_in_battle = bool(self.in_battle)
        had_pending = self.pending is not None
        pre_battle_place = self.resolve(*self.battle_place) if (was_in_battle and self.battle_place is not None) else None
        use_passed = passed_frames if (not was_in_battle and self.pending is None) else None
        anchor_place = getattr(self, "_anchor_place", None)
        anchor_pending = getattr(self, "_anchor_pending", None)
        if self.pending is not None and direction not in DIRECTIONS:
            direction, max_steps, reported = self.pending
        elif anchor_pending is not None and direction not in DIRECTIONS and anchor_place is not None and anchor_place[0] == self.segment and anchor_place[1] != self.pos:
            direction, max_steps, reported = anchor_pending
        base_pos = (
            anchor_place[1]
            if (anchor_place is not None and anchor_place[0] == self.segment and anchor_pending is not None)
            else self.pos
        )
        if (
            not self.faded
            and direction not in DIRECTIONS
            and self.pos is not None
            and 0 <= self.segment < len(self.segments)
            and self.segments[self.segment]
            and self._blacks_out(
                frame,
                self.segment,
                self.pos,
                tuple((-r) % GRID_SKIP for r in self.residual),
            )
            and (
                self.residual == (0, 0)
                or self._blacks_out(frame, self.segment, self.pos, (0, 0))
            )
        ):
            if self._wipe_closing(frame):
                self.stats["blackout_frames"] += 1
                return "blank"
            if not self.in_battle and self.since_battle_moved:
                self.faded = True
        placed = None if self.faded else register(
            self.anchor,
            frame,
            direction,
            max_steps,
            reported,
            self.residual,
            passed_frames=use_passed,
        )
        if placed is not None:
            delta, residual, structural = placed
            prev_pos = self.pos
            prev_residual = self.residual
            pos = (base_pos[0] + delta[0], base_pos[1] + delta[1])
            step_delta = (pos[0] - prev_pos[0], pos[1] - prev_pos[1])
            shift = tuple((-r) % GRID_SKIP for r in residual)
            placement_rejected = False
            if self._blacks_out(frame, self.segment, pos, shift, anchor_delta=delta if delta != (0, 0) else None):
                if self._wipe_closing(frame):
                    if direction in DIRECTIONS and self.pending is None:
                        self.pending = (direction, max_steps, reported)
                    self.stats["blackout_frames"] += 1
                    return "blank"
                placed = None
                placement_rejected = True
                if not self.in_battle and self.since_battle_moved:
                    self.faded = True
                    if direction in DIRECTIONS:
                        self.fade_direction = direction
            was_off_grid = prev_residual != (0, 0) or residual != (0, 0)
            if not placement_rejected:
                if residual != (0, 0) and not structural and grid_offset(frame) == (0, 0):
                    residual = (0, 0)
                    shift = (0, 0)
                self.pos, self.residual = pos, residual
                if not structural and self.residual == (0, 0):
                    snapped = self._snap_within_segment(frame, identified, was_off_grid=was_off_grid)
                    if snapped is not None and snapped != self.pos:
                        self.pos = snapped
                        step_delta = (self.pos[0] - prev_pos[0], self.pos[1] - prev_pos[1])
                if (
                    not structural
                    and self.residual == (0, 0)
                    and (was_in_battle or had_pending)
                    and not has_bottom_dialogue_box(frame)
                    and not has_modal_preview_box(frame)
                ):
                    m_pl, ov_pl = self._placement_screen_agreement(frame, self.segment, self.pos, (0, 0))
                    if ov_pl >= 16 and m_pl < 0.40 * ov_pl:
                        self.pos, self.residual = prev_pos, prev_residual
                        placed = None
                        placement_rejected = True
            if not placement_rejected:
                if not structural:
                    if prev_residual == (0, 0) and self.residual == (0, 0):
                        self._note_walked_cells(base_pos, delta, reported)
                    self._learn_ledges(base_pos, pos, direction)
                    if (delta[0] == 0) != (delta[1] == 0) and 1 < abs(delta[0]) + abs(delta[1]) <= MAX_STEP_FILL:
                        sx = (delta[0] > 0) - (delta[0] < 0)
                        sy = (delta[1] > 0) - (delta[1] < 0)
                        for i in range(1, abs(delta[0]) + abs(delta[1])):
                            mid = (base_pos[0] + sx * i, base_pos[1] + sy * i)
                            c_mid = self.segments[self.segment].get(mid)
                            if c_mid is None or c_mid.kind not in (BLOCKED, LEDGE, LEDGE_LEFT):
                                self.visits[self.segment][mid] += 1
                                if (
                                    c_mid is not None
                                    and c_mid.kind == WALKABLE
                                    and "obstacle" not in (c_mid.tags or ())
                                    and not is_door(c_mid)
                                ):
                                    self._learn_walkable(c_mid)
                if not structural and step_delta != (0, 0):
                    self.clear_traversed_step(prev_pos, self.pos, self.segment)
                placed_steps = abs(delta[0]) + abs(delta[1])
                if structural:
                    if direction in DIRECTIONS and delta != (0, 0):
                        if anchor_place is None or anchor_place[0] != self.segment:
                            self._anchor_place = (self.segment, prev_pos)
                        self._anchor_pending = (direction, max_steps, reported)
                    if direction in DIRECTIONS and reported is not None and placed_steps < reported:
                        rem_reported = reported - placed_steps
                        rem_max = max(rem_reported + 1, max_steps - placed_steps)
                        self.pending = (direction, rem_max, rem_reported)
                    else:
                        self.pending = None
                else:
                    self.pending = None
                    self._anchor_pending = None
                self.lost = 0
                if not structural:
                    self.anchor = _screen(frame)
                    self._anchor_place = (self.segment, self.pos)
                if not structural:
                    self.in_battle = False
                self.stats["placed_by_edges" if structural else "placed"] += 1
                if structural:
                    # recoloured (a flash or fade): the position holds, the colours do not
                    self.stats["recoloured_frames"] += 1
                elif self.residual == (0, 0):
                    self.observe(frame, identified, can_learn_walkable=(step_delta != (0, 0)))
                    self._try_merge(frame)
                else:
                    self.observe(frame, identified, shift)
                    self.stats["off_grid_frames"] += 1
                return "moved" if step_delta != (0, 0) else "stayed"
        shift = self._grid_shift(frame)
        if (
            not self.faded
            and not was_in_battle
            and not self.in_battle
            and self.since_battle_moved
            and self.pos is not None
            and 0 <= self.segment < len(self.segments)
            and self.segments[self.segment]
            and self._blacks_out(frame, self.segment, self.pos, shift)
            and not self._wipe_closing(frame)
        ):
            self.faded = True
            if direction in DIRECTIONS:
                self.fade_direction = direction
        warp_targets = self._known_warp_targets(direction, max_steps, reported) if self.faded else None
        allow_fn = lambda si, q: not self.arrival_breaks_doors(si, q)
        found = None
        if (
            was_in_battle
            and not self.faded
            and pre_battle_place is not None
            and 0 <= pre_battle_place[0] < len(self.segments)
            and self.segments[pre_battle_place[0]]
        ):
            b_seg, b_pos = pre_battle_place
            found = self.relocalise(
                frame,
                shift=shift,
                allowed=lambda si, q: (
                    si == b_seg
                    and abs(q[0] - b_pos[0]) + abs(q[1] - b_pos[1]) <= MAX_STEP_FILL + 1
                    and allow_fn(si, q)
                ),
                warp_targets=warp_targets,
            )
            if found is None and not self._blacks_out(frame, b_seg, b_pos, shift) and not self._wipe_closing(frame):
                m_b, ov_b = self._placement_screen_agreement(frame, b_seg, b_pos, shift)
                far_found = self.relocalise(
                    frame,
                    shift=shift,
                    allowed=allow_fn,
                    warp_targets=warp_targets,
                )
                if far_found is not None and far_found != (b_seg, b_pos):
                    f_seg, f_pos = far_found
                    f_map = self.segments[f_seg] if 0 <= f_seg < len(self.segments) else {}
                    m_f, ov_f = self._placement_screen_agreement(frame, f_seg, f_pos, shift)
                    has_respawn_door = any(
                        (f_pos[0] + dx, f_pos[1] + dy) in f_map and is_door(f_map[(f_pos[0] + dx, f_pos[1] + dy)])
                        for dx, dy in ((0, 1), (0, 0), (0, -1), (-1, 0), (1, 0))
                    )
                    if (
                        ov_f >= 12
                        and (ov_b == 0 or m_b < 0.45 * ov_b)
                        and (
                            m_f >= 0.75 * ov_f
                            or (has_respawn_door and m_f >= 0.70 * ov_f)
                        )
                    ):
                        found = far_found
                        self.battle_place = None
                if found is None:
                    if ov_b >= 12 and m_b < 0.45 * ov_b:
                        self.segment, self.pos = b_seg, b_pos
                        self.lost += 1
                        self.stats["lost_frames"] += 1
                        return "lost"
                    found = (b_seg, b_pos)
        elif not self.faded and 0 <= self.segment < len(self.segments) and self.segments[self.segment]:
            expected_pos = None
            if direction in DIRECTIONS and self.pos is not None:
                exp_steps = int(reported if (reported is not None and reported > 0) else (max_steps if max_steps > 0 else 1))
                dx_e, dy_e = DIRECTIONS[direction]
                expected_pos = (self.pos[0] + dx_e * exp_steps, self.pos[1] + dy_e * exp_steps)
            found = self.relocalise(
                frame,
                shift=shift,
                allowed=lambda si, q: si == self.segment and allow_fn(si, q),
                warp_targets=warp_targets,
                expected_pos=expected_pos,
            )
        if found is None and not (was_in_battle and not self.faded and pre_battle_place is not None):
            expected_pos = None
            if not self.faded and direction in DIRECTIONS and self.pos is not None:
                exp_steps = int(reported if (reported is not None and reported > 0) else (max_steps if max_steps > 0 else 1))
                dx_e, dy_e = DIRECTIONS[direction]
                expected_pos = (self.pos[0] + dx_e * exp_steps, self.pos[1] + dy_e * exp_steps)
            if not self.faded and not was_in_battle:
                cur_seg_res, cur_pos_res = self.resolve(self.segment, self.pos) if self.pos is not None else (self.segment, (0, 0))
                cur_doors = self.door_list(cur_seg_res) if 0 <= cur_seg_res < len(self.segments) else []
                depart_pos_res = self._warp_departure_pos(direction, max_steps, reported) if self.pos is not None else cur_pos_res
                near_cur_door = bool(
                    cur_doors
                    and any(
                        max(abs(p_chk[0] - c[0]), abs(p_chk[1] - c[1])) <= DOOR_REACH
                        for p_chk in (cur_pos_res, depart_pos_res)
                        if p_chk is not None
                        for d in cur_doors
                        for c in d["cells"]
                    )
                )
                cur_is_outdoors = self.info(cur_seg_res).kind == OUTDOORS
                fallback_allow_fn = lambda si, q: (
                    (
                        si == self.segment
                        or near_cur_door
                        or (warp_targets and (si, q) in warp_targets)
                        or (cur_is_outdoors and self.info(si).kind == OUTDOORS)
                    )
                    and allow_fn(si, q)
                )
            else:
                fallback_allow_fn = allow_fn
            found = self.relocalise(
                frame,
                shift=shift,
                allowed=fallback_allow_fn,
                warp_targets=warp_targets,
                expected_pos=expected_pos,
            )
            if (
                found is None
                and not self.faded
                and 0 <= self.segment < len(self.segments)
                and self.segments[self.segment]
                and self.pos is not None
                and not self._blacks_out(frame, self.segment, self.pos, shift)
                and not self._wipe_closing(frame)
            ):
                m_cur, ov_cur = self._placement_screen_agreement(frame, self.segment, self.pos, shift)
                if ov_cur >= 16 and m_cur >= 0.65 * ov_cur:
                    found = (self.segment, self.pos)
        if found is not None and self._blacks_out(frame, *found, shift):
            if direction in DIRECTIONS and self.pending is None:
                self.pending = (direction, max_steps, reported)
            self.stats["blackout_frames"] += 1
            return "blank"
        if found is not None:
            prev_segment = self.segment
            if (
                found == (self.segment, self.pos)
                and not self.faded
                and direction in DIRECTIONS
                and reported is not None
                and reported > 0
            ):
                dx, dy = DIRECTIONS[direction]
                seg = self.segments[self.segment]
                seg_blocked = self.blocked_cells[self.segment] if self.segment < len(self.blocked_cells) else set()
                adv_pos = self.pos
                seg_moves = self.segment_blocked_moves(self.segment)
                for _ in range(reported):
                    if direction in seg_moves.get(adv_pos, ()):
                        break
                    nxt = (adv_pos[0] + dx, adv_pos[1] + dy)
                    c_nxt = seg.get(nxt)
                    if nxt in seg_blocked or (c_nxt is not None and c_nxt.kind in (BLOCKED, LEDGE, LEDGE_LEFT)):
                        break
                    adv_pos = nxt
                if adv_pos != self.pos:
                    a_scr = _screen(frame)
                    masked_adv = {key[:2] for key in TileRecognizer.overlay_tile_keys(frame)} if shift == (0, 0) else set()
                    local_adv: Dict[Cell, Tuple[Optional[str], ...]] = {}
                    lp_adv: Dict[Cell, np.ndarray] = {}
                    blank_adv: List[Cell] = []
                    for (lx, ly), piece in _local_cells(a_scr, shift):
                        if (lx, ly) == (0, 0) or (lx, ly) in masked_adv:
                            continue
                        if int(piece.min()) == int(piece.max()):
                            blank_adv.append((lx, ly))
                            continue
                        local_adv[(lx, ly)] = self._cell_hashes(split_quarters(piece))
                        lp_adv[(lx, ly)] = piece
                    m_cur, _ = self._screen_agreement(seg, local_adv, self.pos, blank_adv, lp_adv)
                    m_adv, ov_adv = self._screen_agreement(seg, local_adv, adv_pos, blank_adv, lp_adv)
                    if ov_adv == 0 or (m_adv >= RELOCALISE_MIN_FRACTION * ov_adv and m_adv >= m_cur - 2):
                        cur_step = self.pos
                        while cur_step != adv_pos:
                            cur_step = (cur_step[0] + dx, cur_step[1] + dy)
                            self.visits[self.segment][cur_step] += 1
                        found = (self.segment, adv_pos)
            if found != (self.segment, self.pos):
                self._link(*found, departure_pos=self._warp_departure_pos(direction, max_steps, reported))
            self.segment, self.pos = found
            self.residual, self.pending, self.lost, self.anchor = grid_residual(shift), None, 0, _screen(frame)
            self._anchor_place = (self.segment, self.pos)
            self._anchor_pending = None
            self.faded = False
            self.in_battle = False
            self.stats["relocalised"] += 1
            self.observe(frame, identified, shift)
            if prev_segment != self.segment:
                self.prune_transient_segments()
            return "relocalised"
        if self._wipe_closing(frame):
            if direction in DIRECTIONS and self.pending is None:
                self.pending = (direction, max_steps, reported)
            self.stats["wipe_frames"] += 1
            return "blank"
        # often one bad frame, still fading in: wait a few frames before deciding this is somewhere new
        self.lost += 1
        if direction in DIRECTIONS and self.pending is None:
            self.pending = (direction, max_steps, reported)
        patience = (
            1
            if (
                self.faded
                and not is_blank_or_fade_frame(frame)
                and self.anchor is not None
                and np.array_equal(self.anchor, _screen(frame))
            )
            else (2 if (self.faded and not is_blank_or_fade_frame(frame)) else LOST_PATIENCE)
        )
        if self.lost < patience:
            self.stats["lost_frames"] += 1
            return "lost"
        if (
            not self.faded
            and not was_in_battle
            and 0 <= self.segment < len(self.segments)
            and self.segments[self.segment]
            and self.pos is not None
        ):
            adv_pos = self.pos
            if direction in DIRECTIONS:
                exp_steps = int(reported if (reported is not None and reported > 0) else (max_steps if max_steps > 0 else 1))
                dx_e, dy_e = DIRECTIONS[direction]
                seg = self.segments[self.segment]
                seg_blocked = self.blocked_cells[self.segment] if self.segment < len(self.blocked_cells) else set()
                seg_moves = self.segment_blocked_moves(self.segment)
                for _ in range(exp_steps):
                    if direction in seg_moves.get(adv_pos, ()):
                        break
                    nxt = (adv_pos[0] + dx_e, adv_pos[1] + dy_e)
                    c_nxt = seg.get(nxt)
                    if nxt in seg_blocked or (
                        c_nxt is not None
                        and c_nxt.kind in (BLOCKED, LEDGE, LEDGE_LEFT)
                        and self.visits[self.segment].get(nxt, 0) == 0
                        and "ground" not in (c_nxt.tags or ())
                    ):
                        break
                    adv_pos = nxt
            m_pl, ov_pl = self._placement_screen_agreement(frame, self.segment, adv_pos, shift)
            if not self._blacks_out(frame, self.segment, adv_pos, shift) and not (ov_pl >= 16 and m_pl < 0.40 * ov_pl):
                if adv_pos != self.pos and direction in DIRECTIONS:
                    cur_step = self.pos
                    while cur_step != adv_pos:
                        cur_step = (cur_step[0] + dx_e, cur_step[1] + dy_e)
                        self.visits[self.segment][cur_step] += 1
                self.pos = adv_pos
                self.residual, self.pending, self.lost, self.anchor = grid_residual(shift), None, 0, _screen(frame)
                self._anchor_place = (self.segment, self.pos)
                self._anchor_pending = None
                self.in_battle = False
                self.stats["relocalised"] += 1
                self.observe(frame, identified, shift)
                return "relocalised"
            if not self.in_battle and self.since_battle_moved:
                self.faded = True
                if direction in DIRECTIONS:
                    self.fade_direction = direction
        prev_segment = self.segment
        dep_pos = self._warp_departure_pos(direction, max_steps, reported)
        was_faded = self.faded
        was_fade_dir = self.fade_direction
        new_seg = len(self.segments)
        self.segments.append({})
        self.visits.append(Counter())
        self.blocked_cells.append(set())
        self.blocked_moves.append({})
        self.segment_info[new_seg] = SegmentInfo()
        self.segment, self.pos = new_seg, (0, 0)
        self.residual, self.pending, self.lost, self.anchor = grid_residual(shift), None, 0, _screen(frame)
        self._anchor_place = (self.segment, self.pos)
        self._anchor_pending = None
        self.faded = False
        self.in_battle = False
        self.segment_born = self.stats["placed"]
        self.segment_born_id = self.segment
        self.stats["new_segment"] += 1
        self.observe(frame, identified, shift)
        if prev_segment != new_seg:
            cur_pos_saved = self.pos
            self.segment = prev_segment
            self.faded = was_faded
            self.fade_direction = was_fade_dir
            self._link(new_seg, (0, 0), departure_pos=dep_pos)
            self.segment, self.pos = new_seg, cur_pos_saved
            self.faded = False
            if self.residual == (0, 0):
                self._try_merge(frame)
            self.prune_transient_segments()
        return "new_segment"

    def _warp_departure_pos(self, direction: Optional[str], max_steps: int = 0,
                            reported: Optional[int] = None) -> Cell:
        if not self.faded or self.pos is None:
            return self.pos
        seg = self.segments[self.segment] if 0 <= self.segment < len(self.segments) else None
        if not seg:
            return self.pos
        move_dir = direction if direction in DIRECTIONS else (
            self.fade_direction if self.fade_direction in DIRECTIONS else None
        )
        if move_dir in DIRECTIONS:
            dx, dy = DIRECTIONS[move_dir]
            if reported is not None and reported > 0:
                candidate = (self.pos[0] + dx * reported, self.pos[1] + dy * reported)
                door_c = self._door_at(self.segment, candidate)
                if door_c in seg and is_door(seg[door_c]) and max(abs(door_c[0] - candidate[0]), abs(door_c[1] - candidate[1])) <= DOOR_REACH:
                    return door_c
            reach = max(int(reported or 0), int(max_steps or 0), MAX_STEP_FILL)
            for k in range(1, min(reach, MAX_STEP_FILL) + 1):
                candidate = (self.pos[0] + dx * k, self.pos[1] + dy * k)
                c = seg.get(candidate)
                if c is not None and is_door(c):
                    return candidate
                for ox, oy in NEIGHBOURS_8:
                    nb = (candidate[0] + ox, candidate[1] + oy)
                    nc = seg.get(nb)
                    if nc is not None and is_door(nc) and (ox * dx + oy * dy) >= 0:
                        return nb
        near_here = self._door_at(self.segment, self.pos)
        if near_here in seg and is_door(seg[near_here]):
            return near_here
        return self.pos

    @staticmethod
    def _blocked_barrier_between(seg: Dict[Cell, MapCell], p: Cell, q: Cell) -> bool:
        if p == q:
            return False
        dx = q[0] - p[0]
        dy = q[1] - p[1]
        if max(abs(dx), abs(dy)) <= 1:
            return False
        steps = max(abs(dx), abs(dy))
        for k in range(1, steps):
            mx = int(round(p[0] + dx * k / steps))
            my = int(round(p[1] + dy * k / steps))
            mc = seg.get((mx, my))
            if mc is not None and mc.kind == BLOCKED and not is_door(mc):
                return True
        return False

    def _snap_warp_door_endpoint(
        self,
        segment: int,
        pos: Cell,
        move: Optional[str] = None,
        is_departure: bool = False,
    ) -> Cell:
        seg = self.segments[segment] if 0 <= segment < len(self.segments) else {}
        if not seg:
            return pos
        c = seg.get(pos)
        if c is not None and is_door(c):
            return pos
        if is_departure and move in DIRECTIONS:
            mdx, mdy = DIRECTIONS[move]
            for k in range(1, MAX_STEP_FILL + 2):
                cand = (pos[0] + mdx * k, pos[1] + mdy * k)
                if self._blocked_barrier_between(seg, pos, cand):
                    break
                d_cand = self._door_at(segment, cand)
                if (
                    d_cand in seg
                    and is_door(seg[d_cand])
                    and max(abs(d_cand[0] - cand[0]), abs(d_cand[1] - cand[1])) <= DOOR_REACH
                    and not self._blocked_barrier_between(seg, pos, d_cand)
                ):
                    return d_cand
        d = self._door_at(segment, pos)
        max_snap_reach = DOOR_SNAP_REACH if is_departure else DOOR_REACH
        if (
            d != pos
            and d in seg
            and is_door(seg[d])
            and max(abs(d[0] - pos[0]), abs(d[1] - pos[1])) <= max_snap_reach
            and not self._blocked_barrier_between(seg, pos, d)
        ):
            if (
                is_departure
                and move in DIRECTIONS
                and max(abs(d[0] - pos[0]), abs(d[1] - pos[1])) > DOOR_REACH
            ):
                mdx, mdy = DIRECTIONS[move]
                if ((d[0] - pos[0]) * mdx + (d[1] - pos[1]) * mdy) < 0:
                    return pos
            return d
        return pos

    def _has_doorway_within_reach(self, segment: int, pos: Cell, reach: int = DOOR_REACH) -> bool:
        seg = self.segments[segment] if 0 <= segment < len(self.segments) else {}
        if not seg:
            return False
        d = self._door_at(segment, pos)
        c = seg.get(d)
        if c is not None and is_door(c) and max(abs(d[0] - pos[0]), abs(d[1] - pos[1])) <= reach:
            return True
        for r_door in self.recessed_south_wall_doorways(segment):
            if max(abs(r_door[0] - pos[0]), abs(r_door[1] - pos[1])) <= reach:
                return True
        for dw in self.side_gatehouse_doorways(segment):
            for cell in dw["road_cells"] + dw["wall_cells"]:
                if max(abs(cell[0] - pos[0]), abs(cell[1] - pos[1])) <= reach:
                    return True
        return False

    def _link(self, segment: int, pos: Cell, departure_pos: Optional[Cell] = None) -> None:
        if not self.faded or self.in_battle or not self.since_battle_moved or segment == self.segment:
            return
        dep = self.pos if departure_pos is None else departure_pos
        move = self.fade_direction if self.fade_direction in DIRECTIONS else None
        if not self._is_scripted_cutscene_warp(self.segment, dep, segment, pos, move):
            dep = self._snap_warp_door_endpoint(self.segment, dep, move=move, is_departure=True)
            pos = self._snap_warp_door_endpoint(segment, pos, move=move, is_departure=False)
        if move is None:
            seg_a = self.segments[self.segment] if 0 <= self.segment < len(self.segments) else {}
            seg_b = self.segments[segment] if 0 <= segment < len(self.segments) else {}
            da = self._door_at(self.segment, dep)
            db = self._door_at(segment, pos)
            ca = seg_a.get(da)
            cb = seg_b.get(db)
            has_door_a = self._has_doorway_within_reach(self.segment, dep)
            has_door_b = self._has_doorway_within_reach(segment, pos)
            if (
                not has_door_a
                and not has_door_b
                and ca is not None
                and ca.kind not in (OCCUPIED, UNKNOWN)
                and "unknown" not in ca.tags
                and (cb is None or (cb.kind not in (OCCUPIED, UNKNOWN) and "unknown" not in cb.tags))
            ):
                return
        self.warps.append((self.step, self.segment, dep, segment, pos))
        self.warp_moves.append(move)
        left = self.segment
        if (self.info(left).name is None
                and (self._has_min_observations(left) or self._has_door_warp(left))
                and all(entry["segment"] != left for entry in self.naming_queue)):
            self.naming_queue.append({"segment": left, "exit": dep, "step": self.step, "marker": None,
                                      "reason": "door"})

    def _snap_within_segment(
        self,
        frame: np.ndarray,
        identified: Optional[Dict[Tuple[int, int, str], Any]] = None,
        was_off_grid: bool = False,
    ) -> Optional[Cell]:
        if not (0 <= self.segment < len(self.segments)):
            return None
        seg = self.segments[self.segment]
        if not seg or self.pos is None or has_bottom_dialogue_box(frame) or has_modal_preview_box(frame):
            return None
        a = _screen(frame)
        masked_cells = {key[:2] for key in TileRecognizer.overlay_tile_keys(frame)}
        local: Dict[Cell, Tuple[Optional[str], ...]] = {}
        local_pixels: Dict[Cell, np.ndarray] = {}
        blank_local: List[Cell] = []
        for (x, y), piece in _local_cells(a, (0, 0)):
            if (x, y) == (0, 0) or (x, y) in masked_cells:
                continue
            if int(piece.min()) == int(piece.max()):
                blank_local.append((x, y))
                continue
            local[(x, y)] = self._cell_hashes(split_quarters(piece))
            local_pixels[(x, y)] = piece
        if len(local) < 20:
            return None
        live_kinds: Dict[Cell, str] = {}
        if identified:
            quarter_tags: Dict[Cell, Dict[str, str]] = {}
            quarter_descriptions: Dict[Cell, Dict[str, Optional[str]]] = {}
            quarter_images: Dict[Cell, Dict[str, Optional[np.ndarray]]] = {}
            for (ix, iy, iq), tile in identified.items():
                img = getattr(tile, "image", None)
                quarter_tags.setdefault((ix, iy), {})[iq] = normalize_tabletop_tag(
                    tile.tag, tile.description, img
                )
                quarter_descriptions.setdefault((ix, iy), {})[iq] = tile.description
                quarter_images.setdefault((ix, iy), {})[iq] = img
            for cell in list(quarter_tags):
                quarter_tags[cell] = filter_cell_warp_quarter_tags(
                    quarter_tags[cell], quarter_descriptions.get(cell)
                )
            local_hashes_by_cell = {
                cell: {q: getattr(identified.get((cell[0], cell[1], q)), "hash", None) for q in QUARTERS}
                for cell in quarter_tags
            }
            patterned_floor_cells = infer_spatial_patterned_floor_cells(
                quarter_tags, quarter_descriptions, quarter_images, local_hashes_by_cell
            )
            for (x, y), h in local.items():
                if (x, y) in quarter_tags:
                    lk, _ = classify_cell_from_quarters(
                        (x, y),
                        quarter_tags,
                        quarter_descriptions,
                        quarter_images,
                        hashes=h,
                        patterned_floor_cells=patterned_floor_cells,
                        ledge_patterns=self.ledge_patterns,
                        left_ledge_patterns=self.left_ledge_patterns,
                        walk_patterns=self.walk_patterns,
                        allow_player_overhang=True,
                        allow_player_cap=True,
                    )
                    live_kinds[(x, y)] = lk
        visits = self.visits[self.segment] if self.segment < len(self.visits) else Counter()
        px, py = self.pos
        prior_window = 50
        pre_seg: Dict[Cell, MapCell] = {}
        n_recent_priors = 0
        for g_cell, c_cell in seg.items():
            if abs(g_cell[0] - px) <= 8 and abs(g_cell[1] - py) <= 8:
                pr = getattr(c_cell, "prior", None)
                if pr is not None and (self.step - int(pr[4]) > prior_window) and (self.step - c_cell.last_seen <= prior_window):
                    pk, pt, ph, pfs, pls, ppix = pr
                    pre_seg[g_cell] = MapCell(pk, pt, ph, pfs, pls, ppix)
                    n_recent_priors += 1
                elif not (self.step - c_cell.first_seen <= prior_window and self.step - c_cell.last_seen <= prior_window):
                    pre_seg[g_cell] = c_cell
        use_pre_seg = n_recent_priors >= 8
        scores: Dict[Cell, Dict[str, Any]] = {}
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                if abs(dx) + abs(dy) > 2:
                    continue
                cand = (px + dx, py + dy)
                if (dx, dy) != (0, 0) and self._blacks_out(frame, self.segment, cand, (0, 0)):
                    continue
                m, ov = self._screen_agreement(seg, local, cand, blank_local, local_pixels)
                m_pre, ov_pre = (
                    self._screen_agreement(pre_seg, local, cand, blank_local, local_pixels)
                    if use_pre_seg
                    else (0, 0)
                )
                vis_match = vis_total = 0
                lm_match = lm_mismatch = 0
                vis_blk = vis_wlk = 0
                for (lx, ly), h in local.items():
                    g = (cand[0] + lx, cand[1] + ly)
                    v = visits.get(g, 0)
                    if v > 0 and (lx, ly) in live_kinds:
                        lk = live_kinds[(lx, ly)]
                        if lk == BLOCKED:
                            vis_blk += 1
                        elif lk == WALKABLE:
                            vis_wlk += 1
                    c = seg.get(g)
                    if c is None or c.kind == OCCUPIED:
                        continue
                    matched = _cells_match(h, local_pixels.get((lx, ly)), c)
                    if v > 0:
                        vis_total += 1
                        if matched:
                            vis_match += 1
                    if is_door(c) or "sign" in c.tags:
                        if matched:
                            lm_match += 1
                        else:
                            lm_mismatch += 1
                cand_cell = seg.get(cand)
                on_blocked = (
                    cand_cell is not None
                    and cand_cell.kind == BLOCKED
                    and "obstacle" in cand_cell.tags
                    and visits.get(cand, 0) == 0
                )
                pre_cand_cell = pre_seg.get(cand) if use_pre_seg else cand_cell
                pre_on_blocked = (
                    pre_cand_cell is not None
                    and pre_cand_cell.kind == BLOCKED
                    and "obstacle" in pre_cand_cell.tags
                    and visits.get(cand, 0) == 0
                )
                scores[(dx, dy)] = {
                    "pos": cand,
                    "m": m,
                    "ov": ov,
                    "frac": m / ov if ov else 0.0,
                    "m_pre": m_pre,
                    "ov_pre": ov_pre,
                    "frac_pre": m_pre / ov_pre if ov_pre else 0.0,
                    "vis_match": vis_match,
                    "vis_total": vis_total,
                    "lm_match": lm_match,
                    "lm_mismatch": lm_mismatch,
                    "vis_blk": vis_blk,
                    "vis_wlk": vis_wlk,
                    "on_blocked": on_blocked,
                    "pre_on_blocked": pre_on_blocked,
                }
        s0 = scores.get((0, 0))
        if s0 is None:
            return None
        cands = []
        for d, sc in scores.items():
            if d == (0, 0):
                continue
            self_per = pixel_diff(a, a, d[0] * GRID_SKIP, -d[1] * GRID_SKIP)
            if self_per is not None and self_per <= 0.01:
                continue
            dist = abs(d[0]) + abs(d[1])
            qualifies = False
            used_pre = False
            if sc["ov"] >= 20 and not sc["on_blocked"]:
                if sc["frac"] >= 0.85 and (
                    sc["frac"] - s0["frac"] >= 0.08
                    or (sc["lm_match"] > s0["lm_match"] and sc["lm_mismatch"] < s0["lm_mismatch"] and sc["frac"] - s0["frac"] >= 0.04)
                    or (sc["vis_total"] >= 4 and sc["vis_match"] == sc["vis_total"] and s0["vis_match"] < s0["vis_total"] and sc["frac"] - s0["frac"] >= 0.05)
                    or (s0["on_blocked"] and sc["vis_blk"] <= s0["vis_blk"] and sc["frac"] - s0["frac"] >= 0.04)
                ):
                    qualifies = True
                elif (
                    was_off_grid
                    and dist == 1
                    and sc["frac"] - s0["frac"] >= 0.08
                    and sc["vis_total"] >= 3
                    and sc["vis_match"] == sc["vis_total"]
                    and s0["vis_match"] < s0["vis_total"]
                ):
                    qualifies = True
                elif (
                    dist == 1
                    and s0["vis_blk"] >= 3
                    and sc["vis_blk"] == 0
                    and sc["vis_wlk"] > s0["vis_wlk"]
                ):
                    qualifies = True
            if (
                not qualifies
                and use_pre_seg
                and sc["ov_pre"] >= 20
                and not sc["pre_on_blocked"]
                and sc["frac_pre"] >= 0.85
                and sc["frac_pre"] - s0["frac_pre"] >= 0.15
            ):
                qualifies = True
                used_pre = True
            if qualifies:
                eff_frac = sc["frac_pre"] if used_pre else sc["frac"]
                eff_m = sc["m_pre"] if used_pre else sc["m"]
                cands.append(((eff_frac, -sc["vis_blk"], sc["vis_wlk"], eff_m, -dist), sc["pos"], used_pre))
        if not cands:
            return None
        cands.sort(reverse=True)
        best_pos = cands[0][1]
        used_pre_snap = bool(cands[0][2])
        snap_dx = best_pos[0] - px
        snap_dy = best_pos[1] - py
        if (snap_dx, snap_dy) != (0, 0):
            for g_cell, c_cell in list(seg.items()):
                pr = getattr(c_cell, "prior", None)
                if pr is None or len(pr) < 6:
                    continue
                pk, pt, ph, pfs, pls, ppix = pr[:6]
                is_recent = used_pre_snap and (self.step - int(pls) > prior_window) and (self.step - c_cell.last_seen <= prior_window)
                is_shifted = False
                if not is_recent and c_cell.hashes != ph:
                    nb = seg.get((g_cell[0] + snap_dx, g_cell[1] + snap_dy))
                    if nb is not None:
                        nb_pr = getattr(nb, "prior", None)
                        nb_p = MapCell(*nb_pr[:6]) if (nb_pr is not None and len(nb_pr) >= 6) else None
                        if _cells_match(c_cell.hashes, c_cell.pixels, nb) or (
                            nb_p is not None and _cells_match(c_cell.hashes, c_cell.pixels, nb_p)
                        ):
                            is_shifted = True
                if is_recent or is_shifted:
                    seg[g_cell] = MapCell(pk, pt, ph, pfs, pls, ppix)
            self._heal_drift_swaths(self.segment)
            self._heal_aliased_merged_doors()
            self._heal_visited_ground(self.segment)
            self._heal_aliased_merged_doors()
        self.stats["within_segment_snaps"] += 1
        return best_pos

    @staticmethod
    def _overlay_masked_cells(frame: np.ndarray, shift: Cell = (0, 0)) -> set:
        masked = {key[:2] for key in TileRecognizer.overlay_tile_keys(frame)}
        if shift != (0, 0) and masked:
            extra = set()
            for x, y in masked:
                extra.add((x, y + 1))
                extra.add((x, y - 1))
            masked |= extra
        return masked

    def _blacks_out(
        self,
        frame: np.ndarray,
        segment: int,
        pos: Cell,
        shift: Cell = (0, 0),
        anchor_delta: Optional[Cell] = None,
    ) -> bool:
        seg = self.segments[segment]
        masked = self._overlay_masked_cells(frame, shift)
        anchor_cells = (
            dict(_local_cells(self.anchor, (0, 0)))
            if (anchor_delta is not None and self.anchor is not None and shift == (0, 0))
            else None
        )
        n = 0
        for (x, y), piece in _local_cells(_screen(frame), shift):
            if (x, y) in masked:
                continue
            old = seg.get((pos[0] + x, pos[1] + y))
            if old is not None and old.pixels is not None:
                if old.pixels.shape == (GRID_SKIP, GRID_SKIP) and (
                    int(old.pixels[:12, :].max()) <= BLACK_LEVEL < int(old.pixels[12:, :].max())
                    or int(old.pixels[4:, :].max()) <= BLACK_LEVEL < int(old.pixels[:4, :].max())
                ):
                    continue
                if not _still_lit(piece, old.pixels).all():
                    if anchor_cells is not None:
                        anc_piece = anchor_cells.get((x + anchor_delta[0], y + anchor_delta[1]))
                        if anc_piece is None or not _still_lit(anc_piece, old.pixels).all():
                            continue
                    n += 1
        return n >= BLACKOUT_CELLS

    def _wipe_closing(self, frame: np.ndarray) -> bool:
        seg, shift = self.segments[self.segment], tuple((-r) % GRID_SKIP for r in self.residual)
        a = _screen(frame)
        cells_by_xy = dict(_local_cells(a, shift))
        half = GRID_SKIP // 2
        top_black = sum(1 for x in range(-4, 6) if (x, 4) in cells_by_xy and cells_by_xy[(x, 4)].max() <= BLACK_LEVEL)
        bot_black = sum(1 for x in range(-4, 6) if (x, -4) in cells_by_xy and cells_by_xy[(x, -4)].max() <= BLACK_LEVEL)
        left_black = sum(1 for y in range(-4, 5) if (-4, y) in cells_by_xy and cells_by_xy[(-4, y)].max() <= BLACK_LEVEL)
        right_black = sum(1 for y in range(-4, 5) if (5, y) in cells_by_xy and cells_by_xy[(5, y)].max() <= BLACK_LEVEL)
        black = white = darkened = compressed = 0
        best_same = 0
        best_changed = 999
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                same = changed = b = w = d = c = 0
                for (x, y), piece in cells_by_xy.items():
                    if (x, y) == (0, 0):
                        continue
                    old = seg.get((self.pos[0] + dx + x, self.pos[1] + dy + y))
                    if old is None or old.pixels is None:
                        if int(piece.max()) > BLACK_LEVEL:
                            changed += 1
                        continue
                    new, prior = piece.astype(int), np.squeeze(old.pixels).astype(int)
                    if prior.shape == (GRID_SKIP, GRID_SKIP) and (
                        int(prior[:12, :].max()) <= BLACK_LEVEL < int(prior[12:, :].max())
                        or int(prior[4:, :].max()) <= BLACK_LEVEL < int(prior[:4, :].max())
                    ):
                        continue
                    lit = _still_lit(new, prior)
                    if not lit.all():
                        b += 1
                    if new.min() >= WHITE_LEVEL and new.min() == new.max() and prior.min() < WHITE_LEVEL:
                        w += 1
                    if new.max() <= DARK_LEVEL and prior.max() >= BRIGHT_LEVEL:
                        d += 1
                    old_span = int(prior.max()) - int(prior.min())
                    new_span = int(new.max()) - int(new.min())
                    if old_span >= 24 and new_span <= old_span - 16:
                        c += 1
                    lit_quarters = [
                        (slice(qy, qy + half), slice(qx, qx + half))
                        for qy in (0, half)
                        for qx in (0, half)
                        if new[qy:qy + half, qx:qx + half].max() > BLACK_LEVEL
                        and prior[qy:qy + half, qx:qx + half].max() > BLACK_LEVEL
                    ]
                    if not lit_quarters:
                        continue
                    if all(np.mean(new[q] != prior[q]) < WIPE_CELL_CHANGE for q in lit_quarters):
                        same += 1
                    else:
                        changed += 1
                if (dx, dy) == (0, 0):
                    black, white, darkened, compressed = b, w, d, c
                if (same, -changed) > (best_same, -best_changed):
                    best_same, best_changed = same, changed
        if black >= BLACKOUT_CELLS and best_changed <= 2 and best_same >= WIPE_SAME_RATIO * best_changed:
            return True
        if top_black >= 8 and bot_black >= 8 and left_black >= 7 and right_black >= 7 and black >= IRIS_WIPE_CELLS:
            return True
        if white >= TRANSITION_FLASH_CELLS:
            return True
        p2, p98 = np.percentile(a, (2, 98))
        if darkened >= TRANSITION_FLASH_CELLS and p98 <= DARK_LEVEL:
            return True
        if compressed >= TRANSITION_FLASH_CELLS and (p98 - p2) <= 96:
            return True
        mid_tone = sum(
            1 for piece in cells_by_xy.values()
            if int(piece.max()) > BLACK_LEVEL
            and int(piece.min()) < int(piece.max())
            and (int(piece.min()) > BLACK_LEVEL or np.any((piece > BLACK_LEVEL) & (piece < WHITE_LEVEL)))
        )
        structured = sum(
            1 for piece in cells_by_xy.values()
            if int(piece.max()) > BLACK_LEVEL and int(piece.min()) < int(piece.max())
        )
        if cells_by_xy and mid_tone < MIN_MID_TONE_CELLS and not (best_same == 0 and structured >= 15 and mid_tone >= 8):
            return True
        if self.anchor is not None and is_wavy_scanline_wipe_against(self.anchor, a):
            return True
        return False

    def _grid_shift(self, frame: np.ndarray) -> Cell:
        shift = grid_offset(frame) or (0, 0)
        if shift != (0, 0):
            self.stats["off_grid_unplaced"] += 1
        return shift

    def _known_warp_targets(self, direction: Optional[str] = None, max_steps: int = 0,
                            reported: Optional[int] = None, for_merge: bool = False) -> set:
        targets = set()
        if not for_merge:
            if not self.faded or self.pos is None:
                return targets
            cur_seg, cur_pos = self.resolve(self.segment, self.pos)
            dep_pos = self._warp_departure_pos(direction, max_steps, reported)
            for idx, (_, a, pa, b, pb) in enumerate(self.warps):
                m = self.warp_moves[idx] if idx < len(self.warp_moves) else None
                if self._is_scripted_cutscene_warp(a, pa, b, pb, m):
                    continue
                ra, rpa = self.resolve(a, pa)
                rb, rpb = self.resolve(b, pb)
                if (
                    ra == rb
                    or self._is_phantom_interior_ground_warp_endpoint(ra, rpa)
                    or self._is_phantom_interior_ground_warp_endpoint(rb, rpb)
                ):
                    continue
                if ra == cur_seg and (
                    self._same_door(cur_seg, rpa, cur_pos) or self._same_door(cur_seg, rpa, dep_pos)
                ):
                    targets.add((rb, self._door_at(rb, rpb)))
                if rb == cur_seg and (
                    self._same_door(cur_seg, rpb, cur_pos) or self._same_door(cur_seg, rpb, dep_pos)
                ):
                    targets.add((ra, self._door_at(ra, rpa)))
            return targets
        cur_seg = self.segment
        for idx, (_, a, pa, b, pb) in enumerate(self.warps):
            m = self.warp_moves[idx] if idx < len(self.warp_moves) else None
            if self._is_scripted_cutscene_warp(a, pa, b, pb, m):
                continue
            ra, rpa = self.resolve(a, pa)
            rb, rpb = self.resolve(b, pb)
            if (
                rb != cur_seg
                or ra == cur_seg
                or self._is_phantom_interior_ground_warp_endpoint(ra, rpa)
                or self._is_phantom_interior_ground_warp_endpoint(rb, rpb)
            ):
                continue
            for idx2, (_, a2, pa2, b2, pb2) in enumerate(self.warps):
                m2 = self.warp_moves[idx2] if idx2 < len(self.warp_moves) else None
                if self._is_scripted_cutscene_warp(a2, pa2, b2, pb2, m2):
                    continue
                ra2, rpa2 = self.resolve(a2, pa2)
                rb2, rpb2 = self.resolve(b2, pb2)
                if (
                    ra2 == rb2
                    or cur_seg in (ra2, rb2)
                    or self._is_phantom_interior_ground_warp_endpoint(ra2, rpa2)
                    or self._is_phantom_interior_ground_warp_endpoint(rb2, rpb2)
                ):
                    continue
                if ra2 == ra and self._same_door(ra, rpa, rpa2):
                    db2 = self._door_at(rb2, rpb2)
                    targets.add((rb2, (db2[0] + self.pos[0] - rpb[0], db2[1] + self.pos[1] - rpb[1])))
                if rb2 == ra and self._same_door(ra, rpa, rpb2):
                    da2 = self._door_at(ra2, rpa2)
                    targets.add((ra2, (da2[0] + self.pos[0] - rpb[0], da2[1] + self.pos[1] - rpb[1])))
        return targets

    def _try_merge(self, frame: np.ndarray) -> None:
        if (
            self.segment == 0
            or self.segment != getattr(self, "segment_born_id", len(self.segments) - 1)
            or bool(self.info(self.segment).name)
            or self.stats["placed"] - self.segment_born > MERGE_WINDOW
            or getattr(self, "_last_merge_try_pos", None) == (self.segment, self.pos)
        ):
            return
        banner_or_box = bool(has_bottom_location_banner(frame) or has_bottom_dialogue_box(frame))
        if not banner_or_box:
            self._last_merge_try_pos = (self.segment, self.pos)
        warp_targets = self._known_warp_targets(for_merge=True)
        found = self.relocalise(frame, exclude=self.segment, warp_targets=warp_targets)
        if found is None:
            return
        self._last_merge_try_pos = (self.segment, self.pos)
        target, target_pos = found
        if self.names_differ(self.segment, target):
            return
        offset = (target_pos[0] - self.pos[0], target_pos[1] - self.pos[1])
        if self.merge_breaks_doors(self.segment, target, offset):
            alt_offset = None
            for t_seg, t_pos in warp_targets:
                if t_seg == target:
                    cand = (t_pos[0] - self.pos[0], t_pos[1] - self.pos[1])
                    if not self.merge_breaks_doors(self.segment, target, cand):
                        alt_offset = cand
                        break
            if alt_offset is None:
                ov = self.overlap(self.segment, target)
                if (
                    ov is not None
                    and ov["agreement"] >= CONSOLIDATE_MIN_AGREEMENT
                    and not self.merge_breaks_doors(self.segment, target, ov["offset"])
                ):
                    alt_offset = ov["offset"]
            if alt_offset is None:
                self.stats["merge_door_vetoes"] += 1
                return
            offset = alt_offset
        self._merge(self.segment, target, offset)
        if self.segment == target and self.pos != target_pos:
            self.pos = target_pos

    def _heal_subcell_merged_overwrites(self) -> int:
        healed = 0
        for si, seg_t in enumerate(self.segments):
            if not seg_t or si in self.merged_into:
                continue
            by_ls: Dict[int, List[Tuple[Cell, MapCell, Tuple[Any, ...]]]] = {}
            for g, c in seg_t.items():
                pr = getattr(c, "prior", None)
                if pr is not None and len(pr) >= 6 and c.first_seen == c.last_seen and int(pr[4]) < c.first_seen:
                    by_ls.setdefault(c.last_seen, []).append((g, c, pr))
            for t_cand, items in by_ls.items():
                if len(items) < 20:
                    continue
                matches_pr = sum(1 for _, c, pr in items if _cells_match(c.hashes, c.pixels, MapCell(*pr[:6])))
                if matches_pr < 0.25 * len(items):
                    for g, _c, pr in items:
                        seg_t[g] = MapCell(*pr[:6])
                        healed += 1
                    for g, c in list(seg_t.items()):
                        if (
                            c.first_seen == t_cand
                            and c.last_seen == t_cand
                            and getattr(c, "prior", None) is None
                            and self.visits[si].get(g, 0) == 0
                        ):
                            seg_t.pop(g, None)
        if healed:
            self._invalidate_query_caches()
        return healed

    def _merge(self, source: int, target: int, offset: Cell) -> None:
        dx, dy = offset
        src, dst = self.segments[source], self.segments[target]
        while len(self.blocked_cells) <= max(source, target):
            self.blocked_cells.append(set())
        while len(self.blocked_moves) <= max(source, target):
            self.blocked_moves.append({})
        reg_ov = self.overlap(source, target)
        is_subcell_source = (
            len(src) <= 95
            and len(self.visits[source]) <= 1
            and (reg_ov is None or reg_ov.get("matches", 0) < 15)
        )
        for (x, y), c in src.items():
            g = (x + dx, y + dy)
            old = dst.get(g)
            if is_subcell_source and old is not None and old.kind not in (OCCUPIED, UNKNOWN):
                continue
            if old is not None and (is_door(old) or old.kind != OCCUPIED) and (
                c.kind in (OCCUPIED, UNKNOWN) or not c.tags or "player" in c.tags
            ):
                continue
            if (
                old is not None
                and old.kind == WALKABLE
                and self.visits[target].get(g, 0) > 0
                and c.kind == BLOCKED
                and self.visits[source].get((x, y), 0) == 0
                and self._is_traversed_dark_walkway_cell(target, g, old)
            ):
                continue
            promote_visited_dark = (
                old is not None
                and old.kind == BLOCKED
                and self.visits[target].get(g, 0) == 0
                and c.kind == WALKABLE
                and self.visits[source].get((x, y), 0) > 0
                and self._is_traversed_dark_walkway_cell(source, (x, y), c)
            )
            if old is None or old.kind in (OCCUPIED, UNKNOWN) or c.last_seen >= old.last_seen or promote_visited_dark:
                if (
                    old is not None
                    and old.kind not in (OCCUPIED, UNKNOWN)
                    and old.hashes != c.hashes
                    and getattr(c, "prior", None) is None
                ):
                    c.prior = getattr(old, "prior", None) or (
                        old.kind,
                        old.tags,
                        old.hashes,
                        old.first_seen,
                        old.last_seen,
                        old.pixels.copy() if old.pixels is not None else None,
                    )
                dst[g] = c
        for (x, y), v in self.visits[source].items():
            self.visits[target][(x + dx, y + dy)] += v
        for (x, y) in self.blocked_cells[source]:
            g = (x + dx, y + dy)
            if self.visits[target].get(g, 0) == 0:
                self.blocked_cells[target].add(g)
        for (x, y), dirs in self.blocked_moves[source].items():
            g = (x + dx, y + dy)
            valid_dirs = {d for d in dirs if d in DIRECTIONS}
            if valid_dirs:
                self.blocked_moves[target].setdefault(g, set()).update(valid_dirs)
        self.trail = [(t, target, (p[0] + dx, p[1] + dy)) if si == source else (t, si, p)
                      for t, si, p in self.trail]

        def moved(si: int, p: Optional[Cell]) -> Tuple[int, Optional[Cell]]:
            if si != source or p is None:
                return si, p
            return target, (p[0] + dx, p[1] + dy)

        for entry in self.naming_queue:
            entry["segment"], entry["exit"] = moved(entry["segment"], entry["exit"])
        absorbed, kept = self.segment_info.pop(source, SegmentInfo()), self.info(target)
        shifted_locs = [
            dict(loc, pos=(loc["pos"][0] + dx, loc["pos"][1] + dy))
            for loc in (getattr(absorbed, "localities", None) or ())
            if loc.get("pos") is not None
        ]
        if absorbed.name and (absorbed.kind == OUTDOORS or kept.kind == OUTDOORS):
            src_cells = list(self.segments[source].keys())
            if src_cells:
                cx = int(round(sum(x for x, _ in src_cells) / len(src_cells))) + dx
                cy = int(round(sum(y for _, y in src_cells) / len(src_cells))) + dy
                if not any((l.get("name") or "").casefold() == absorbed.name.casefold() for l in shifted_locs):
                    shifted_locs.append({
                        "name": absorbed.name,
                        "pos": (cx, cy),
                        "description": absorbed.description,
                        "episode": absorbed.episode,
                    })
        if kept.name is None:
            absorbed.aliases += kept.aliases
            absorbed.localities = list(getattr(kept, "localities", None) or []) + shifted_locs
            self.segment_info[target] = absorbed
        else:
            if getattr(kept, "localities", None) is None:
                kept.localities = []
            for loc in shifted_locs:
                if not any(
                    (el.get("name") or "").casefold() == (loc.get("name") or "").casefold()
                    and tuple(el.get("pos", ())) == tuple(loc.get("pos", ()))
                    for el in kept.localities
                ):
                    kept.localities.append(loc)
            if absorbed.name is not None:
                kept.aliases.append((absorbed.name, absorbed.description))
                if absorbed.name != kept.name:
                    kept.needs_merge_rename = True
        self.merged_into[source] = (target, (dx, dy))
        self.segments[source] = {}
        self.visits[source] = Counter()
        self.blocked_cells[source] = set()
        self.blocked_moves[source] = {}
        if self.segment == source:
            self.segment, self.pos = target, (self.pos[0] + dx, self.pos[1] + dy)
        self._clean_warps()
        self._heal_visited_ground(target)
        self.stats["merged"] += 1

    def _clean_warps(self) -> None:
        trail_transitions: Dict[int, Tuple[int, Cell, int, Cell]] = {}
        trail_list = getattr(self, "trail", None) or ()
        for i in range(len(trail_list) - 1):
            t1, s1, p1 = trail_list[i]
            t2, s2, p2 = trail_list[i + 1]
            if s1 != s2:
                rs1, rp1 = self.resolve(s1, p1)
                rs2, rp2 = self.resolve(s2, p2)
                if rs1 != rs2 and 0 <= t2 - t1 <= 20:
                    for step_k in range(t1, t2 + 1):
                        trail_transitions[step_k] = (rs1, rp1, rs2, rp2)
        new_warps: List[Tuple[int, int, Cell, int, Cell]] = []
        new_moves: List[Optional[str]] = []
        for (t, a, pa, b, pb), m in zip(self.warps, self.warp_moves):
            ra, rpa = self.resolve(a, pa)
            rb, rpb = self.resolve(b, pb)
            if ra == rb:
                continue
            tr = trail_transitions.get(t)
            if tr is not None:
                rs1, rp1, rs2, rp2 = tr
                if rs1 == ra and rs2 == rb:
                    seg_a = self.segments[ra] if 0 <= ra < len(self.segments) else {}
                    seg_b = self.segments[rb] if 0 <= rb < len(self.segments) else {}
                    if rp1 != rpa and seg_a:
                        d_rp1 = self._door_at(ra, rp1)
                        if (
                            (
                                d_rp1 in seg_a
                                and is_door(seg_a[d_rp1])
                                and max(abs(d_rp1[0] - rp1[0]), abs(d_rp1[1] - rp1[1])) <= DOOR_REACH
                                and max(abs(d_rp1[0] - rpa[0]), abs(d_rp1[1] - rpa[1])) > DOOR_REACH
                            )
                            or self._blocked_barrier_between(seg_a, rp1, rpa)
                        ):
                            rpa = d_rp1
                        elif (
                            m in DIRECTIONS
                            and max(abs(rpa[0] - rp1[0]), abs(rpa[1] - rp1[1])) > DOOR_REACH
                            and ((rpa[0] - rp1[0]) * DIRECTIONS[m][0] + (rpa[1] - rp1[1]) * DIRECTIONS[m][1]) < 0
                            and not (
                                self.info(ra).kind == OUTDOORS
                                and d_rp1 in seg_a
                                and is_door(seg_a[d_rp1])
                                and max(abs(d_rp1[0] - rp1[0]), abs(d_rp1[1] - rp1[1])) <= 2
                            )
                        ):
                            rpa = rp1
                    if rp2 != rpb and seg_b:
                        d_rp2 = self._door_at(rb, rp2)
                        if (
                            (
                                d_rp2 in seg_b
                                and is_door(seg_b[d_rp2])
                                and max(abs(d_rp2[0] - rp2[0]), abs(d_rp2[1] - rp2[1])) <= DOOR_REACH
                                and max(abs(d_rp2[0] - rpb[0]), abs(d_rp2[1] - rpb[1])) > DOOR_REACH
                            )
                            or self._blocked_barrier_between(seg_b, rp2, rpb)
                        ):
                            rpb = d_rp2
                        elif (
                            max(abs(rpb[0] - rp2[0]), abs(rpb[1] - rp2[1])) > DOOR_REACH
                            and not (rpb in seg_b and is_door(seg_b[rpb]))
                            and (
                                d_rp2 not in seg_b
                                or not is_door(seg_b[d_rp2])
                                or max(abs(d_rp2[0] - rp2[0]), abs(d_rp2[1] - rp2[1])) > DOOR_REACH
                            )
                        ):
                            rpb = rp2
            if not self._is_scripted_cutscene_warp(ra, rpa, rb, rpb, m):
                rpa = self._snap_warp_door_endpoint(ra, rpa, move=m, is_departure=True)
                rpb = self._snap_warp_door_endpoint(rb, rpb, move=m, is_departure=False)
            new_warps.append((t, ra, rpa, rb, rpb))
            new_moves.append(m)
        warp_steps = {w[0] for w in new_warps}
        for i in range(len(trail_list) - 1):
            t1, s1, p1 = trail_list[i]
            t2, s2, p2 = trail_list[i + 1]
            if s1 != s2 and p2 == (0, 0) and 0 < t2 - t1 <= 6:
                if not any(tk in warp_steps for tk in range(t1, t2 + 1)):
                    rs1, rp1 = self.resolve(s1, p1)
                    rs2, rp2 = self.resolve(s2, p2)
                    if (
                        rs1 != rs2
                        and self._has_doorway_within_reach(rs1, rp1)
                        and self._has_doorway_within_reach(rs2, rp2)
                    ):
                        rpa = self._snap_warp_door_endpoint(rs1, rp1, move=None, is_departure=True)
                        rpb = self._snap_warp_door_endpoint(rs2, rp2, move=None, is_departure=False)
                        new_warps.append((t2, rs1, rpa, rs2, rpb))
                        new_moves.append(None)
                        warp_steps.add(t2)
        one_door_segs = set()
        for si in range(1, len(self.segments)):
            seg_si = self.segments[si]
            if not seg_si or si in self.merged_into or self.info(si).kind == OUTDOORS:
                continue
            doors_si = [g for g, c in seg_si.items() if is_door(c)]
            if doors_si and all(max(abs(g[0] - doors_si[0][0]), abs(g[1] - doors_si[0][1])) <= 2 for g in doors_si):
                one_door_segs.add(si)
        if one_door_segs and new_warps:
            by_pair: Dict[Tuple[int, int], List[Tuple[int, int, Cell]]] = defaultdict(list)
            for idx, (t, ra, rpa, rb, rpb) in enumerate(new_warps):
                if ra in one_door_segs and rb != ra:
                    by_pair[(ra, rb)].append((idx, t, self._door_at(rb, rpb)))
                elif rb in one_door_segs and ra != rb:
                    by_pair[(rb, ra)].append((idx, t, self._door_at(ra, rpa)))
            clusters_by_pair: Dict[Tuple[int, int], List[List[Tuple[int, int, Cell]]]] = {}
            for pair_key, items in by_pair.items():
                clusters: List[List[Tuple[int, int, Cell]]] = []
                for item in items:
                    pd = item[2]
                    placed = False
                    for cl in clusters:
                        if any(max(abs(pd[0] - x[2][0]), abs(pd[1] - x[2][1])) <= 2 for x in cl):
                            cl.append(item)
                            placed = True
                            break
                    if not placed:
                        clusters.append([item])
                clusters_by_pair[pair_key] = clusters
            drop_indices = set()
            dedup_changed = True
            while dedup_changed:
                dedup_changed = False
                exclusive_pdoors = [
                    (rseg, pseg, pd)
                    for (rseg, pseg), cls in clusters_by_pair.items()
                    if len(cls) == 1
                    for _, _, pd in cls[0]
                ]
                for (rseg, pseg), cls in list(clusters_by_pair.items()):
                    if len(cls) <= 1:
                        continue
                    non_colliding = [
                        cl for cl in cls
                        if not any(
                            o_rseg != rseg and o_pseg == pseg and max(abs(item[2][0] - o_pd[0]), abs(item[2][1] - o_pd[1])) <= 2
                            for item in cl
                            for o_rseg, o_pseg, o_pd in exclusive_pdoors
                        )
                    ]
                    if len(non_colliding) == 1:
                        keep_cl = non_colliding[0]
                    else:
                        cand_cls = non_colliding if non_colliding else cls
                        seg_p = self.segments[pseg] if 0 <= pseg < len(self.segments) else {}
                        keep_cl = max(
                            cand_cls,
                            key=lambda cl: (
                                any(item[2] in seg_p and is_door(seg_p[item[2]]) for item in cl),
                                len(cl),
                                -min(item[1] for item in cl),
                            ),
                        )
                    for cl in cls:
                        if cl is not keep_cl:
                            for idx, _, _ in cl:
                                drop_indices.add(idx)
                    clusters_by_pair[(rseg, pseg)] = [keep_cl]
                    dedup_changed = True
            if drop_indices:
                new_warps = [w for idx, w in enumerate(new_warps) if idx not in drop_indices]
                new_moves = [m for idx, m in enumerate(new_moves) if idx not in drop_indices]
        self.warps, self.warp_moves = new_warps, new_moves

    @staticmethod
    def _collect_offset_votes(local_hashes: Dict[Cell, Tuple[Optional[str], ...]],
                              index: Dict[Tuple[Optional[str], ...], List[Cell]],
                              block_index: Dict[Tuple[Any, ...], List[Cell]]) -> Counter:
        votes: Counter = Counter()
        for (x, y), h in local_hashes.items():
            places = index.get(h, ())
            if len(places) <= RELOCALISE_MAX_FANOUT:
                for p in places:
                    votes[(p[0] - x, p[1] - y)] += 1
            if (x + 1, y) in local_hashes and (x, y + 1) in local_hashes and (x + 1, y + 1) in local_hashes:
                sig = (h, local_hashes[(x + 1, y)], local_hashes[(x, y + 1)], local_hashes[(x + 1, y + 1)])
                b_places = block_index.get(sig, ())
                if len(b_places) <= RELOCALISE_MAX_FANOUT:
                    for p in b_places:
                        votes[(p[0] - x, p[1] - y)] += 2
        if not votes:
            b_counts = [
                len(block_index[sig]) for (x, y), h in local_hashes.items()
                if (x + 1, y) in local_hashes and (x, y + 1) in local_hashes and (x + 1, y + 1) in local_hashes
                and (sig := (h, local_hashes[(x + 1, y)], local_hashes[(x, y + 1)],
                             local_hashes[(x + 1, y + 1)])) in block_index
            ]
            if b_counts:
                cap = min(b_counts) * 2
                for (x, y), h in local_hashes.items():
                    if (x + 1, y) in local_hashes and (x, y + 1) in local_hashes and (x + 1, y + 1) in local_hashes:
                        sig = (h, local_hashes[(x + 1, y)], local_hashes[(x, y + 1)], local_hashes[(x + 1, y + 1)])
                        b_places = block_index.get(sig, ())
                        if len(b_places) <= cap:
                            for p in b_places:
                                votes[(p[0] - x, p[1] - y)] += 1
        return votes

    def _subcell_single_screen_overlap(self, source: int, target: int) -> Optional[Dict[str, Any]]:
        seg_si = self.segments[source] if 0 <= source < len(self.segments) else {}
        seg_dst = self.segments[target] if 0 <= target < len(self.segments) else {}
        if not seg_si or not seg_dst or len(seg_si) > 95 or len(self.visits[source]) > 1:
            return None
        im = np.zeros((144, 160), dtype=np.uint8)
        for (x, y), mc in seg_si.items():
            r = 4 - y
            c = x + 4
            if 0 <= r < 9 and 0 <= c < 10 and mc.pixels is not None:
                im[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16] = mc.pixels
        masked = self._overlay_masked_cells(im[:, :, None], (0, 8))
        _, _, _, index, block_index, _ = self._segment_index(target)
        best = None
        for dx, dy in ((0, 8), (0, 15), (0, 1), (0, 7), (0, 4), (0, 12), (8, 0), (15, 0), (1, 0)):
            local: Dict[Cell, Tuple[Optional[str], ...]] = {}
            lp: Dict[Cell, np.ndarray] = {}
            ranks: Dict[Cell, Tuple[bytes, ...]] = {}
            blank: List[Cell] = []
            for (x, y), piece in _local_cells(im, (dx, dy)):
                if (x, y) == (0, 0) or (x, y) not in seg_si or (x, y) in masked:
                    continue
                if int(piece.min()) == int(piece.max()):
                    blank.append((x, y))
                    continue
                local[(x, y)] = self._cell_hashes(split_quarters(piece))
                lp[(x, y)] = piece
                rs = _quarter_rank_signature(piece)
                if rs is not None:
                    ranks[(x, y)] = rs
            if len(local) < 15:
                continue
            votes = self._collect_offset_votes(local, index, block_index)
            if ranks:
                rv = self._collect_offset_votes(ranks, index, {})
                for off, cnt in rv.items():
                    if cnt > votes[off]:
                        votes[off] = cnt
            for off, v in votes.most_common(RELOCALISE_CANDIDATES):
                m, ov = self._screen_agreement(seg_dst, local, off, blank, lp)
                if ov >= 25 and m >= 30 and m >= 0.75 * ov:
                    score = (m, m / ov, v)
                    if best is None or score > best[0]:
                        best = (score, off, m, ov, v)
        if best is None:
            return None
        _, off, m, ov, v = best
        return {
            "offset": off,
            "matches": m,
            "shared": ov,
            "agreement": m / ov,
            "votes": max(v, m),
            "rival": 0,
            "rival_agreement": 0.0,
        }

    def _transient_offset(self, si: int, target_seg: int, fallback_pos: Cell) -> Cell:
        from .render import render_segment

        seg_si = self.segments[si]
        seg_dst = self.segments[target_seg]
        if not seg_si or not seg_dst:
            return fallback_pos
        sub_ov = self._subcell_single_screen_overlap(si, target_seg)
        if sub_ov is not None:
            return sub_ov["offset"]
        canvas = render_segment(self, si, trail=False, doors=False)
        if canvas is None:
            return fallback_pos
        x0_si, y1_si = min(g[0] for g in seg_si), max(g[1] for g in seg_si)
        a_si = canvas[:, :, 0]
        index: Dict[Tuple[Optional[str], ...], List[Cell]] = defaultdict(list)
        for g, mc in seg_dst.items():
            if mc.kind != OCCUPIED:
                index[mc.hashes].append(g)
        best = (0, fallback_pos)
        for dy in (0, 4, 8, 12, 15, 1):
            for dx in (0, 4, 8, 12):
                cells: Dict[Cell, Tuple[Optional[str], ...]] = {}
                for r in range((a_si.shape[0] - dy) // GRID_SKIP):
                    for c in range((a_si.shape[1] - dx) // GRID_SKIP):
                        piece = a_si[dy + r * GRID_SKIP:dy + (r + 1) * GRID_SKIP,
                                     dx + c * GRID_SKIP:dx + (c + 1) * GRID_SKIP]
                        if piece.min() == piece.max():
                            continue
                        cells[(x0_si + c, y1_si - r)] = self._cell_hashes(split_quarters(piece))
                if not cells:
                    continue
                votes: Counter = Counter()
                for (gx, gy), h in cells.items():
                    for p in index.get(h, ())[:50]:
                        votes[(p[0] - gx, p[1] - gy)] += 1
                for off, _ in votes.most_common(RELOCALISE_CANDIDATES):
                    m = sum(1 for (gx, gy), h in cells.items()
                            if (gx + off[0], gy + off[1]) in seg_dst
                            and seg_dst[(gx + off[0], gy + off[1])].hashes == h)
                    if m > best[0] and m >= 15:
                        best = (m, off)
        return best[1]

    def prune_transient_segments(self) -> int:
        changed = 0
        for si in range(1, len(self.segments)):
            if si == self.segment or si in self.merged_into:
                continue
            is_empty_seg = not self.segments[si]
            if not is_empty_seg:
                if self._has_min_observations(si):
                    continue
                if self.info(si).name is not None and len(self.visits[si]) > 1:
                    continue
            si_steps = [t for t, s, _ in self.trail if s == si]
            if not si_steps:
                if is_empty_seg:
                    fallback_seg = next(
                        (s_cand for s_cand in range(1, len(self.segments)) if s_cand != si and s_cand not in self.merged_into and self.segments[s_cand]),
                        self.segment,
                    )
                    if fallback_seg != si:
                        self.naming_queue = [e for e in self.naming_queue if e.get("segment") != si]
                        self.segment_info.pop(si, None)
                        self.merged_into[si] = (fallback_seg, (0, 0))
                        self.visits[si] = Counter()
                        if si < len(self.blocked_cells):
                            self.blocked_cells[si] = set()
                        if si < len(self.blocked_moves):
                            self.blocked_moves[si] = {}
                        kept_w, kept_m = [], []
                        for w, m in zip(self.warps, self.warp_moves):
                            if self.resolve(w[1], w[2])[0] == si or self.resolve(w[3], w[4])[0] == si:
                                continue
                            kept_w.append(w)
                            kept_m.append(m)
                        self.warps, self.warp_moves = kept_w, kept_m
                        self._clean_warps()
                        self.stats["transient_pruned"] += 1
                        changed += 1
                continue
            t_min, t_max = min(si_steps), max(si_steps)
            before = [(t, s, p) for t, s, p in self.trail if s != si and t < t_min]
            after = [(t, s, p) for t, s, p in self.trail if s != si and t > t_max]
            has_enter_warp = any(self.resolve(w[3], w[4])[0] == si for w in self.warps)
            has_exit_warp = any(self.resolve(w[1], w[2])[0] == si for w in self.warps)
            unwarped_exit_after = bool(
                is_empty_seg
                or (
                    after
                    and t_max - t_min <= 2
                    and not has_exit_warp
                )
            )
            if (self._has_door_warp(si) or (has_enter_warp and has_exit_warp)) and not unwarped_exit_after:
                continue
            target_sp = (after[0][1], after[0][2]) if after else ((before[-1][1], before[-1][2]) if before else None)
            if target_sp is None:
                continue
            target_seg, fallback_pos = self.resolve(*target_sp)
            if is_empty_seg or (before and after and self.resolve(before[-1][1], before[-1][2])[0] == target_seg):
                offset = fallback_pos
            else:
                offset = self._transient_offset(si, target_seg, fallback_pos)
            dx, dy = offset
            if is_empty_seg:
                kept_w, kept_m = [], []
                for w, m in zip(self.warps, self.warp_moves):
                    if self.resolve(w[1], w[2])[0] == si or self.resolve(w[3], w[4])[0] == si:
                        continue
                    kept_w.append(w)
                    kept_m.append(m)
                self.warps, self.warp_moves = kept_w, kept_m
            self.trail = [(t, target_seg, (p[0] + dx, p[1] + dy)) if s == si else (t, s, p)
                          for t, s, p in self.trail]
            self.naming_queue = [e for e in self.naming_queue if e.get("segment") != si]
            self.segment_info.pop(si, None)
            self.merged_into[si] = (target_seg, (dx, dy))
            self.segments[si] = {}
            self.visits[si] = Counter()
            if si < len(self.blocked_cells):
                self.blocked_cells[si] = set()
            if si < len(self.blocked_moves):
                self.blocked_moves[si] = {}
            self._clean_warps()
            self.stats["transient_pruned"] += 1
            changed += 1
        self._clean_warps()
        return changed

    def _segment_version(self, si: int) -> Tuple[int, int, int]:
        seg = self.segments[si] if 0 <= si < len(self.segments) else {}
        if not seg:
            return (0, 0, 0)
        return (
            len(seg),
            sum(c.last_seen for c in seg.values()),
            sum(1 for c in seg.values() if c.kind == OCCUPIED),
        )

    def _segment_index(self, si: int) -> Tuple[
        Dict[Cell, Tuple[Optional[str], ...]],
        Dict[Cell, Tuple[bytes, ...]],
        Dict[Cell, bool],
        Dict[Tuple[Any, ...], List[Cell]],
        Dict[Tuple[Any, ...], List[Cell]],
        Tuple[int, int, int],
    ]:
        seg = self.segments[si] if 0 <= si < len(self.segments) else {}
        ver = self._segment_version(si)
        cache = getattr(self, "_seg_index_cache", None)
        if cache is None:
            cache = {}
            self._seg_index_cache = cache
        entry = cache.get(si)
        if entry is not None and entry[5] == ver:
            return entry
        content_hashes: Dict[Cell, Tuple[Optional[str], ...]] = {}
        content_ranks: Dict[Cell, Tuple[bytes, ...]] = {}
        uniform: Dict[Cell, bool] = {}
        index: Dict[Tuple[Any, ...], List[Cell]] = defaultdict(list)
        for g, c in seg.items():
            if c.kind == OCCUPIED:
                continue
            is_u = c.pixels is not None and int(c.pixels.min()) == int(c.pixels.max())
            uniform[g] = is_u
            if not is_u:
                content_hashes[g] = c.hashes
                index[c.hashes].append(g)
                rank_sig = _quarter_rank_signature(c.pixels)
                if rank_sig is not None:
                    content_ranks[g] = rank_sig
                    index[rank_sig].append(g)
        block_index: Dict[Tuple[Any, ...], List[Cell]] = defaultdict(list)
        for (x, y), h in content_hashes.items():
            h1 = content_hashes.get((x + 1, y))
            h2 = content_hashes.get((x, y + 1))
            h3 = content_hashes.get((x + 1, y + 1))
            if h1 is not None and h2 is not None and h3 is not None:
                block_index[(h, h1, h2, h3)].append((x, y))
        entry = (content_hashes, content_ranks, uniform, index, block_index, ver)
        cache[si] = entry
        return entry

    def overlap(self, source: int, target: int) -> Optional[Dict[str, Any]]:
        seg_src = self.segments[source] if 0 <= source < len(self.segments) else {}
        seg_dst = self.segments[target] if 0 <= target < len(self.segments) else {}
        if not seg_src or not seg_dst:
            return None
        src_hashes, src_rank, src_uniform, _, _, ver_src = self._segment_index(source)
        _, _, dst_uniform, index, block_index, ver_dst = self._segment_index(target)
        ov_cache = getattr(self, "_overlap_cache", None)
        if ov_cache is None:
            ov_cache = {}
            self._overlap_cache = ov_cache
        cache_key = (source, target, ver_src, ver_dst)
        if cache_key in ov_cache:
            return ov_cache[cache_key]
        votes = self._collect_offset_votes(src_hashes, index, block_index)
        if src_rank:
            rank_votes = self._collect_offset_votes(src_rank, index, {})
            for off, cnt in rank_votes.items():
                if cnt > votes[off]:
                    votes[off] = cnt
        if not votes:
            ov_cache[cache_key] = None
            return None

        def agreement(offset: Cell) -> Tuple[int, int]:
            matches = total = 0
            ox, oy = offset
            for g, u_src in src_uniform.items():
                g_dst = (g[0] + ox, g[1] + oy)
                u_dst = dst_uniform.get(g_dst)
                if u_dst is None:
                    continue
                if u_src and u_dst:
                    continue
                total += 1
                if not u_src and not u_dst:
                    c = seg_src[g]
                    c_dst = seg_dst[g_dst]
                    if _cells_match(c.hashes, c.pixels, c_dst):
                        matches += 1
            return matches, total

        ranked = sorted(
            ((agreement(o), v, o) for o, v in votes.most_common(RELOCALISE_CANDIDATES)),
            key=lambda item: (item[0][0], item[0][0] / max(1, item[0][1]), item[1]),
            reverse=True,
        )
        (matches, shared), best_votes, (dx, dy) = ranked[0]
        rivals = [(n, o) for o, n in votes.items() if max(abs(o[0] - dx), abs(o[1] - dy)) > 2]
        rival, rival_offset = max(rivals, default=(0, None))
        rival_matches, rival_shared = agreement(rival_offset) if rival_offset is not None else (0, 0)
        res = {"offset": (dx, dy), "matches": matches, "shared": shared,
               "agreement": matches / shared if shared else 0.0,
               "votes": best_votes, "rival": rival,
               "rival_agreement": rival_matches / rival_shared if rival_shared else 0.0}
        ov_cache[cache_key] = res
        return res

    def _judged_same(self, source: int, target: int, overlap: Dict[str, Any],
                     judge: Optional[Callable[[int, int, Dict[str, Any]], Optional[bool]]]) -> bool:
        if not self.names_differ(source, target):
            return True
        raw_na = (self.info(source).name or "").lower().split("&")[0]
        raw_nb = (self.info(target).name or "").lower().split("&")[0]
        floors_a = set(re.findall(r"\b(?:b\d+f|\d+f)\b", raw_na))
        floors_b = set(re.findall(r"\b(?:b\d+f|\d+f)\b", raw_nb))
        if floors_a and floors_b and floors_a.isdisjoint(floors_b):
            return False
        if overlap.get("matches", 0) >= 50 and overlap.get("agreement", 0.0) >= 0.9:
            def base_name(name: Optional[str]) -> Optional[str]:
                if not name:
                    return None
                cleaned = re.sub(r"\([^)]*\)", " ", name.lower())
                return " ".join(re.sub(r"[^\w\s]", " ", cleaned).split())
            na, nb = base_name(self.info(source).name), base_name(self.info(target).name)
            if na and nb and (na == nb or na in nb or nb in na):
                return True
        if (
            overlap.get("matches", 0) >= 150
            and overlap.get("agreement", 0.0) >= 0.9
            and self.info(source).kind == self.info(target).kind
        ):
            return True
        key = (min(source, target), max(source, target))
        verdict = self.merge_verdicts.get(key)
        if verdict is not None and overlap["matches"] < MERGE_REJUDGE_GROWTH * verdict["matches"]:
            return verdict["same"]
        if (
            overlap.get("matches", 0) >= 60
            and overlap.get("agreement", 0.0) >= 0.9
            and any(
                self._is_doorless_inplace_warp(a, pa, b, pb, source, target, overlap["offset"])
                for _, a, pa, b, pb in self.warps
            )
        ):
            return True
        if (
            overlap.get("trail_anchored")
            and (
                (
                    overlap.get("matches", 0) >= 18
                    and overlap.get("agreement", 0.0) >= 0.9
                    and (self.info(source).kind in (OUTDOORS, None) or self.info(target).kind in (OUTDOORS, None))
                    and self.info(source).kind != BUILDING
                    and self.info(target).kind != BUILDING
                )
                or (
                    overlap.get("matches", 0) >= 20
                    and overlap.get("agreement", 0.0) >= 0.68
                )
            )
        ):
            return True
        if (
            overlap.get("outdoor_boundary")
            and overlap.get("matches", 0) >= 18
            and overlap.get("agreement", 0.0) >= 0.85
            and self.info(source).kind == OUTDOORS
            and self.info(target).kind == OUTDOORS
        ):
            return True
        if judge is None:
            return False
        same = judge(source, target, overlap)
        self.merge_verdicts[key] = {"same": bool(same), "matches": overlap["matches"], "step": self.step,
                                    "names": (self.info(source).name, self.info(target).name)}
        self.stats["merges_judged_same" if same else "merges_judged_different"] += 1
        return bool(same)

    def _unwarped_trail_transitions_by_pair(self) -> Dict[Tuple[int, int], List[Cell]]:
        cache_key = (
            len(self.trail),
            len(self.warps),
            len(self.merged_into),
            len(getattr(self, "defeats", ())),
            id(self.trail),
            id(self.warps),
            id(getattr(self, "_seg_index_cache", None)),
        )
        if getattr(self, "_trail_transitions_cache_key", None) == cache_key:
            return self._trail_transitions_cache_val
        by_pair: Dict[Tuple[int, int], List[Cell]] = {}
        defeat_entries = [
            (int(d.get("step", 0)), self.resolve(d.get("segment", 0), (0, 0))[0])
            for d in getattr(self, "defeats", ())
        ]
        resolved_warp_segs = [
            (wt, self.resolve(wa, (0, 0))[0], self.resolve(wb, (0, 0))[0])
            for wt, wa, _, wb, _ in self.warps
        ]
        for idx in range(1, len(self.trail)):
            t_prev, s_prev, p_prev = self.trail[idx - 1]
            t_cur, s_cur, p_cur = self.trail[idx]
            if s_prev == s_cur:
                continue
            rs_prev, rp_prev = self.resolve(s_prev, p_prev)
            rs_cur, rp_cur = self.resolve(s_cur, p_cur)
            if rs_prev == rs_cur:
                continue
            if any(
                t_prev <= wt <= t_cur and (w_a in (rs_prev, rs_cur) or w_b in (rs_prev, rs_cur))
                for wt, w_a, w_b in resolved_warp_segs
            ):
                continue
            if any(
                t_prev < d_t <= t_cur or (d_t == t_prev and d_seg == rs_prev)
                for d_t, d_seg in defeat_entries
            ):
                continue
            off_forward = (rp_prev[0] - rp_cur[0], rp_prev[1] - rp_cur[1])
            lst_fwd = by_pair.setdefault((rs_cur, rs_prev), [])
            if off_forward not in lst_fwd:
                lst_fwd.append(off_forward)
            off_reverse = (rp_cur[0] - rp_prev[0], rp_cur[1] - rp_prev[1])
            lst_rev = by_pair.setdefault((rs_prev, rs_cur), [])
            if off_reverse not in lst_rev:
                lst_rev.append(off_reverse)
        self._trail_transitions_cache_key = cache_key
        self._trail_transitions_cache_val = by_pair
        return by_pair

    def _trail_anchored_overlap(self, source: int, target: int) -> Optional[Dict[str, Any]]:
        src_seg = self.segments[source] if 0 <= source < len(self.segments) else {}
        dst_seg = self.segments[target] if 0 <= target < len(self.segments) else {}
        if not src_seg or not dst_seg:
            return None
        base_offsets = self._unwarped_trail_transitions_by_pair().get((source, target))
        if not base_offsets:
            return None
        _, _, src_uniform, _, _, _ = self._segment_index(source)
        _, _, dst_uniform, _, _, _ = self._segment_index(target)
        src_non_uniform = sum(
            1
            for g, u in src_uniform.items()
            if not u and not (g == (0, 0) and src_seg[g].tags == ("player",))
        )
        needed_shared = min(CONSOLIDATE_MIN_CELLS, max(15, int(0.4 * src_non_uniform)))
        best = None
        for bx, by in base_offsets:
            for dx in range(-6, 7):
                for dy in range(-10, 11):
                    if abs(dx) + abs(dy) > 10:
                        continue
                    ox, oy = bx + dx, by + dy
                    matches = total = 0
                    for g, u_src in src_uniform.items():
                        if g == (0, 0) and src_seg[g].tags == ("player",):
                            continue
                        g_dst = (g[0] + ox, g[1] + oy)
                        u_dst = dst_uniform.get(g_dst)
                        if u_dst is None or (u_src and u_dst):
                            continue
                        total += 1
                        if not u_src and not u_dst:
                            c = src_seg[g]
                            c_dst = dst_seg[g_dst]
                            if _cells_match(c.hashes, c.pixels, c_dst):
                                matches += 1
                    high_precision_collar = (
                        abs(dx) + abs(dy) <= 10
                        and (
                            (total >= 20 and matches >= 20 and matches >= 0.85 * total)
                            or (total >= 15 and matches >= 15 and matches >= 0.90 * total)
                        )
                    )
                    if (
                        abs(dx) + abs(dy) <= 5
                        and total >= needed_shared
                        and matches >= 0.65 * total
                    ) or high_precision_collar:
                        score = (matches, matches / total, -abs(dx) - abs(dy))
                        if best is None or score > best[0]:
                            best = (score, (ox, oy), matches, total)
        if best is None:
            return None
        _, offset, matches, shared = best
        return {
            "offset": offset,
            "matches": matches,
            "shared": shared,
            "agreement": matches / shared,
            "votes": matches,
            "rival": 0,
            "rival_agreement": 0.0,
            "trail_anchored": True,
        }

    def _outdoor_boundary_overlap(self, source: int, target: int) -> Optional[Dict[str, Any]]:
        if self.info(source).kind != OUTDOORS or self.info(target).kind != OUTDOORS:
            return None
        src_seg = self.segments[source] if 0 <= source < len(self.segments) else {}
        dst_seg = self.segments[target] if 0 <= target < len(self.segments) else {}
        if not src_seg or not dst_seg:
            return None
        xs_src = [g[0] for g in src_seg]
        ys_src = [g[1] for g in src_seg]
        xs_dst = [g[0] for g in dst_seg]
        ys_dst = [g[1] for g in dst_seg]
        min_sx, max_sx, min_sy, max_sy = min(xs_src), max(xs_src), min(ys_src), max(ys_src)
        min_dx, max_dx, min_dy, max_dy = min(xs_dst), max(xs_dst), min(ys_dst), max(ys_dst)

        def is_perim_src(g: Cell) -> bool:
            x, y = g
            return x <= min_sx + 6 or x >= max_sx - 6 or y <= min_sy + 6 or y >= max_sy - 6

        def is_perim_dst(g: Cell) -> bool:
            x, y = g
            return x <= min_dx + 6 or x >= max_dx - 6 or y <= min_dy + 6 or y >= max_dy - 6

        def is_border_collar_offset(ox: int, oy: int) -> bool:
            x_ov = min(max_sx + ox, max_dx) - max(min_sx + ox, min_dx) + 1
            y_ov = min(max_sy + oy, max_dy) - max(min_sy + oy, min_dy) + 1
            if x_ov <= 0 or y_ov <= 0:
                return False
            return (1 <= y_ov <= 7 and 6 <= x_ov <= 16) or (1 <= x_ov <= 7 and 6 <= y_ov <= 16)

        src_visits = self.visits[source] if source < len(self.visits) else {}
        dst_visits = self.visits[target] if target < len(self.visits) else {}
        src_walk = [g for g, c in src_seg.items() if c.kind == WALKABLE and is_perim_src(g)]
        dst_walk = [g for g, c in dst_seg.items() if c.kind == WALKABLE and is_perim_dst(g)]
        src_walk_visited = [g for g in src_walk if src_visits.get(g, 0) > 0]
        dst_walk_visited = [g for g in dst_walk if dst_visits.get(g, 0) > 0]

        cand_offsets = set()
        for sx, sy in src_walk_visited:
            h = src_seg[(sx, sy)].hashes
            for dx, dy in dst_walk:
                if dst_seg[(dx, dy)].hashes == h:
                    off = (dx - sx, dy - sy)
                    if is_border_collar_offset(off[0], off[1]):
                        cand_offsets.add(off)
        for dx, dy in dst_walk_visited:
            h = dst_seg[(dx, dy)].hashes
            for sx, sy in src_walk:
                if src_seg[(sx, sy)].hashes == h:
                    off = (dx - sx, dy - sy)
                    if is_border_collar_offset(off[0], off[1]):
                        cand_offsets.add(off)
        if not cand_offsets:
            return None

        candidates = []
        for ox, oy in cand_offsets:
            x0 = max(min_sx, min_dx - ox)
            x1 = min(max_sx, max_dx - ox)
            y0 = max(min_sy, min_dy - oy)
            y1 = min(max_sy, max_dy - oy)
            if (x1 - x0 + 1) * (y1 - y0 + 1) > 100:
                continue
            matches = shared = walk_matches = obs_matches = 0
            walk_visited = False
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    c_src = src_seg.get((x, y))
                    if c_src is None or c_src.kind == OCCUPIED or ((x, y) == (0, 0) and c_src.tags == ("player",)):
                        continue
                    g_dst = (x + ox, y + oy)
                    c_dst = dst_seg.get(g_dst)
                    if c_dst is None or c_dst.kind == OCCUPIED:
                        continue
                    shared += 1
                    if shared > 45:
                        break
                    if _cells_match(c_src.hashes, c_src.pixels, c_dst):
                        matches += 1
                        if c_src.kind == WALKABLE and c_dst.kind == WALKABLE:
                            walk_matches += 1
                            if src_visits.get((x, y), 0) > 0 or dst_visits.get(g_dst, 0) > 0:
                                walk_visited = True
                        elif c_src.kind == BLOCKED and c_dst.kind == BLOCKED:
                            obs_matches += 1
                if shared > 45:
                    break
            if (
                18 <= shared <= 45
                and matches >= 18
                and matches / shared >= 0.85
                and walk_matches >= 2
                and obs_matches >= 8
                and walk_visited
            ):
                candidates.append(((matches, matches / shared, walk_matches), (ox, oy), matches, shared))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        _, best_off, best_m, best_sh = candidates[0]
        rivals = [
            (m, m / sh)
            for _, off, m, sh in candidates[1:]
            if max(abs(off[0] - best_off[0]), abs(off[1] - best_off[1])) > 2
        ]
        rival_m, rival_ag = max(rivals, default=(0, 0.0))
        if rival_m > 0 and (best_m / best_sh) - rival_ag < 0.05 and best_m <= rival_m:
            return None
        return {
            "offset": best_off,
            "matches": best_m,
            "shared": best_sh,
            "agreement": best_m / best_sh,
            "votes": best_m,
            "rival": rival_m,
            "rival_agreement": rival_ag,
            "outdoor_boundary": True,
        }

    def _warp_anchored_candidates_by_pair(self) -> Dict[Tuple[int, int], List[Tuple[Cell, Cell]]]:
        cache_key = (
            len(self.warps),
            len(self.warp_moves),
            len(self.merged_into),
            id(self.warps),
            id(getattr(self, "_seg_index_cache", None)),
        )
        if getattr(self, "_warp_anchored_cache_key", None) == cache_key:
            return self._warp_anchored_cache_val
        by_dep: Dict[int, List[Tuple[Cell, Cell, int, Cell, Cell]]] = {}
        for idx, (_, a, pa, b, pb) in enumerate(self.warps):
            m = self.warp_moves[idx] if idx < len(self.warp_moves) else None
            if self._is_scripted_cutscene_warp(a, pa, b, pb, m):
                continue
            ra, rpa = self.resolve(a, pa)
            rb, rpb = self.resolve(b, pb)
            if (
                ra == rb
                or self._is_phantom_interior_ground_warp_endpoint(ra, rpa)
                or self._is_phantom_interior_ground_warp_endpoint(rb, rpb)
            ):
                continue
            da = self._door_at(ra, rpa)
            db = self._door_at(rb, rpb)
            by_dep.setdefault(ra, []).append((rpa, da, rb, rpb, db))
            by_dep.setdefault(rb, []).append((rpb, db, ra, rpa, da))
        pair_offsets: Dict[Tuple[int, int], List[Tuple[Cell, Cell]]] = {}
        for dep_seg, entries in by_dep.items():
            if len(entries) < 2:
                continue
            for p1, d1, seg1, entry1, _door1 in entries:
                for p2, _d2, seg2, _entry2, door2 in entries:
                    if seg1 == seg2:
                        continue
                    if self._same_door(dep_seg, d1, p2):
                        off = (door2[0] - entry1[0], door2[1] - entry1[1])
                        lst = pair_offsets.setdefault((seg1, seg2), [])
                        if (entry1, off) not in lst:
                            lst.append((entry1, off))
        self._warp_anchored_cache_key = cache_key
        self._warp_anchored_cache_val = pair_offsets
        return pair_offsets

    def _warp_anchored_overlap(self, source: int, target: int) -> Optional[Dict[str, Any]]:
        src_seg = self.segments[source] if 0 <= source < len(self.segments) else {}
        dst_seg = self.segments[target] if 0 <= target < len(self.segments) else {}
        if not src_seg or not dst_seg or self.names_differ(source, target):
            return None
        cand_list = self._warp_anchored_candidates_by_pair().get((source, target))
        if not cand_list:
            return None
        for src_entry, offset in cand_list:
            if True:
                matches = shared = core_matches = core_shared = 0
                for (x, y), c in src_seg.items():
                    if c.kind == OCCUPIED:
                        continue
                    cd = dst_seg.get((x + offset[0], y + offset[1]))
                    if cd is None or cd.kind == OCCUPIED:
                        continue
                    u_src = c.pixels is not None and int(c.pixels.min()) == int(c.pixels.max())
                    u_dst = cd.pixels is not None and int(cd.pixels.min()) == int(cd.pixels.max())
                    if u_src and u_dst:
                        continue
                    shared += 1
                    matched = (not u_src and not u_dst and _cells_match(c.hashes, c.pixels, cd))
                    if matched:
                        matches += 1
                    if max(abs(x - src_entry[0]), abs(y - src_entry[1])) <= RELOCALISE_WARP_CORE_RADIUS:
                        core_shared += 1
                        if matched:
                            core_matches += 1
                needed_shared = min(
                    CONSOLIDATE_MIN_CELLS,
                    max(
                        10,
                        int(
                            0.6
                            * sum(
                                1
                                for c in src_seg.values()
                                if c.kind != OCCUPIED
                                and not (c.pixels is not None and int(c.pixels.min()) == int(c.pixels.max()))
                            )
                        ),
                    ),
                )
                if (
                    shared >= needed_shared
                    and matches >= RELOCALISE_WARP_MIN_FRACTION * shared
                    and core_shared > 0
                    and core_matches >= RELOCALISE_MIN_FRACTION * core_shared
                ):
                    return {
                        "offset": offset,
                        "matches": matches,
                        "shared": shared,
                        "agreement": matches / shared,
                        "votes": matches,
                        "rival": 0,
                        "rival_agreement": 0.0,
                    }
        return None

    def _heal_aliased_merged_doors(self) -> int:
        healed = 0
        for src in list(self.merged_into):
            target, (dx, dy) = self.resolve(src, (0, 0))
            seg = self.segments[target] if 0 <= target < len(self.segments) else None
            if not seg:
                continue
            by_depart: Dict[Tuple[int, Cell], List[Cell]] = defaultdict(list)
            for _, a, pa, b, pb in self.warps:
                ra, rpa = self.resolve(a, pa)
                rb, rpb = self.resolve(b, pb)
                if ra == rb:
                    continue
                if rb == target:
                    by_depart[(ra, self._door_at(ra, rpa))].append(rpb)
                elif ra == target:
                    by_depart[(rb, self._door_at(rb, rpb))].append(rpa)
            for pts in by_depart.values():
                door_cells = [
                    (p[0] + ox, p[1] + oy)
                    for p in pts
                    for ox in range(-DOOR_SNAP_REACH, DOOR_SNAP_REACH + 1)
                    for oy in range(-DOOR_SNAP_REACH, DOOR_SNAP_REACH + 1)
                    if (p[0] + ox, p[1] + oy) in seg and is_door(seg[(p[0] + ox, p[1] + oy)])
                ]
                unique_doors = sorted(set(door_cells), key=lambda g: (seg[g].first_seen, seg[g].last_seen))
                if len(unique_doors) > 1 and (dx, dy) in unique_doors:
                    aliased = (dx, dy)
                    canonical = next(
                        (d for d in unique_doors if d != aliased and seg[d].hashes == seg[aliased].hashes),
                        None,
                    )
                    if (
                        canonical is not None
                        and max(abs(canonical[0] - aliased[0]), abs(canonical[1] - aliased[1])) <= DOOR_SNAP_REACH
                    ):
                        nb_grounds = [
                            seg[nb]
                            for ox, oy in DIRECTIONS.values()
                            for nb in [(aliased[0] + ox, aliased[1] + oy)]
                            if nb in seg and seg[nb].kind == WALKABLE and not is_door(seg[nb])
                        ]
                        if nb_grounds:
                            ref = nb_grounds[0]
                            seg[aliased] = MapCell(
                                WALKABLE, ("ground",), ref.hashes, ref.first_seen, ref.last_seen, ref.pixels
                            )
                            self.warps = [
                                (
                                    t,
                                    a,
                                    (canonical if self.resolve(a, pa) == (target, aliased) else pa),
                                    b,
                                    (canonical if self.resolve(b, pb) == (target, aliased) else pb),
                                )
                                for t, a, pa, b, pb in self.warps
                            ]
                            healed += 1
        for target, seg in enumerate(self.segments):
            if not seg or target in self.merged_into:
                continue
            warp_doors = set()
            for _, a, pa, b, pb in self.warps:
                ra, rpa = self.resolve(a, pa)
                rb, rpb = self.resolve(b, pb)
                if ra == rb:
                    continue
                if ra == target:
                    warp_doors.add(self._door_at(ra, rpa))
                if rb == target:
                    warp_doors.add(self._door_at(rb, rpb))
            door_cells = sorted(
                [d for d in warp_doors if d in seg and is_door(seg[d])],
                key=lambda g: (seg[g].first_seen, seg[g].last_seen),
            )
            if not door_cells:
                continue
            for i, d1 in enumerate(door_cells):
                if d1 not in seg or not is_door(seg[d1]):
                    continue
                for d2 in door_cells[i + 1:]:
                    if d2 not in seg or not is_door(seg[d2]):
                        continue
                    if not self._door_cells_compatible(seg[d1], seg[d2]):
                        continue
                    if max(abs(d1[0] - d2[0]), abs(d1[1] - d2[1])) > DOOR_SNAP_REACH:
                        continue
                    dests_1 = {
                        self.resolve(b, pb)[0]
                        for _, a, pa, b, pb in self.warps
                        if self.resolve(a, pa)[0] == target and self._door_at(target, self.resolve(a, pa)[1]) == d1
                    } | {
                        self.resolve(a, pa)[0]
                        for _, a, pa, b, pb in self.warps
                        if self.resolve(b, pb)[0] == target and self._door_at(target, self.resolve(b, pb)[1]) == d1
                    }
                    dests_2 = {
                        self.resolve(b, pb)[0]
                        for _, a, pa, b, pb in self.warps
                        if self.resolve(a, pa)[0] == target and self._door_at(target, self.resolve(a, pa)[1]) == d2
                    } | {
                        self.resolve(a, pa)[0]
                        for _, a, pa, b, pb in self.warps
                        if self.resolve(b, pb)[0] == target and self._door_at(target, self.resolve(b, pb)[1]) == d2
                    }
                    same_dest = False
                    for s1 in dests_1:
                        for s2 in dests_2:
                            if s1 == s2:
                                same_dest = True
                            else:
                                ov = self.overlap(max(s1, s2), min(s1, s2))
                                if ov and ov.get("matches", 0) >= CONSOLIDATE_MIN_CELLS and ov.get("agreement", 0.0) >= 0.9:
                                    same_dest = True
                    if not same_dest:
                        continue
                    m12, tot12, pr12 = self._drifted_door_prior_agreement(target, d1, d2)
                    m21, tot21, pr21 = self._drifted_door_prior_agreement(target, d2, d1)
                    f12 = m12 / tot12 if (pr12 >= 3 and tot12 >= 12) else 0.0
                    f21 = m21 / tot21 if (pr21 >= 3 and tot21 >= 12) else 0.0
                    if max(f12, f21) >= 0.65 and abs(f12 - f21) >= 0.15:
                        canonical, aliased = (d1, d2) if f12 > f21 else (d2, d1)
                    else:
                        canonical, aliased = (d2, d1) if seg[d2].last_seen >= seg[d1].last_seen else (d1, d2)
                    nb_grounds = [
                        seg[nb]
                        for ox, oy in DIRECTIONS.values()
                        for nb in [(aliased[0] + ox, aliased[1] + oy)]
                        if nb in seg and seg[nb].kind == WALKABLE and not is_door(seg[nb])
                    ]
                    nb_obs = [
                        seg[nb]
                        for ox, oy in DIRECTIONS.values()
                        for nb in [(aliased[0] + ox, aliased[1] + oy)]
                        if nb in seg and seg[nb].kind == BLOCKED and not is_door(seg[nb])
                    ]
                    if nb_grounds:
                        ref = nb_grounds[0]
                    elif nb_obs:
                        ref = nb_obs[0]
                    else:
                        continue
                    new_warps = []
                    for t, a, pa, b, pb in self.warps:
                        ra, rpa = self.resolve(a, pa)
                        rb, rpb = self.resolve(b, pb)
                        hit_a = ra == target and (rpa == aliased or self._door_at(target, rpa) == aliased)
                        hit_b = rb == target and (rpb == aliased or self._door_at(target, rpb) == aliased)
                        new_warps.append((
                            t,
                            target if hit_a else a,
                            canonical if hit_a else pa,
                            target if hit_b else b,
                            canonical if hit_b else pb,
                        ))
                    self.warps = new_warps
                    if nb_grounds:
                        seg[aliased] = MapCell(
                            WALKABLE, ("ground",), ref.hashes, ref.first_seen, ref.last_seen, ref.pixels
                        )
                    else:
                        seg[aliased] = MapCell(
                            BLOCKED, ("obstacle",), ref.hashes, ref.first_seen, ref.last_seen, ref.pixels
                        )
                        self.visits[target].pop(aliased, None)
                    warp_doors.discard(aliased)
                    warp_doors.add(canonical)
                    healed += 1
            all_doors = sorted(
                [pos for pos, mc in seg.items() if is_door(mc)],
                key=lambda g: (seg[g].first_seen, seg[g].last_seen),
            )
            for d in all_doors:
                if d in warp_doors or d not in seg or not is_door(seg[d]):
                    continue
                c = seg[d]
                pr = getattr(c, "prior", None)
                has_non_door_pr = (
                    pr is not None
                    and len(pr) >= 6
                    and not is_door(MapCell(*pr[:6]))
                    and (
                        (pr[0] == WALKABLE and "ground" in (pr[1] or ()))
                        or (pr[0] == BLOCKED and "obstacle" in (pr[1] or ()) and int(pr[4]) >= c.first_seen)
                    )
                )
                near_warped = [
                    wd
                    for wd in list(warp_doors)
                    if wd != d
                    and wd in seg
                    and 1 < max(abs(wd[0] - d[0]), abs(wd[1] - d[1])) <= DOOR_SNAP_REACH
                    and self._door_cells_compatible(seg[wd], c)
                ]
                if has_non_door_pr and any(
                    max(abs(wd[0] - d[0]), abs(wd[1] - d[1])) <= (DOOR_REACH if pr[0] == BLOCKED else DOOR_SNAP_REACH)
                    for wd in near_warped
                ):
                    pk, pt, ph, pfs, pls, ppix = pr[:6]
                    seg[d] = MapCell(pk, pt, ph, pfs, pls, ppix)
                    healed += 1
                    continue
                for wd in near_warped:
                    if (wd[0] == d[0] or wd[1] == d[1]) and max(abs(wd[0] - d[0]), abs(wd[1] - d[1])) >= 4:
                        step_x, step_y = wd[0] - d[0], wd[1] - d[1]
                        other_periodic = (wd[0] + step_x, wd[1] + step_y)
                        if other_periodic in seg and is_door(seg[other_periodic]):
                            continue
                    m_dw, tot_dw, pr_dw = self._drifted_door_prior_agreement(target, d, wd)
                    m_wd, tot_wd, pr_wd = self._drifted_door_prior_agreement(target, wd, d)
                    f_dw = m_dw / tot_dw if (pr_dw >= 3 and tot_dw >= 12) else 0.0
                    f_wd = m_wd / tot_wd if (pr_wd >= 3 and tot_wd >= 12) else 0.0
                    if f_dw >= 0.65 and f_dw - f_wd >= 0.15:
                        nb_grounds = [
                            seg[nb]
                            for ox, oy in DIRECTIONS.values()
                            for nb in [(wd[0] + ox, wd[1] + oy)]
                            if nb in seg and seg[nb].kind == WALKABLE and not is_door(seg[nb])
                        ]
                        nb_obs = [
                            seg[nb]
                            for ox, oy in DIRECTIONS.values()
                            for nb in [(wd[0] + ox, wd[1] + oy)]
                            if nb in seg and seg[nb].kind == BLOCKED and not is_door(seg[nb])
                        ]
                        if nb_grounds:
                            ref = nb_grounds[0]
                        elif nb_obs:
                            ref = nb_obs[0]
                        else:
                            continue
                        new_warps = []
                        for t, a, pa, b, pb in self.warps:
                            ra, rpa = self.resolve(a, pa)
                            rb, rpb = self.resolve(b, pb)
                            hit_a = ra == target and (rpa == wd or self._door_at(target, rpa) == wd)
                            hit_b = rb == target and (rpb == wd or self._door_at(target, rpb) == wd)
                            new_warps.append((
                                t,
                                target if hit_a else a,
                                d if hit_a else pa,
                                target if hit_b else b,
                                d if hit_b else pb,
                            ))
                        self.warps = new_warps
                        if nb_grounds:
                            seg[wd] = MapCell(
                                WALKABLE, ("ground",), ref.hashes, ref.first_seen, ref.last_seen, ref.pixels
                            )
                        else:
                            seg[wd] = MapCell(
                                BLOCKED, ("obstacle",), ref.hashes, ref.first_seen, ref.last_seen, ref.pixels
                            )
                            self.visits[target].pop(wd, None)
                        warp_doors.discard(wd)
                        warp_doors.add(d)
                        healed += 1
                        break
        if healed > 0:
            self._invalidate_query_caches()
        return healed

    def _heal_unwarped_segment_splits(self) -> int:
        healed = 0
        if len(self.trail) < 2:
            return 0
        while True:
            split_idx = None
            for idx in range(len(self.trail) - 1, 0, -1):
                t_prev, s_prev, p_prev = self.trail[idx - 1]
                t_cur, s_cur, p_cur = self.trail[idx]
                if s_prev == s_cur:
                    continue
                rs_prev, rp_prev = self.resolve(s_prev, p_prev)
                rs_cur, rp_cur = self.resolve(s_cur, p_cur)
                if rs_prev == rs_cur:
                    continue
                has_warp = any(
                    (
                        t_prev <= wt <= t_cur
                        and (
                            self.resolve(wa, (0, 0))[0] in (rs_prev, rs_cur)
                            or self.resolve(wb, (0, 0))[0] in (rs_prev, rs_cur)
                        )
                    )
                    or {self.resolve(wa, (0, 0))[0], self.resolve(wb, (0, 0))[0]} == {rs_prev, rs_cur}
                    for wt, wa, _, wb, _ in self.warps
                )
                if has_warp:
                    continue
                has_defeat = any(
                    t_prev < int(d.get("step", 0)) <= t_cur
                    or (int(d.get("step", 0)) == t_prev and self.resolve(d.get("segment", 0), (0, 0))[0] == rs_prev)
                    for d in getattr(self, "defeats", ())
                )
                if has_defeat:
                    continue
                if any(self.resolve(s, (0, 0))[0] != rs_cur for _, s, _ in self.trail[idx:]):
                    continue
                earlier_in_cur = [t for t, s, _ in self.trail[:idx] if self.resolve(s, (0, 0))[0] == rs_cur]
                is_new_phantom = not earlier_in_cur
                if is_new_phantom and (rs_cur == 0 or self.info(rs_cur).name is not None):
                    continue
                base_ox = rp_prev[0] - rp_cur[0]
                base_oy = rp_prev[1] - rp_cur[1]
                seg_cur = self.segments[rs_cur]
                seg_prev = self.segments[rs_prev]
                if not seg_cur or not seg_prev:
                    continue
                new_cells = {g: c for g, c in seg_cur.items() if c.last_seen >= t_cur}
                min_tot = 15 if is_new_phantom else 5
                min_frac = 0.68 if is_new_phantom else 0.5
                best_off = None
                best_score = (-1, -1)
                for dx in range(-6, 7):
                    for dy in range(-6, 7):
                        if abs(dx) + abs(dy) > 6:
                            continue
                        ox, oy = base_ox + dx, base_oy + dy
                        m = tot = 0
                        for g, c in new_cells.items():
                            c2 = seg_prev.get((g[0] + ox, g[1] + oy))
                            if c2 is None or c.kind == OCCUPIED or c2.kind == OCCUPIED:
                                continue
                            u1 = len(set(c.hashes)) == 1
                            u2 = len(set(c2.hashes)) == 1
                            if u1 and u2:
                                continue
                            tot += 1
                            if not u1 and not u2 and _cells_match(c.hashes, c.pixels, c2):
                                m += 1
                        score = (m, -abs(dx) - abs(dy))
                        if tot >= min_tot and m / tot >= min_frac and score > best_score:
                            best_score = score
                            best_off = (ox, oy)
                if best_off is None:
                    continue
                if is_new_phantom and self.merge_breaks_doors(rs_cur, rs_prev, best_off):
                    continue
                split_idx = (idx, t_cur, rs_cur, rs_prev, best_off, is_new_phantom)
                break
            if split_idx is None:
                break
            idx, t_cur, rs_cur, rs_prev, (ox, oy), is_new_phantom = split_idx
            if is_new_phantom:
                self._merge(rs_cur, rs_prev, (ox, oy))
                self.stats["consolidated"] += 1
                self._invalidate_query_caches()
                healed += 1
                continue
            seg_cur = self.segments[rs_cur]
            seg_prev = self.segments[rs_prev]
            for g, c in list(seg_cur.items()):
                if c.last_seen >= t_cur:
                    g_dst = (g[0] + ox, g[1] + oy)
                    if g_dst not in seg_prev:
                        seg_prev[g_dst] = c
                    if c.first_seen >= t_cur:
                        seg_cur.pop(g, None)
            post_pts = [self.resolve(s, p)[1] for _, s, p in self.trail[idx:] if self.resolve(s, (0, 0))[0] == rs_cur]
            post_filled = set()
            for i, p1 in enumerate(post_pts):
                post_filled.add(p1)
                if i + 1 < len(post_pts):
                    p2 = post_pts[i + 1]
                    if (p1[0] == p2[0]) != (p1[1] == p2[1]) and 1 < abs(p2[0] - p1[0]) + abs(p2[1] - p1[1]) <= MAX_STEP_FILL:
                        sx = (p2[0] > p1[0]) - (p2[0] < p1[0])
                        sy = (p2[1] > p1[1]) - (p2[1] < p1[1])
                        for k in range(1, abs(p2[0] - p1[0]) + abs(p2[1] - p1[1])):
                            post_filled.add((p1[0] + sx * k, p1[1] + sy * k))
            pre_pts = [self.resolve(s, p)[1] for _, s, p in self.trail[:idx] if self.resolve(s, (0, 0))[0] == rs_cur]
            pre_visits: Counter = Counter()
            for i, p1 in enumerate(pre_pts):
                pre_visits[p1] += 1
                if i + 1 < len(pre_pts):
                    p2 = pre_pts[i + 1]
                    if (p1[0] == p2[0]) != (p1[1] == p2[1]) and 1 < abs(p2[0] - p1[0]) + abs(p2[1] - p1[1]) <= MAX_STEP_FILL:
                        sx = (p2[0] > p1[0]) - (p2[0] < p1[0])
                        sy = (p2[1] > p1[1]) - (p2[1] < p1[1])
                        for k in range(1, abs(p2[0] - p1[0]) + abs(p2[1] - p1[1])):
                            mid = (p1[0] + sx * k, p1[1] + sy * k)
                            c_mid = seg_cur.get(mid)
                            if c_mid is None or c_mid.kind not in (BLOCKED, LEDGE, LEDGE_LEFT):
                                pre_visits[mid] += 1
            for g in post_filled:
                old_v = self.visits[rs_cur].get(g, 0)
                keep_v = pre_visits.get(g, 0)
                moved_v = max(0, old_v - keep_v)
                if keep_v > 0:
                    self.visits[rs_cur][g] = keep_v
                else:
                    self.visits[rs_cur].pop(g, None)
                if moved_v > 0:
                    self.visits[rs_prev][(g[0] + ox, g[1] + oy)] += moved_v
            warp_doors_cur = [
                self._door_at(rs_cur, self.resolve(s, p)[1])
                for _, wa, pa, wb, pb in self.warps
                for s, p in ((wa, pa), (wb, pb))
                if self.resolve(s, (0, 0))[0] == rs_cur
            ]
            ref_ground = next(
                (
                    mc for gp, mc in seg_cur.items()
                    if mc.first_seen < t_cur and mc.kind == WALKABLE and not is_door(mc) and pre_visits.get(gp, 0) > 0
                ),
                None,
            )
            for g, c in list(seg_cur.items()):
                if (
                    c.first_seen < t_cur <= c.last_seen
                    and is_door(c)
                    and pre_visits.get(g, 0) > 0
                    and not any(max(abs(g[0] - wd[0]), abs(g[1] - wd[1])) <= 2 for wd in warp_doors_cur)
                ):
                    seg_cur[g] = MapCell(
                        WALKABLE,
                        ("ground",),
                        ref_ground.hashes if ref_ground is not None else c.hashes,
                        c.first_seen,
                        c.last_seen,
                        ref_ground.pixels if ref_ground is not None else c.pixels,
                    )
            if rs_cur < len(self.blocked_moves) and self.blocked_moves[rs_cur]:
                while len(self.blocked_moves) <= rs_prev:
                    self.blocked_moves.append({})
                for b_pos, dirs in list(self.blocked_moves[rs_cur].items()):
                    if b_pos in post_filled and b_pos not in pre_visits:
                        self.blocked_moves[rs_prev].setdefault((b_pos[0] + ox, b_pos[1] + oy), set()).update(dirs)
                        self.blocked_moves[rs_cur].pop(b_pos, None)
            self.trail = [
                (t, rs_prev, (self.resolve(s, p)[1][0] + ox, self.resolve(s, p)[1][1] + oy))
                if (i >= idx and self.resolve(s, (0, 0))[0] == rs_cur)
                else (t, s, p)
                for i, (t, s, p) in enumerate(self.trail)
            ]
            if self.segment == rs_cur and self.pos is not None:
                self.segment = rs_prev
                self.pos = (self.pos[0] + ox, self.pos[1] + oy)
                if getattr(self, "_anchor_place", None) is not None and self._anchor_place[0] == rs_cur:
                    ap = self._anchor_place[1]
                    self._anchor_place = (rs_prev, (ap[0] + ox, ap[1] + oy))
            self.naming_queue = [e for e in self.naming_queue if e.get("segment") != rs_cur]
            info_cur = self.info(rs_cur)
            if info_cur.aliases:
                old_name, old_desc = info_cur.aliases.pop(0)
                info_cur.name, info_cur.description = old_name, old_desc
            if not self.frontier(rs_cur) and info_cur.explored is None:
                info_cur.explored = info_cur.episode
            self._invalidate_query_caches()
            healed += 1
        return healed

    def _heal_post_defeat_shifts(self) -> int:
        if not self.defeats or not self.trail:
            return 0
        last_defeat = self.defeats[-1]
        d_step = int(last_defeat.get("step", 0))
        if d_step <= 0 or self.step - d_step > 600:
            return 0
        d_seg, d_pos = self.resolve(last_defeat["segment"], last_defeat["pos"])
        if not (0 <= d_seg < len(self.segments)) or not self.segments[d_seg]:
            return 0
        post_idx = next((i for i, (t, _, _) in enumerate(self.trail) if t >= d_step), None)
        if post_idx is None:
            return 0
        _, first_s, first_p = self.trail[post_idx]
        if self.resolve(first_s, first_p) != (d_seg, d_pos):
            return 0
        if any(self.resolve(s, (0, 0))[0] != d_seg for _, s, _ in self.trail[post_idx:]):
            return 0
        seg = self.segments[d_seg]
        post_cells = {g: c for g, c in seg.items() if c.last_seen >= d_step}
        pre_cells = {g: c for g, c in seg.items() if c.last_seen < d_step}
        if not post_cells or not pre_cells:
            return 0
        best_off = None
        best_score = (-1, 0.0)
        cand_offsets = set()
        post_doors = [g for g, c in post_cells.items() if is_door(c)]
        pre_doors = [g for g, c in pre_cells.items() if is_door(c)]
        for pd in post_doors:
            for qd in pre_doors:
                off = (qd[0] - pd[0], qd[1] - pd[1])
                if off != (0, 0):
                    cand_offsets.add(off)
        for ox in range(-25, 26):
            for oy in range(-15, 16):
                if (ox, oy) != (0, 0):
                    cand_offsets.add((ox, oy))
        for ox, oy in cand_offsets:
            respawn_pos = (d_pos[0] + ox, d_pos[1] + oy)
            has_respawn_door = any(
                (respawn_pos[0] + dx, respawn_pos[1] + dy) in pre_cells
                and is_door(pre_cells[(respawn_pos[0] + dx, respawn_pos[1] + dy)])
                for dx, dy in ((0, 1), (0, 0), (0, -1), (-1, 0), (1, 0))
            )
            if not has_respawn_door:
                continue
            m = tot = 0
            for g, c in post_cells.items():
                c2 = pre_cells.get((g[0] + ox, g[1] + oy))
                if c2 is None or c.kind == OCCUPIED or c2.kind == OCCUPIED:
                    continue
                u1 = len(set(c.hashes)) == 1
                u2 = len(set(c2.hashes)) == 1
                if u1 and u2:
                    continue
                tot += 1
                if not u1 and not u2 and _cells_match(c.hashes, c.pixels, c2):
                    m += 1
            if tot >= 15 and m / tot >= 0.70:
                score = (m, m / tot)
                if score > best_score:
                    best_score = score
                    best_off = (ox, oy)
        if best_off is None:
            return 0
        ox, oy = best_off
        post_snapshot = {
            g: MapCell(
                c.kind,
                c.tags,
                c.hashes,
                c.first_seen,
                c.last_seen,
                c.pixels.copy() if c.pixels is not None else None,
                getattr(c, "prior", None),
            )
            for g, c in post_cells.items()
        }
        trail_by_t = {t: self.resolve(s, p)[1] for t, s, p in self.trail[post_idx:] if self.resolve(s, (0, 0))[0] == d_seg}
        post_pts = [self.resolve(s, p)[1] for _, s, p in self.trail[post_idx:] if self.resolve(s, (0, 0))[0] == d_seg]
        post_filled = set()
        for i, p1 in enumerate(post_pts):
            post_filled.add(p1)
            if i + 1 < len(post_pts):
                p2 = post_pts[i + 1]
                if (p1[0] == p2[0]) != (p1[1] == p2[1]) and 1 < abs(p2[0] - p1[0]) + abs(p2[1] - p1[1]) <= MAX_STEP_FILL:
                    sx = (p2[0] > p1[0]) - (p2[0] < p1[0])
                    sy = (p2[1] > p1[1]) - (p2[1] < p1[1])
                    for k in range(1, abs(p2[0] - p1[0]) + abs(p2[1] - p1[1])):
                        post_filled.add((p1[0] + sx * k, p1[1] + sy * k))
        pre_pts = [self.resolve(s, p)[1] for _, s, p in self.trail[:post_idx] if self.resolve(s, (0, 0))[0] == d_seg]
        pre_visits: Counter = Counter()
        for i, p1 in enumerate(pre_pts):
            pre_visits[p1] += 1
            if i + 1 < len(pre_pts):
                p2 = pre_pts[i + 1]
                if (p1[0] == p2[0]) != (p1[1] == p2[1]) and 1 < abs(p2[0] - p1[0]) + abs(p2[1] - p1[1]) <= MAX_STEP_FILL:
                    sx = (p2[0] > p1[0]) - (p2[0] < p1[0])
                    sy = (p2[1] > p1[1]) - (p2[1] < p1[1])
                    for k in range(1, abs(p2[0] - p1[0]) + abs(p2[1] - p1[1])):
                        mid = (p1[0] + sx * k, p1[1] + sy * k)
                        c_mid = seg.get(mid)
                        if c_mid is None or c_mid.kind not in (BLOCKED, LEDGE, LEDGE_LEFT):
                            pre_visits[mid] += 1
        for g in post_filled:
            old_v = self.visits[d_seg].get(g, 0)
            keep_v = pre_visits.get(g, 0)
            moved_v = max(0, old_v - keep_v)
            if keep_v > 0:
                self.visits[d_seg][g] = keep_v
            else:
                self.visits[d_seg].pop(g, None)
            if moved_v > 0:
                self.visits[d_seg][(g[0] + ox, g[1] + oy)] += moved_v
        for g, cnt in pre_visits.items():
            if cnt > self.visits[d_seg].get(g, 0):
                self.visits[d_seg][g] = cnt
        warp_doors = {
            self._door_at(d_seg, self.resolve(s, p)[1])
            for _, wa, pa, wb, pb in self.warps
            for s, p in ((wa, pa), (wb, pb))
            if self.resolve(s, (0, 0))[0] == d_seg
        }
        ref_ground = next(
            (mc for mc in pre_cells.values() if mc.kind == WALKABLE and not is_door(mc) and len(set(mc.hashes)) == 1),
            None,
        )
        ref_obstacle = next(
            (
                mc for mc in pre_cells.values()
                if mc.kind == BLOCKED
                and mc.tags == ("obstacle",)
                and not is_door(mc)
                and len(mc.hashes) == 4
                and None not in mc.hashes
            ),
            None,
        )
        for g, c_snap in list(post_snapshot.items()):
            p_last = trail_by_t.get(c_snap.last_seen, d_pos)
            g_src = (g[0] + ox, g[1] + oy)
            prior_snap = getattr(c_snap, "prior", None)
            if prior_snap is not None and int(prior_snap[4]) < d_step:
                pk, pt, ph, pfs, pls, ppix = prior_snap
                seg[g] = MapCell(pk, pt, ph, pfs, pls, ppix)
                continue
            if c_snap.first_seen >= d_step:
                seg.pop(g, None)
                continue
            if (g[0] - ox, g[1] - oy) not in post_snapshot and p_last != d_pos:
                seg.pop(g, None)
                continue
            if is_door(c_snap) and g not in warp_doors and g_src in seg and is_door(seg[g_src]):
                nb_obs = next(
                    (
                        seg[nb]
                        for dx, dy in ((-1, 0), (1, 0), (0, 1))
                        for nb in [(g[0] + dx, g[1] + dy)]
                        if nb in seg and seg[nb].kind == BLOCKED and "obstacle" in seg[nb].tags and not is_door(seg[nb])
                    ),
                    ref_obstacle,
                )
                seg[g] = MapCell(
                    BLOCKED,
                    ("obstacle",),
                    nb_obs.hashes if nb_obs is not None else (None, None, None, None),
                    c_snap.first_seen,
                    c_snap.last_seen,
                    nb_obs.pixels if nb_obs is not None else None,
                )
                continue
            if (
                self.visits[d_seg].get(g, 0) > 0
                and (c_snap.kind in (BLOCKED, OCCUPIED) or "sign" in c_snap.tags)
                and not (is_door(c_snap) and g in warp_doors)
            ):
                seg[g] = MapCell(
                    WALKABLE,
                    ("ground",),
                    ref_ground.hashes if ref_ground is not None else (None, None, None, None),
                    c_snap.first_seen,
                    c_snap.last_seen,
                    ref_ground.pixels if ref_ground is not None else None,
                )
        for g, c_snap in sorted(post_snapshot.items(), key=lambda kv: (kv[1].last_seen, kv[1].first_seen)):
            g_dst = (g[0] + ox, g[1] + oy)
            c_old = seg.get(g_dst)
            first_s = min(c_old.first_seen, c_snap.first_seen) if c_old is not None else c_snap.first_seen
            last_s = max(c_old.last_seen, c_snap.last_seen) if c_old is not None else c_snap.last_seen
            if c_old is not None and is_door(c_old) and g_dst in warp_doors and not is_door(c_snap):
                c_old.last_seen = last_s
                continue
            if self.visits[d_seg].get(g_dst, 0) > 0 and c_snap.kind in (OCCUPIED, BLOCKED) and not is_door(c_snap):
                if c_old is not None and c_old.kind == WALKABLE:
                    c_old.last_seen = last_s
                    continue
                seg[g_dst] = MapCell(
                    WALKABLE,
                    ("ground",),
                    ref_ground.hashes if ref_ground is not None else c_snap.hashes,
                    first_s,
                    last_s,
                    ref_ground.pixels if ref_ground is not None else c_snap.pixels,
                )
                continue
            seg[g_dst] = MapCell(c_snap.kind, c_snap.tags, c_snap.hashes, first_s, last_s, c_snap.pixels)
        self.trail = [
            (t, d_seg, (self.resolve(s, p)[1][0] + ox, self.resolve(s, p)[1][1] + oy))
            if (i >= post_idx and self.resolve(s, (0, 0))[0] == d_seg)
            else (t, s, p)
            for i, (t, s, p) in enumerate(self.trail)
        ]
        old_pos = self.pos
        if self.segment == d_seg and self.pos is not None:
            self.pos = (self.pos[0] + ox, self.pos[1] + oy)
            if getattr(self, "_anchor_place", None) is not None and self._anchor_place[0] == d_seg:
                ap = self._anchor_place[1]
                self._anchor_place = (d_seg, (ap[0] + ox, ap[1] + oy))
        if getattr(self, "battle_place", None) is not None:
            bs, bp = self.resolve(*self.battle_place)
            if bs == d_seg and bp != d_pos:
                self.battle_place = (d_seg, (bp[0] + ox, bp[1] + oy))
        self.__dict__.setdefault("healed_shifts", [])
        if old_pos is not None and self.pos is not None and old_pos != self.pos:
            self.healed_shifts.append({
                "segment": d_seg,
                "from_step": d_step,
                "to_step": self.step,
                "ox": ox,
                "oy": oy,
                "old_pos": old_pos,
                "new_pos": self.pos,
            })
        self._invalidate_query_caches()
        return 1

    def consolidate(self, judge: Optional[Callable[[int, int, Dict[str, Any]], Optional[bool]]] = None
                    ) -> List[Dict[str, Any]]:
        self._sanitize_post_defeat_state()
        self._sanitize_unplaced_post_warp_state()
        self._heal_subcell_merged_overwrites()
        self._heal_post_defeat_shifts()
        for si in range(len(self.segments)):
            self._heal_drift_swaths(si)
        self._heal_unwarped_segment_splits()
        self.prune_transient_segments()
        self._heal_aliased_merged_doors()
        pair_cache = getattr(self, "_consolidate_pair_cache", None)
        if pair_cache is None:
            pair_cache = {}
            self._consolidate_pair_cache = pair_cache
        merged = []
        while True:
            live = [si for si, seg in enumerate(self.segments) if seg and si not in self.merged_into]
            seg_vers = {si: self._segment_index(si)[5] for si in live}
            seg_infos = {si: (self.info(si).kind, self.info(si).name) for si in live}
            global_pair_sig = (
                len(self.warps),
                len(self.trail),
                len(self.merged_into),
                len(getattr(self, "defeats", ())),
                judge is not None,
            )
            best = None
            for i, target in enumerate(live):
                ver_t = seg_vers[target]
                info_t = seg_infos[target]
                for source in live[i + 1:]:
                    pair_key = (
                        source,
                        target,
                        seg_vers[source],
                        ver_t,
                        seg_infos[source],
                        info_t,
                        global_pair_sig,
                    )
                    if pair_key in pair_cache and pair_cache[pair_key] is False:
                        continue
                    o = self.overlap(source, target)
                    valid_o = (
                        o is not None
                        and o["matches"] >= CONSOLIDATE_MIN_CELLS
                        and o["agreement"] >= CONSOLIDATE_MIN_AGREEMENT
                        and (
                            o["votes"] >= CONSOLIDATE_MARGIN * o["rival"]
                            or (
                                o["votes"] >= CONSOLIDATE_MIN_VOTES
                                and o["agreement"] - o["rival_agreement"] >= CONSOLIDATE_AGREEMENT_LEAD
                            )
                            or (
                                o["matches"] >= 60
                                and o["agreement"] >= 0.88
                                and o["agreement"] - o["rival_agreement"] >= 0.35
                            )
                        )
                    )
                    if not valid_o:
                        o = self._warp_anchored_overlap(source, target)
                        if o is None:
                            o = self._trail_anchored_overlap(source, target)
                        if o is None:
                            o = self._outdoor_boundary_overlap(source, target)
                        if o is None:
                            o = self._subcell_single_screen_overlap(source, target)
                        if o is None:
                            pair_cache[pair_key] = False
                            continue
                    if best is not None and o["matches"] <= best["matches"]:
                        continue
                    if self.merge_breaks_doors(source, target, o["offset"]):
                        self.stats["merge_door_vetoes"] += 1
                        pair_cache[pair_key] = False
                        continue
                    if not self._judged_same(source, target, o, judge):
                        pair_cache[pair_key] = False
                        continue
                    best = dict(o, source=source, target=target)
            if best is None:
                self._heal_aliased_merged_doors()
                return merged
            self._merge(best["source"], best["target"], best["offset"])
            pair_cache.clear()
            self.stats["consolidated"] += 1
            merged.append(best)

    def relocalise(self, frame: np.ndarray, exclude: Optional[int] = None, shift: Cell = (0, 0),
                   allowed: Optional[Callable[[int, Cell], bool]] = None,
                   warp_targets: Optional[set] = None,
                   expected_pos: Optional[Cell] = None) -> Optional[Tuple[int, Cell]]:
        a = _screen(frame)
        masked_cells = self._overlay_masked_cells(frame, shift)
        local: Dict[Cell, Tuple[Optional[str], ...]] = {}
        local_pixels: Dict[Cell, np.ndarray] = {}
        local_ranks: Dict[Cell, Tuple[bytes, ...]] = {}
        blank_local: List[Cell] = []
        for (x, y), piece in _local_cells(a, shift):
            if (x, y) == (0, 0) or (x, y) in masked_cells:
                continue
            # blank cells match everywhere, so they do not vote
            if int(piece.min()) == int(piece.max()):
                blank_local.append((x, y))
                continue
            quarters = split_quarters(piece)
            local[(x, y)] = self._cell_hashes(quarters)
            local_pixels[(x, y)] = piece
            rank_sig = _quarter_rank_signature(piece)
            if rank_sig is not None:
                local_ranks[(x, y)] = rank_sig
        core_local = {
            k: v for k, v in local.items()
            if max(abs(k[0]), abs(k[1])) <= RELOCALISE_WARP_CORE_RADIUS
        }
        core_blank = [
            k for k in blank_local
            if max(abs(k[0]), abs(k[1])) <= RELOCALISE_WARP_CORE_RADIUS
        ]
        best = None
        for si, seg in enumerate(self.segments):
            if si == exclude or not seg:
                continue
            _, _, _, index, block_index, _ = self._segment_index(si)
            votes = self._collect_offset_votes(local, index, block_index)
            if local_ranks:
                rank_votes = self._collect_offset_votes(local_ranks, index, {})
                for off, cnt in rank_votes.items():
                    if cnt > votes[off]:
                        votes[off] = cnt
            seg_warps = [wp for w_si, wp in (warp_targets or ()) if w_si == si]
            for wp in seg_warps:
                if wp not in votes:
                    votes[wp] = 1
            if not votes:
                continue
            cand_offsets = [o for o, _ in votes.most_common(RELOCALISE_CANDIDATES)]
            for wp in seg_warps:
                if wp not in cand_offsets:
                    cand_offsets.append(wp)
            ranked = sorted(
                (self._screen_agreement(seg, local, o, blank_local, local_pixels), o)
                for o in cand_offsets
            )[::-1]
            best_m, best_ov = ranked[0][0]
            best_frac = best_m / max(1, best_ov)
            close = [
                (o, overlap, m)
                for (m, overlap), o in ranked
                if m >= RELOCALISE_CLOSE_CALL * best_m
                or (
                    seg_warps
                    and overlap > 0
                    and any(max(abs(o[0] - wp[0]), abs(o[1] - wp[1])) <= DOOR_REACH for wp in seg_warps)
                    and m / overlap >= RELOCALISE_CLOSE_CALL * best_frac
                )
            ]
            if len(close) > 1 and seg_warps:
                warp_scored = []
                for o, overlap, m in close:
                    if not any(max(abs(o[0] - wp[0]), abs(o[1] - wp[1])) <= DOOR_REACH for wp in seg_warps):
                        continue
                    cm, cov = self._screen_agreement(seg, core_local, o, core_blank, local_pixels)
                    if cov > 0 and cm >= RELOCALISE_MIN_FRACTION * cov:
                        min_dist = min(abs(o[0] - wp[0]) + abs(o[1] - wp[1]) for wp in seg_warps)
                        on_door = int(o in seg and is_door(seg[o]))
                        warp_scored.append(((on_door, -min_dist, cm / cov, m / max(1, overlap), m), o, overlap, m))
                if warp_scored:
                    warp_scored.sort(reverse=True)
                    _, w_off, w_ov, w_m = warp_scored[0]
                    close = [(w_off, w_ov, w_m)]
            if len(close) > 1:
                distinctive = sorted(
                    ((self._distinctive_matches(seg, index, local, o, block_index), o, overlap, m)
                     for o, overlap, m in close),
                    reverse=True,
                )
                if distinctive[0][0] - distinctive[1][0] >= DISTINCTIVE_LEAD:
                    close = [(distinctive[0][1], distinctive[0][2], distinctive[0][3])]
                else:
                    top_o, top_ov, top_m = close[0]
                    second_m = ranked[1][0][0] if len(ranked) > 1 else 0
                    lead_needed = max(6, int(0.08 * max(1, top_ov)))
                    if (
                        top_ov > 0
                        and top_m >= 0.92 * top_ov
                        and top_m - second_m >= lead_needed
                    ):
                        close = [(top_o, top_ov, top_m)]
                    elif (
                        not self.faded
                        and si == self.segment
                        and self.pos is not None
                    ):
                        target_pos = expected_pos if expected_pos is not None else self.pos
                        max_reach = max(
                            MAX_STEP_FILL,
                            abs(target_pos[0] - self.pos[0]) + abs(target_pos[1] - self.pos[1]),
                        )
                        dist_by_o = {o: d_cnt for d_cnt, o, _, _ in distinctive}
                        near_cur = [
                            (
                                abs(o[0] - target_pos[0]) + abs(o[1] - target_pos[1]),
                                -dist_by_o.get(o, 0),
                                -(m / overlap),
                                -m,
                                o,
                                overlap,
                                m,
                            )
                            for o, overlap, m in close
                            if overlap > 0
                            and m >= 0.85 * overlap
                            and abs(o[0] - self.pos[0]) + abs(o[1] - self.pos[1]) <= max_reach
                        ]
                        if near_cur:
                            near_cur.sort()
                            if (
                                len(near_cur) == 1
                                or near_cur[0][:4] < near_cur[1][:4]
                            ):
                                *_, n_o, n_ov, n_m = near_cur[0]
                                close = [(n_o, n_ov, n_m)]
                            else:
                                continue
                        else:
                            continue
                    else:
                        continue
            offset, overlap, n = close[0]
            # a small room shows few content cells: ask for most of them rather than the fixed minimum
            needed = min(RELOCALISE_MIN_CELLS, max(10, int(0.6 * len(local))))
            min_fraction = RELOCALISE_MIN_FRACTION
            if seg_warps and any(max(abs(offset[0] - wp[0]), abs(offset[1] - wp[1])) <= DOOR_REACH for wp in seg_warps):
                cm, cov = self._screen_agreement(seg, core_local, offset, core_blank, local_pixels)
                if cov > 0 and cm >= RELOCALISE_MIN_FRACTION * cov:
                    min_fraction = RELOCALISE_WARP_MIN_FRACTION
            if n >= needed and n >= min_fraction * overlap:
                if self._blacks_out(frame, si, offset, shift):
                    continue
                if allowed is not None and not allowed(si, offset):
                    self.stats["relocalise_door_vetoes"] += 1
                    continue
                if best is None or n > best[0]:
                    best = (n, si, offset)
        return None if best is None else (best[1], best[2])

    def _placement_screen_agreement(
        self,
        frame: np.ndarray,
        segment: int,
        pos: Cell,
        shift: Cell = (0, 0),
    ) -> Tuple[int, int]:
        if not (0 <= segment < len(self.segments)) or not self.segments[segment]:
            return 0, 0
        seg = self.segments[segment]
        a_scr = _screen(frame)
        masked = self._overlay_masked_cells(frame, shift)
        local: Dict[Cell, Tuple[Optional[str], ...]] = {}
        lp: Dict[Cell, np.ndarray] = {}
        blank: List[Cell] = []
        for (lx, ly), piece in _local_cells(a_scr, shift):
            if (lx, ly) == (0, 0) or (lx, ly) in masked:
                continue
            if int(piece.min()) == int(piece.max()):
                blank.append((lx, ly))
                continue
            local[(lx, ly)] = self._cell_hashes(split_quarters(piece))
            lp[(lx, ly)] = piece
        return self._screen_agreement(seg, local, pos, blank, lp)

    @staticmethod
    def _screen_agreement(seg: Dict[Cell, MapCell], local: Dict[Cell, Tuple[Optional[str], ...]],
                          offset: Cell, blank_local: Iterable[Cell] = (),
                          local_pixels: Optional[Dict[Cell, np.ndarray]] = None) -> Tuple[int, int]:
        placed = [
            (seg.get((offset[0] + x, offset[1] + y)), h, (local_pixels or {}).get((x, y)))
            for (x, y), h in local.items()
        ]
        placed = [(c, h, p) for c, h, p in placed if c is not None and c.kind != OCCUPIED]
        blank_disagreements = sum(
            1 for (x, y) in blank_local
            if (c := seg.get((offset[0] + x, offset[1] + y))) is not None
            and c.kind != OCCUPIED
            and c.pixels is not None
            and int(c.pixels.min()) != int(c.pixels.max())
        )
        return sum(1 for c, h, p in placed if _cells_match(h, p, c)), len(placed) + blank_disagreements

    @staticmethod
    def _distinctive_matches(seg: Dict[Cell, MapCell], index: Dict[Tuple[Optional[str], ...], List[Cell]],
                             local: Dict[Cell, Tuple[Optional[str], ...]], offset: Cell,
                             block_index: Optional[Dict[Tuple[Any, ...], List[Cell]]] = None) -> int:
        single = sum(1 for (x, y), h in local.items()
                     if len(index.get(h, ())) <= DISTINCTIVE_MAX_COPIES
                     and (c := seg.get((offset[0] + x, offset[1] + y))) is not None and c.hashes == h)
        if block_index is None:
            return single
        blocks = sum(
            1 for (x, y), h in local.items()
            if (x + 1, y) in local and (x, y + 1) in local and (x + 1, y + 1) in local
            and len(block_index.get((h, local[(x + 1, y)], local[(x, y + 1)], local[(x + 1, y + 1)]), ()))
            <= DISTINCTIVE_MAX_COPIES
            and all((c := seg.get((offset[0] + x + dx, offset[1] + y + dy))) is not None
                    and c.hashes == local[(x + dx, y + dy)]
                    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)))
        )
        return single + blocks

    @staticmethod
    def _door_cells_compatible(cp: Optional[MapCell], cq: Optional[MapCell]) -> bool:
        if cp is None or cq is None:
            return False
        if _cells_match(cp.hashes, cp.pixels, cq):
            return True
        return (
            bool(cp.hashes)
            and bool(cq.hashes)
            and len(cp.hashes) >= 2
            and len(cq.hashes) >= 2
            and None not in cp.hashes[:2]
            and cp.hashes[:2] == cq.hashes[:2]
        )

    def _drifted_door_prior_agreement(self, segment: int, p_new: Cell, p_old: Cell) -> Tuple[int, int, int]:
        seg = self.segments[segment] if 0 <= segment < len(self.segments) else {}
        if not seg:
            return 0, 0, 0
        m = tot = used_prior = 0
        for ox in range(-4, 5):
            for oy in range(-3, 4):
                c1 = seg.get((p_new[0] + ox, p_new[1] + oy))
                c2 = seg.get((p_old[0] + ox, p_old[1] + oy))
                if c1 is None or c2 is None:
                    continue
                c2_eff = c2
                if (ox, oy) != (0, 0) and getattr(c2, "prior", None) is not None and len(c2.prior) >= 6:
                    pk, pt, ph, pfs, pls, ppix = c2.prior[:6]
                    c2_eff = MapCell(pk, pt, ph, pfs, pls, ppix)
                    used_prior += 1
                u1 = len(set(c1.hashes)) == 1
                u2 = len(set(c2_eff.hashes)) == 1
                if u1 and u2:
                    continue
                tot += 1
                if not u1 and not u2 and (
                    _cells_match(c1.hashes, c1.pixels, c2_eff)
                    or (is_door(c1) and is_door(c2_eff) and self._door_cells_compatible(c1, c2_eff))
                ):
                    m += 1
        return m, tot, used_prior

    def _is_drifted_same_segment_door(self, segment: int, dp: Cell, dq: Cell) -> bool:
        if dp == dq or max(abs(dp[0] - dq[0]), abs(dp[1] - dq[1])) > DOOR_SNAP_REACH:
            return False
        seg = self.segments[segment] if 0 <= segment < len(self.segments) else {}
        if not seg:
            return False

        def _door_cell(c: Optional[MapCell]) -> Optional[MapCell]:
            if c is None:
                return None
            if is_door(c):
                return c
            pr = getattr(c, "prior", None)
            if pr is not None and len(pr) >= 6:
                pk, pt, ph, pfs, pls, ppix = pr[:6]
                mc = MapCell(pk, pt, ph, pfs, pls, ppix)
                if is_door(mc):
                    return mc
            return None

        cp = _door_cell(seg.get(dp))
        cq = _door_cell(seg.get(dq))
        if not self._door_cells_compatible(cp, cq):
            return False
        for p_new, p_old in ((dp, dq), (dq, dp)):
            m, tot, used_prior = self._drifted_door_prior_agreement(segment, p_new, p_old)
            if used_prior >= 3 and tot >= 12 and m >= 0.65 * tot:
                return True
        return False

    def _same_door(self, segment: int, p: Cell, q: Cell) -> bool:
        if max(abs(p[0] - q[0]), abs(p[1] - q[1])) <= DOOR_REACH:
            return True
        if 0 <= segment < len(self.segments) and self.segments[segment]:
            seg = self.segments[segment]
            if self._blocked_barrier_between(seg, p, q):
                return False
            dp, dq = self._door_at(segment, p), self._door_at(segment, q)
            cp, cq = seg.get(p), seg.get(q)
            p_far_non_door = (
                cp is not None
                and not is_door(cp)
                and (
                    dp not in seg
                    or not is_door(seg[dp])
                    or max(abs(dp[0] - p[0]), abs(dp[1] - p[1])) > DOOR_REACH
                )
            )
            q_far_non_door = (
                cq is not None
                and not is_door(cq)
                and (
                    dq not in seg
                    or not is_door(seg[dq])
                    or max(abs(dq[0] - q[0]), abs(dq[1] - q[1])) > DOOR_REACH
                )
            )
            if p_far_non_door or q_far_non_door:
                if self.info(segment).kind == OUTDOORS and max(abs(dp[0] - dq[0]), abs(dp[1] - dq[1])) <= DOOR_REACH:
                    return True
                if max(abs(dp[0] - dq[0]), abs(dp[1] - dq[1])) <= DOOR_SNAP_REACH:
                    return self._is_drifted_same_segment_door(segment, dp, dq)
                return False
            if max(abs(dp[0] - dq[0]), abs(dp[1] - dq[1])) <= DOOR_REACH:
                return True
            if max(abs(dp[0] - dq[0]), abs(dp[1] - dq[1])) <= DOOR_SNAP_REACH:
                return self._is_drifted_same_segment_door(segment, dp, dq)
        return False

    @staticmethod
    def door_conflicts(warps: List[Tuple[int, int, Cell, int, Cell]], moves: List[Optional[str]],
                       same_door: Optional[Callable[[int, Cell, Cell], bool]] = None) -> int:
        def near(s: int, p: Cell, q: Cell) -> bool:
            if same_door is not None:
                return same_door(s, p, q)
            return max(abs(p[0] - q[0]), abs(p[1] - q[1])) <= DOOR_REACH

        conflicts, ends = 0, []
        for (_, a, pa, b, pb), move in zip(warps, moves):
            if a == b:
                conflicts += 1
                continue
            for end in ((a, pa, b, pb), (b, pb, a, pa)):
                s, p, other, q = end
                if not any(
                    s == s2 and near(s, p, p2) and other == other2 and near(other, q, q2)
                    for s2, p2, other2, q2 in ends
                ):
                    ends.append(end)
        for i, (s, p, other, q) in enumerate(ends):
            conflicts += sum(1 for s2, p2, other2, q2 in ends[i + 1:]
                             if s == s2 and near(s, p, p2) and (other != other2 or not near(other, q, q2)))
        return conflicts

    def _is_doorless_inplace_warp(
        self,
        a: int,
        pa: Cell,
        b: int,
        pb: Cell,
        source: int,
        target: int,
        offset: Cell,
    ) -> bool:
        if {a, b} != {source, target}:
            return False
        dx, dy = offset
        src_p = pa if a == source else pb
        dst_p = pb if a == source else pa
        src_door = self._door_at(source, src_p)
        dst_door = self._door_at(target, dst_p)
        src_seg = self.segments[source] if 0 <= source < len(self.segments) else {}
        dst_seg = self.segments[target] if 0 <= target < len(self.segments) else {}
        src_has_door = src_door in src_seg and is_door(src_seg[src_door])
        dst_has_door = dst_door in dst_seg and is_door(dst_seg[dst_door])
        if src_has_door or dst_has_door:
            return False
        c_src = src_seg.get(src_p)
        c_dst = dst_seg.get(dst_p)
        if c_src is None or c_dst is None:
            return False
        if c_src.kind in (OCCUPIED, UNKNOWN) or c_dst.kind in (OCCUPIED, UNKNOWN):
            return False
        if "unknown" in c_src.tags or "unknown" in c_dst.tags:
            return False
        trans_src_p = (src_p[0] + dx, src_p[1] + dy)
        return max(abs(trans_src_p[0] - dst_p[0]), abs(trans_src_p[1] - dst_p[1])) <= MAX_STEP_FILL

    def _is_scripted_cutscene_warp(
        self,
        a: int,
        pa: Cell,
        b: int,
        pb: Cell,
        move: Optional[str],
        source: Optional[int] = None,
        target: Optional[int] = None,
        offset: Cell = (0, 0),
    ) -> bool:
        if move in DIRECTIONS:
            return False
        ra, rpa = self.resolve(a, pa)
        if source is not None and target is not None and ra == source:
            ra, rpa = target, (rpa[0] + offset[0], rpa[1] + offset[1])
        rb, rpb = self.resolve(b, pb)
        if source is not None and target is not None and rb == source:
            rb, rpb = target, (rpb[0] + offset[0], rpb[1] + offset[1])
        if ra == rb or not self._has_min_observations(ra):
            return False
        seg_a = self.segments[ra] if 0 <= ra < len(self.segments) else {}
        da = self._door_at(ra, rpa)
        ca = seg_a.get(da)
        if ca is None or is_door(ca) or ca.kind in (OCCUPIED, UNKNOWN):
            return False
        for (_, a2, pa2, b2, pb2), m2 in zip(self.warps, self.warp_moves):
            if (a2, pa2, b2, pb2, m2) == (a, pa, b, pb, move):
                continue
            ra2, rpa2 = self.resolve(a2, pa2)
            if source is not None and target is not None and ra2 == source:
                ra2, rpa2 = target, (rpa2[0] + offset[0], rpa2[1] + offset[1])
            rb2, rpb2 = self.resolve(b2, pb2)
            if source is not None and target is not None and rb2 == source:
                rb2, rpb2 = target, (rpb2[0] + offset[0], rpb2[1] + offset[1])
            if ra2 == rb2:
                continue
            if (ra2 == ra and self._same_door(ra, rpa, rpa2)) or (rb2 == ra and self._same_door(ra, rpa, rpb2)):
                return False
        seg_b = self.segments[rb] if 0 <= rb < len(self.segments) else {}
        cb = seg_b.get(rpb)
        if cb is not None and is_door(cb):
            return False
        near_b_door = any(
            (rpb[0] + ox, rpb[1] + oy) in seg_b and is_door(seg_b[(rpb[0] + ox, rpb[1] + oy)])
            for ox in (-1, 0, 1)
            for oy in (-1, 0, 1)
        )
        return not near_b_door

    def _is_intra_room_reset_warp(
        self,
        a: int,
        pa: Cell,
        b: int,
        pb: Cell,
        move: Optional[str],
        source: Optional[int] = None,
        target: Optional[int] = None,
        offset: Cell = (0, 0),
    ) -> bool:
        ra, rpa = self.resolve(a, pa)
        if source is not None and target is not None and ra == source:
            ra, rpa = target, (rpa[0] + offset[0], rpa[1] + offset[1])
        rb, rpb = self.resolve(b, pb)
        if source is not None and target is not None and rb == source:
            rb, rpb = target, (rpb[0] + offset[0], rpb[1] + offset[1])
        if ra != rb or self.info(ra).kind == OUTDOORS:
            return False
        seg = self.segments[ra] if 0 <= ra < len(self.segments) else {}
        if not seg:
            return False
        ca = seg.get(rpa)
        da = self._door_at(ra, rpa)
        if ca is not None and is_door(ca):
            return False
        if da in seg and is_door(seg[da]) and max(abs(da[0] - rpa[0]), abs(da[1] - rpa[1])) <= DOOR_REACH:
            return False
        cb = seg.get(rpb)
        db = self._door_at(rb, rpb)
        if cb is not None and is_door(cb):
            return False
        if db in seg and is_door(seg[db]) and max(abs(db[0] - rpb[0]), abs(db[1] - rpb[1])) <= DOOR_REACH:
            return False
        if self.visits[rb].get(rpb, 0) > 0:
            return True
        return any(
            self.visits[rb].get((rpb[0] + ox, rpb[1] + oy), 0) > 0
            and not is_door(seg.get((rpb[0] + ox, rpb[1] + oy), MapCell(UNKNOWN, (), (), 0, 0)))
            for ox in (-1, 0, 1)
            for oy in (-1, 0, 1)
        )

    def _is_round_trip_same_door_warp(
        self,
        a: int,
        pa: Cell,
        b: int,
        pb: Cell,
        move: Optional[str],
        source: int,
        target: int,
        offset: Cell,
    ) -> bool:
        if {a, b} != {source, target}:
            return False
        if self._is_doorless_inplace_warp(a, pa, b, pb, source, target, offset):
            return True
        if self._is_intra_room_reset_warp(a, pa, b, pb, move, source, target, offset):
            return True
        dx, dy = offset
        src_p = pa if a == source else pb
        dst_p = pb if a == source else pa
        src_door = self._door_at(source, src_p)
        dst_door = self._door_at(target, dst_p)
        src_seg = self.segments[source] if 0 <= source < len(self.segments) else {}
        dst_seg = self.segments[target] if 0 <= target < len(self.segments) else {}
        src_has_door = src_door in src_seg and is_door(src_seg[src_door])
        dst_has_door = dst_door in dst_seg and is_door(dst_seg[dst_door])
        if not src_has_door and move in DIRECTIONS and a == source:
            mdx, mdy = DIRECTIONS[move]
            for k in range(1, MAX_STEP_FILL + 1):
                cand = (src_p[0] + mdx * k, src_p[1] + mdy * k)
                if cand in src_seg and is_door(src_seg[cand]):
                    src_door = cand
                    src_has_door = True
                    break
        trans_src_door = (src_door[0] + dx, src_door[1] + dy)
        if not dst_has_door and trans_src_door in dst_seg and is_door(dst_seg[trans_src_door]):
            if max(abs(dst_p[0] - trans_src_door[0]), abs(dst_p[1] - trans_src_door[1])) <= 2:
                dst_door = trans_src_door
                dst_has_door = True
        if not (src_has_door and dst_has_door):
            return False
        return max(abs(trans_src_door[0] - dst_door[0]), abs(trans_src_door[1] - dst_door[1])) <= DOOR_REACH

    def merge_breaks_doors(self, source: int, target: int, offset: Cell) -> bool:
        def moved(si: int, p: Cell) -> Tuple[int, Cell]:
            return (target, (p[0] + offset[0], p[1] + offset[1])) if si == source else (si, p)

        src_seg = self.segments[source] if 0 <= source < len(self.segments) else {}
        dst_seg = self.segments[target] if 0 <= target < len(self.segments) else {}
        for g, c_src in src_seg.items():
            if not is_door(c_src):
                continue
            g_dst = (g[0] + offset[0], g[1] + offset[1])
            c_dst = dst_seg.get(g_dst)
            if (
                c_dst is not None
                and c_dst.kind not in (OCCUPIED, UNKNOWN)
                and "unknown" not in (c_dst.tags or ())
                and not (g_dst == (0, 0) and c_dst.tags == ("player",))
                and not is_door(c_dst)
            ):
                snapped = self._door_at(target, g_dst)
                if (
                    snapped not in dst_seg
                    or not is_door(dst_seg[snapped])
                    or max(abs(snapped[0] - g_dst[0]), abs(snapped[1] - g_dst[1])) > DOOR_REACH
                ):
                    return True
        for g_dst, c_dst in dst_seg.items():
            if not is_door(c_dst):
                continue
            g_src = (g_dst[0] - offset[0], g_dst[1] - offset[1])
            c_src = src_seg.get(g_src)
            if (
                c_src is not None
                and c_src.kind not in (OCCUPIED, UNKNOWN)
                and "unknown" not in (c_src.tags or ())
                and not (g_src == (0, 0) and c_src.tags == ("player",))
                and not is_door(c_src)
            ):
                snapped = self._door_at(source, g_src)
                if (
                    snapped not in src_seg
                    or not is_door(src_seg[snapped])
                    or max(abs(snapped[0] - g_src[0]), abs(snapped[1] - g_src[1])) > DOOR_REACH
                ):
                    return True
        if self.info(source).kind != OUTDOORS and self.info(target).kind != OUTDOORS:
            v_src = self.visits[source] if 0 <= source < len(self.visits) else {}
            v_dst = self.visits[target] if 0 <= target < len(self.visits) else {}
            visited_blocked = 0
            for g, c_src in src_seg.items():
                g_dst = (g[0] + offset[0], g[1] + offset[1])
                c_dst = dst_seg.get(g_dst)
                if c_dst is None:
                    continue
                if (
                    c_src.kind == WALKABLE
                    and v_src.get(g, 0) > 0
                    and c_dst.kind == BLOCKED
                    and not is_door(c_dst)
                    and not self._is_traversed_dark_walkway_cell(target, g_dst, c_dst)
                    and not self._is_traversed_dark_walkway_cell(source, g, c_src)
                ):
                    visited_blocked += 1
                elif (
                    c_dst.kind == WALKABLE
                    and v_dst.get(g_dst, 0) > 0
                    and c_src.kind == BLOCKED
                    and not is_door(c_src)
                    and not self._is_traversed_dark_walkway_cell(source, g, c_src)
                    and not self._is_traversed_dark_walkway_cell(target, g_dst, c_dst)
                ):
                    visited_blocked += 1
                if visited_blocked >= 2:
                    return True

        after: List[Tuple[int, int, Cell, int, Cell]] = []
        after_moves: List[Optional[str]] = []
        before_warps: List[Tuple[int, int, Cell, int, Cell]] = []
        for (t, a, pa, b, pb), m in zip(self.warps, self.warp_moves):
            if self._is_round_trip_same_door_warp(a, pa, b, pb, m, source, target, offset):
                continue
            if self._is_scripted_cutscene_warp(a, pa, b, pb, m, source, target, offset):
                continue
            if self._is_intra_room_reset_warp(a, pa, b, pb, m, source, target, offset):
                continue
            ra, rpa = self.resolve(a, pa)
            rb, rpb = self.resolve(b, pb)
            da = self._door_at(ra, rpa)
            db = self._door_at(rb, rpb)
            seg_a = self.segments[ra] if 0 <= ra < len(self.segments) else {}
            seg_b = self.segments[rb] if 0 <= rb < len(self.segments) else {}
            if (
                self._is_phantom_interior_ground_warp_endpoint(ra, rpa)
                or self._is_phantom_interior_ground_warp_endpoint(rb, rpb)
            ):
                continue
            if {ra, rb} == {source, target}:
                if (
                    (da in seg_a and is_door(seg_a[da]))
                    or (db in seg_b and is_door(seg_b[db]))
                ):
                    return True
            after.append((t, *moved(a, pa), *moved(b, pb)))
            after_moves.append(m)
            before_warps.append((t, a, pa, b, pb))

        overlap_cache: Dict[Tuple[int, int], Optional[Dict[str, Any]]] = {}

        def coupled_same(other1: int, q1: Cell, other2: int, q2: Cell) -> bool:
            if other1 == other2:
                return self._same_door(other1, q1, q2)
            cache_key = (other1, other2)
            if cache_key not in overlap_cache:
                ov_cand = self.overlap(other1, other2)
                if ov_cand is None or ov_cand["matches"] < CONSOLIDATE_MIN_CELLS or ov_cand["agreement"] < CONSOLIDATE_MIN_AGREEMENT:
                    ov_cand = self._subcell_single_screen_overlap(other1, other2) or self._subcell_single_screen_overlap(other2, other1)
                    if ov_cand is not None and self._subcell_single_screen_overlap(other1, other2) is None:
                        ov_cand = dict(ov_cand, offset=(-ov_cand["offset"][0], -ov_cand["offset"][1]))
                overlap_cache[cache_key] = ov_cand
            ov = overlap_cache[cache_key]
            if (
                ov is not None
                and ov["matches"] >= CONSOLIDATE_MIN_CELLS
                and ov["agreement"] >= CONSOLIDATE_MIN_AGREEMENT
                and self._judged_same(other1, other2, ov, None)
            ):
                dq1 = self._door_at(other1, q1)
                trans_q1 = (dq1[0] + ov["offset"][0], dq1[1] + ov["offset"][1])
                if self._same_door(other2, trans_q1, q2):
                    return True
            return False

        before_conflicts, ends = 0, []
        for _, a, pa, b, pb in before_warps:
            if a == b:
                before_conflicts += 1
                continue
            ends += [(a, pa, b, pb), (b, pb, a, pa)]
        for i, (s, p, other, q) in enumerate(ends):
            before_conflicts += sum(
                1
                for s2, p2, other2, q2 in ends[i + 1:]
                if s == s2
                and self._same_door(s, p, p2)
                and {other, other2} != {source, target}
                and not coupled_same(other, q, other2, q2)
            )
        after_conflicts, after_ends = 0, []
        for _, a, pa, b, pb in after:
            if a == b:
                after_conflicts += 1
                continue
            after_ends += [(a, pa, b, pb), (b, pb, a, pa)]
        for i, (s, p, other, q) in enumerate(after_ends):
            after_conflicts += sum(
                1
                for s2, p2, other2, q2 in after_ends[i + 1:]
                if s == s2
                and self._same_door(s, p, p2)
                and not coupled_same(other, q, other2, q2)
            )
        return after_conflicts > before_conflicts

    def arrival_breaks_doors(self, segment: int, pos: Cell) -> bool:
        if self.in_battle and self.battle_place is None:
            return False
        move = self.fade_direction if self.fade_direction in DIRECTIONS else None
        cur_seg, cur_pos = self.resolve(self.segment, self.pos)
        dst_seg, dst_pos = self.resolve(segment, pos)
        if not self.faded and cur_seg == dst_seg:
            return False
        if (cur_seg, cur_pos) == (dst_seg, dst_pos) and move is None:
            return False
        if (
            cur_seg == dst_seg
            and move is None
            and self.defeats
            and self.resolve(self.defeats[-1]["segment"], self.defeats[-1]["pos"])[0] != cur_seg
        ):
            return False
        if self._is_scripted_cutscene_warp(self.segment, self.pos, segment, pos, move):
            return False
        if self._is_intra_room_reset_warp(self.segment, self.pos, segment, pos, move):
            return False
        if cur_seg != dst_seg and self.info(dst_seg).kind != OUTDOORS:
            doors = self.door_list(dst_seg)
            rec_doors_dst = self.recessed_south_wall_doorways(dst_seg)
            if (
                doors
                and not any(
                    max(abs(dst_pos[0] - c[0]), abs(dst_pos[1] - c[1])) <= DOOR_REACH
                    for d in doors
                    for c in d["cells"]
                )
                and not any(
                    max(abs(dst_pos[0] - rc[0]), abs(dst_pos[1] - rc[1])) <= DOOR_REACH
                    for rc in rec_doors_dst
                )
            ):
                return True
        if (
            not self.faded
            and cur_seg != dst_seg
            and (self.info(cur_seg).kind != OUTDOORS or self.info(dst_seg).kind != OUTDOORS)
        ):
            cur_doors = self.door_list(cur_seg)
            rec_doors_cur = self.recessed_south_wall_doorways(cur_seg)
            if (
                (not cur_doors and not rec_doors_cur)
                or (
                    not any(
                        max(abs(cur_pos[0] - c[0]), abs(cur_pos[1] - c[1])) <= DOOR_REACH
                        for d in cur_doors
                        for c in d["cells"]
                    )
                    and not any(
                        max(abs(cur_pos[0] - rc[0]), abs(cur_pos[1] - rc[1])) <= DOOR_REACH
                        for rc in rec_doors_cur
                    )
                )
            ):
                return True
        base_warps: List[Tuple[int, int, Cell, int, Cell]] = []
        base_moves: List[Optional[str]] = []
        for (t, a, pa, b, pb), m in zip(self.warps, self.warp_moves):
            if self._is_scripted_cutscene_warp(a, pa, b, pb, m):
                continue
            ra, rpa = self.resolve(a, pa)
            rb, rpb = self.resolve(b, pb)
            if (
                self._is_phantom_interior_ground_warp_endpoint(ra, rpa)
                or self._is_phantom_interior_ground_warp_endpoint(rb, rpb)
            ):
                continue
            base_warps.append((t, a, pa, b, pb))
            base_moves.append(m)
        if cur_seg != dst_seg and any(
            (
                self.resolve(a, pa)[0] == cur_seg
                and self.resolve(b, pb)[0] == dst_seg
                and self._same_door(cur_seg, cur_pos, self.resolve(a, pa)[1])
                and self._same_door(dst_seg, dst_pos, self.resolve(b, pb)[1])
            )
            or (
                self.resolve(b, pb)[0] == cur_seg
                and self.resolve(a, pa)[0] == dst_seg
                and self._same_door(cur_seg, cur_pos, self.resolve(b, pb)[1])
                and self._same_door(dst_seg, dst_pos, self.resolve(a, pa)[1])
            )
            for _, a, pa, b, pb in base_warps
        ):
            return False
        after = base_warps + [(self.step, self.segment, self.pos, segment, pos)]
        return (self.door_conflicts(after, base_moves + [move], self._same_door)
                > self.door_conflicts(base_warps, base_moves, self._same_door))

    def _normalized_tile_tag(self, tile_hash: Optional[str], tile: Any) -> str:
        if tile is None:
            return "unknown"
        cache = getattr(self, "_norm_tile_tag_cache", None)
        if cache is None:
            cache = {}
            self._norm_tile_tag_cache = cache
        key = (tile_hash, tile.tag, tile.description)
        cached = cache.get(key)
        if cached is not None:
            return cached
        norm = normalize_tabletop_tag(tile.tag, tile.description, getattr(tile, "image", None))
        cache[key] = norm
        return norm

    def _segment_refresh_sig(self, si: int) -> Tuple[Any, ...]:
        seg = self.segments[si] if 0 <= si < len(self.segments) else {}
        if not seg:
            return (0, 0, 0, 0, 0, 0, 0, None)
        visits_si = self.visits[si] if si < len(self.visits) else {}
        blocked_si = self.blocked_cells[si] if si < len(self.blocked_cells) else set()
        moves_si = self.blocked_moves[si] if si < len(self.blocked_moves) else {}
        return (
            len(seg),
            sum(c.last_seen for c in seg.values()),
            sum(1 for c in seg.values() if c.kind in (OCCUPIED, UNKNOWN)),
            sum(1 for c in seg.values() if is_door(c)),
            len(visits_si),
            sum(visits_si.values()) if visits_si else 0,
            len(blocked_si) + len(moves_si),
            self.info(si).kind,
        )

    def refresh(self, tile_lookup: Dict[str, Any]) -> int:
        self._tile_lookup = tile_lookup
        self._relabel_walked_tiles(tile_lookup)
        self._sync_guarded_refusal_targets_from_npcs()
        while len(self.blocked_cells) < len(self.segments):
            self.blocked_cells.append(set())
        while len(self.blocked_moves) < len(self.segments):
            self.blocked_moves.append({})

        prev_seg_sigs: Optional[Dict[int, Tuple[Any, ...]]] = getattr(self, "_refresh_seg_sigs", None)
        prev_known_hashes: Optional[set] = getattr(self, "_refresh_known_hashes", None)
        prev_global_sig = getattr(self, "_refresh_global_sig", None)
        current_hashes = set(tile_lookup.keys())
        new_hashes = current_hashes if prev_known_hashes is None else (current_hashes - prev_known_hashes)

        pre_global_sig = (
            len(self.walk_patterns),
            len(self.ledge_patterns),
            len(self.left_ledge_patterns),
            len(self.warps),
            len(self.merged_into),
            len(getattr(self, "defeats", ())),
        )
        cur_seg_sigs = {
            si: self._segment_refresh_sig(si)
            for si, seg in enumerate(self.segments)
            if seg
        }
        if (
            prev_seg_sigs is not None
            and not new_hashes
            and pre_global_sig == prev_global_sig
            and cur_seg_sigs == prev_seg_sigs
        ):
            return 0

        self.prune_transient_segments()
        pattern_cache: Dict[Tuple[Optional[str], ...], bool] = {}

        def _pattern_learnable(pattern: Tuple[Optional[str], ...], cell_pixels: Optional[np.ndarray] = None) -> bool:
            if not pattern or len(pattern) != 4 or None in pattern:
                return False
            is_unif_hash = len(set(pattern)) == 1
            cache_key = pattern if (not is_unif_hash or cell_pixels is None) else None
            if cache_key is not None and cache_key in pattern_cache:
                return pattern_cache[cache_key]
            tiles = [tile_lookup.get(h) for h in pattern]
            if not all(t is not None for t in tiles):
                if cache_key is not None:
                    pattern_cache[cache_key] = True
                return True
            raw_qtags = {
                q: self._normalized_tile_tag(h, t)
                for q, h, t in zip(QUARTERS, pattern, tiles)
            }
            qdescs = {q: t.description for q, t in zip(QUARTERS, tiles)}
            qtags = filter_cell_warp_quarter_tags(raw_qtags, qdescs)
            qimgs = {q: getattr(t, "image", None) for q, t in zip(QUARTERS, tiles)}
            tag_set = set(qtags.values())
            t_img = cell_pixels if cell_pixels is not None else getattr(tiles[0], "image", None)
            res = self._can_learn_walkable(
                tag_set,
                hashes=pattern,
                pixels=t_img,
                quarter_tags=qtags,
                quarter_descriptions=qdescs,
                quarter_images=qimgs,
            )
            if cache_key is not None:
                pattern_cache[cache_key] = res
            return res

        walk_patterns_before = set(self.walk_patterns)
        if self.walk_patterns and (prev_seg_sigs is None or new_hashes):
            self.walk_patterns = {
                pattern for pattern in self.walk_patterns if _pattern_learnable(pattern)
            }

        dirty_segments: set = set()
        for si, seg in enumerate(self.segments):
            if not seg:
                continue
            if (
                prev_seg_sigs is None
                or prev_seg_sigs.get(si) != cur_seg_sigs.get(si)
                or (
                    new_hashes
                    and any(
                        h in new_hashes
                        for c in seg.values()
                        for h in (c.hashes or ())
                        if h is not None
                    )
                )
            ):
                dirty_segments.add(si)

        for si in sorted(dirty_segments):
            seg = self.segments[si]
            if not seg or si >= len(self.visits) or not self.visits[si]:
                continue
            seg_blocked = self.blocked_cells[si] if si < len(self.blocked_cells) else set()
            visited_by_pattern: Dict[Tuple[Optional[str], ...], List[MapCell]] = defaultdict(list)
            for g, cnt in self.visits[si].items():
                if cnt <= 0 or g in seg_blocked:
                    continue
                c = seg.get(g)
                if (
                    c is not None
                    and c.hashes
                    and len(c.hashes) == 4
                    and None not in c.hashes
                    and c.hashes not in self.walk_patterns
                ):
                    visited_by_pattern[c.hashes].append(c)
            for pat, cells_for_pat in visited_by_pattern.items():
                if len(cells_for_pat) >= 2 and _pattern_learnable(pat, cells_for_pat[0].pixels):
                    self._learn_walkable(cells_for_pat[0])
            recolored_by_pattern: Dict[Tuple[Optional[str], ...], List[MapCell]] = defaultdict(list)
            for g, c in seg.items():
                if (
                    g in seg_blocked
                    or not c.hashes
                    or len(c.hashes) != 4
                    or None in c.hashes
                    or len(set(c.hashes)) != 1
                    or c.hashes in self.walk_patterns
                ):
                    continue
                pr = getattr(c, "prior", None)
                if not pr or len(pr) < 3:
                    continue
                pr_kind, pr_tags, pr_hashes = pr[0], pr[1], pr[2]
                if (
                    pr_hashes
                    and len(pr_hashes) == 4
                    and None not in pr_hashes
                    and pr_hashes != c.hashes
                    and (
                        pr_kind == WALKABLE
                        or pr_hashes in self.walk_patterns
                        or "ground" in (pr_tags or ())
                    )
                ):
                    recolored_by_pattern[c.hashes].append(c)
            for pat, cells_for_pat in recolored_by_pattern.items():
                if len(cells_for_pat) >= 2 and _pattern_learnable(pat, cells_for_pat[0].pixels):
                    self._learn_walkable(cells_for_pat[0])

        changed_walk_patterns = self.walk_patterns ^ walk_patterns_before
        if changed_walk_patterns or (prev_global_sig is not None and pre_global_sig != prev_global_sig):
            for si, seg in enumerate(self.segments):
                if not seg or si in dirty_segments:
                    continue
                if not changed_walk_patterns or any(c.hashes in changed_walk_patterns for c in seg.values()):
                    dirty_segments.add(si)

        changed = 0
        had_outdoor_dirty = False
        for si in sorted(dirty_segments):
            seg = self.segments[si]
            if not seg:
                continue
            seg_blocked = self.blocked_cells[si]
            if self.info(si).kind == OUTDOORS:
                had_outdoor_dirty = True
                for g in list(seg):
                    c = seg[g]
                    if (
                        c.pixels is not None
                        and int(c.pixels.min()) == int(c.pixels.max())
                        and (c.kind != WALKABLE or int(c.pixels.max()) <= BLACK_LEVEL)
                    ):
                        del seg[g]
                        seg_blocked.discard(g)
                        changed += 1
                changed += self._heal_drift_swaths(si)
                changed += self._heal_visited_ground(si)
            else:
                changed += self._heal_drift_swaths(si)
                changed += self._heal_visited_ground(si)
            quarter_tags: Dict[Cell, Dict[str, str]] = {}
            quarter_descriptions: Dict[Cell, Dict[str, Optional[str]]] = {}
            quarter_images: Dict[Cell, Dict[str, Optional[np.ndarray]]] = {}
            for g, c in seg.items():
                tiles = [tile_lookup.get(h) for h in c.hashes]
                if all(t is not None for t in tiles) or ("unknown" in c.tags and any(t is not None for t in tiles)):
                    raw_qtags = {
                        q: self._normalized_tile_tag(h, t)
                        for q, h, t in zip(QUARTERS, c.hashes, tiles)
                    }
                    quarter_descriptions[g] = {
                        q: (t.description if t is not None else None) for q, t in zip(QUARTERS, tiles)
                    }
                    quarter_tags[g] = filter_cell_warp_quarter_tags(
                        raw_qtags, quarter_descriptions[g]
                    )
                    quarter_images[g] = {
                        q: (getattr(t, "image", None) if t is not None else None) for q, t in zip(QUARTERS, tiles)
                    }
            seg_hashes_by_cell = {
                g: {q: h for q, h in zip(QUARTERS, seg[g].hashes or ())}
                for g in quarter_tags
            }
            seg_patterned_floor_cells = infer_spatial_patterned_floor_cells(
                quarter_tags, quarter_descriptions, quarter_images, seg_hashes_by_cell
            )
            warp_endpoints_in_si = {
                pt
                for _, a, pa, b, pb in self.warps
                for r_seg, pt in (self.resolve(a, pa), self.resolve(b, pb))
                if r_seg == si
            }
            for g, c in seg.items():
                if g not in quarter_tags or (c.kind == OCCUPIED and "player" in c.tags):
                    continue
                new_kind, new_tags = classify_cell_from_quarters(
                    g,
                    quarter_tags,
                    quarter_descriptions,
                    quarter_images,
                    hashes=c.hashes,
                    patterned_floor_cells=seg_patterned_floor_cells,
                    ledge_patterns=self.ledge_patterns,
                    left_ledge_patterns=self.left_ledge_patterns,
                    walk_patterns=self.walk_patterns,
                    allow_player_overhang=False,
                    allow_player_cap=False,
                )
                if (
                    new_kind == BLOCKED
                    and self.info(si).kind != OUTDOORS
                    and c.pixels is not None
                    and getattr(c.pixels, "shape", None) == (16, 16)
                    and int(c.pixels.min()) >= 160
                    and any(
                        (nb_c := seg.get((g[0] + dx, g[1]))) is not None
                        and "entrance" in (quarter_tags.get((g[0] + dx, g[1]), {}).values())
                        and nb_c.pixels is not None
                        and getattr(nb_c.pixels, "shape", None) == (16, 16)
                        and np.array_equal(c.pixels[15, :], nb_c.pixels[15, :])
                        for dx in (-1, 1)
                    )
                ):
                    new_kind = WALKABLE
                    new_tags = ("entrance", "ground") if "ground" in new_tags else ("entrance",)
                if (
                    new_kind in (BLOCKED, UNKNOWN)
                    and c.hashes
                    and len(c.hashes) == 4
                    and c.hashes[0] is not None
                    and c.hashes[0] == c.hashes[1]
                    and (
                        quarter_tags[g].get("top_left") in ("ground", "ground decoration", "special ground tile")
                        or (c.hashes[0],) * 4 in self.walk_patterns
                    )
                    and c.pixels is not None
                    and getattr(c.pixels, "shape", None) == (16, 16)
                    and np.array_equal(c.pixels[:4, :8], c.pixels[8:12, :8])
                    and np.array_equal(c.pixels[:4, 8:], c.pixels[8:12, 8:])
                ):
                    new_kind = WALKABLE
                    top_t = quarter_tags[g].get("top_left", "ground")
                    new_tags = (top_t,) if top_t in ("ground", "ground decoration", "special ground tile") else ("ground",)
                learnable = _pattern_learnable(c.hashes, c.pixels)
                if g in seg_blocked:
                    is_composite_known_ground = (
                        new_kind == WALKABLE
                        and learnable
                        and c.hashes
                        and len(c.hashes) == 4
                        and None not in c.hashes
                        and set(quarter_tags[g].values()) <= {"ground", "ground decoration"}
                        and any((h,) * 4 in self.walk_patterns for h in c.hashes)
                        and all(
                            (h,) * 4 in self.walk_patterns or quarter_tags[g].get(q) == "ground decoration"
                            for q, h in zip(QUARTERS, c.hashes)
                        )
                    )
                    if (
                        (
                            c.hashes
                            and len(c.hashes) == 4
                            and None not in c.hashes
                            and c.hashes in self.walk_patterns
                            and learnable
                        )
                        or is_composite_known_ground
                        or (new_kind == WALKABLE and self._is_uniform_walk_pattern_cell(c))
                    ):
                        seg_blocked.discard(g)
                        self._clear_blocked_moves_to(si, g)
                    elif new_kind == WALKABLE and not bool(set(new_tags) & DOOR_TAGS):
                        new_kind = BLOCKED
                if (
                    new_kind == WALKABLE
                    and (si >= len(self.visits) or self.visits[si].get(g, 0) == 0)
                    and c.hashes
                    and len(c.hashes) == 4
                    and len(set(c.hashes)) == 1
                    and c.hashes[0] is not None
                    and (
                        getattr(tile_lookup.get(c.hashes[0]), "tag", None) == "obstacle"
                        or BUILDING_WALL_INTERIOR_DESC_PATTERN.search(
                            getattr(tile_lookup.get(c.hashes[0]), "description", None) or ""
                        )
                    )
                ):
                    gx, gy = g
                    n_c = seg.get((gx, gy + 1))
                    n2_c = seg.get((gx, gy + 2))
                    s_c = seg.get((gx, gy - 1))
                    s2_c = seg.get((gx, gy - 2))
                    north_obs = (
                        n_c is not None
                        and n_c.hashes
                        and len(set(n_c.hashes)) > 1
                        and "obstacle" in quarter_tags.get((gx, gy + 1), {}).values()
                    ) or (
                        n_c is not None
                        and n_c.hashes == c.hashes
                        and n2_c is not None
                        and n2_c.hashes
                        and len(set(n2_c.hashes)) > 1
                        and "obstacle" in quarter_tags.get((gx, gy + 2), {}).values()
                    )
                    south_obs = (
                        s_c is not None
                        and s_c.hashes
                        and len(set(s_c.hashes)) > 1
                        and (
                            bool(set(quarter_tags.get((gx, gy - 1), {}).values()) & {"obstacle", "sign", "entrance"})
                            or is_door(s_c)
                        )
                    ) or (
                        s_c is not None
                        and s_c.hashes == c.hashes
                        and s2_c is not None
                        and s2_c.hashes
                        and len(set(s2_c.hashes)) > 1
                        and (
                            bool(set(quarter_tags.get((gx, gy - 2), {}).values()) & {"obstacle", "sign", "entrance"})
                            or is_door(s2_c)
                        )
                    )
                    if (
                        north_obs
                        and south_obs
                        and any(
                            (w_c := seg.get((gx + dx, gy))) is not None
                            and w_c.hashes
                            and len(w_c.hashes) == 4
                            and len(set(w_c.hashes)) > 1
                            and w_c.hashes[0] == w_c.hashes[2]
                            and w_c.hashes[1] == w_c.hashes[3]
                            and c.hashes[0] in (w_c.hashes[0], w_c.hashes[1])
                            and "obstacle" in quarter_tags.get((gx + dx, gy), {}).values()
                            for dx in range(-4, 5)
                            if dx != 0
                        )
                    ):
                        new_kind = BLOCKED
                        new_tags = ("obstacle",)
                if (
                    si < len(self.visits)
                    and self.visits[si].get(g, 0) > 0
                    and g not in seg_blocked
                    and new_kind in (BLOCKED, UNKNOWN)
                    and not is_door(c)
                    and not bool(set(new_tags) & DOOR_TAGS)
                    and (
                        learnable
                        or (new_kind == UNKNOWN and "ground" in new_tags)
                        or self._is_traversed_dark_walkway_cell(si, g, c)
                    )
                    and (
                        c.kind == WALKABLE
                        or "ground" in c.tags
                        or "ground" in new_tags
                        or self._is_traversed_dark_walkway_cell(si, g, c)
                    )
                    and not (set(new_tags) & {"sign", "interactable object", "pc", "water", "ledge", "right_ledge", "left_ledge"})
                ):
                    new_kind = WALKABLE
                    if "obstacle" in new_tags or "unknown" in new_tags:
                        new_tags = tuple(t for t in new_tags if t not in ("obstacle", "unknown")) or ("ground",)
                elif (
                    si < len(self.visits)
                    and self.visits[si].get(g, 0) > 0
                    and new_kind == BLOCKED
                    and "obstacle" in new_tags
                    and not learnable
                    and not self._is_traversed_dark_walkway_cell(si, g, c)
                ):
                    self.visits[si].pop(g, None)
                if (
                    is_door(c)
                    and not bool(set(new_tags) & DOOR_TAGS)
                    and g in warp_endpoints_in_si
                ):
                    new_kind, new_tags = c.kind, c.tags
                if (c.kind, c.tags) != (new_kind, new_tags):
                    c.kind, c.tags = new_kind, new_tags
                    changed += 1
            changed += self._heal_visited_ground(si)
        if had_outdoor_dirty:
            changed += self._heal_aliased_merged_doors()
        if dirty_segments or prev_seg_sigs is None:
            warps_before = list(self.warps)
            self._clean_warps()
            if self.warps != warps_before:
                changed += 1

        consolidate_sig = (
            tuple((si, len(seg)) for si, seg in enumerate(self.segments) if seg and si not in self.merged_into),
            tuple(self.warps),
            len(self.merged_into),
            len(getattr(self, "defeats", ())),
        )
        if getattr(self, "_consolidate_sig", None) != consolidate_sig:
            merged = self.consolidate(judge=None)
            if merged:
                changed += len(merged)
                for m_entry in merged:
                    t_si = self.resolve(m_entry["target"], (0, 0))[0]
                    if 0 <= t_si < len(self.segments) and self.segments[t_si]:
                        changed += self._heal_visited_ground(t_si)
            self._consolidate_sig = (
                tuple((si, len(seg)) for si, seg in enumerate(self.segments) if seg and si not in self.merged_into),
                tuple(self.warps),
                len(self.merged_into),
                len(getattr(self, "defeats", ())),
            )

        if self.seen_entrances is not None and (prev_seg_sigs is None or dirty_segments or changed):
            valid = {(si, g) for si, seg in enumerate(self.segments)
                     if si not in self.merged_into and self.info(si).kind in (OUTDOORS, None)
                     for g, c in seg.items() if "entrance" in c.tags}
            self.seen_entrances = {key for key in self.seen_entrances if self.resolve(*key) in valid}

        self._refresh_known_hashes = set(tile_lookup.keys())
        self._refresh_global_sig = (
            len(self.walk_patterns),
            len(self.ledge_patterns),
            len(self.left_ledge_patterns),
            len(self.warps),
            len(self.merged_into),
            len(getattr(self, "defeats", ())),
        )
        if changed or prev_seg_sigs is None:
            self.mark_explored(0)

        self._refresh_seg_sigs = {
            si: self._segment_refresh_sig(si)
            for si, seg in enumerate(self.segments)
            if seg
        }
        return changed

    @update
    def end_episode(self, episode: int,
                    judge: Optional[Callable[[int, int, Dict[str, Any]], Optional[bool]]] = None) -> int:
        self.consolidate(judge)
        self.mark_explored(episode)
        self.new_cells_by_episode[episode] = self._new_this_episode
        self._new_this_episode = 0
        places = self.place_count()
        self.new_places_by_episode[episode] = max(0, places - self._places_before) \
            if self._places_before is not None else 1
        self._places_before = places
        self._settle_exit_tries(reached_somewhere=self.new_places_by_episode[episode] > 0)
        self._episode_start_step = self.step
        return self.new_cells_by_episode[episode]

    def place_count(self) -> int:
        count = 0
        for si, seg in enumerate(self.segments):
            if not seg or self.resolve(si, (0, 0))[0] != si:
                continue
            xs = [c[0] for c in seg]
            ys = [c[1] for c in seg]
            count += 1 + len(getattr(self.info(si), "localities", None) or ())
            count += (max(xs) - min(xs) + max(ys) - min(ys)) // PLACE_SPAN
        return count

    def episodes_without_new_place(self, episodes: Iterable[int]) -> int:
        count = 0
        for ep in sorted(episodes, reverse=True):
            if self.new_places_by_episode.get(ep, 1) > 0:
                break
            count += 1
        return count

    def _settle_exit_tries(self, reached_somewhere: bool) -> None:
        from .text import classify_frontier_cells, exit_key

        if not self.current:
            return
        si = self.resolve(self.segment, (0, 0))[0]
        if self.info(si).kind != "outdoors":
            return
        walked = {pos for step, seg, pos in self.trail
                  if step >= self._episode_start_step and self.resolve(seg, (0, 0))[0] == si}
        if not walked:
            return
        approached = set()
        for cell, meta in classify_frontier_cells(self, segment=si).items():
            if meta["frontier_kind"] == "road_or_corridor_exit" and any(
                    max(abs(cell[0] - pos[0]), abs(cell[1] - pos[1])) <= EXIT_APPROACH_REACH for pos in walked):
                approached.add(exit_key(si, cell))
        for key in approached:
            if reached_somewhere:
                self.exit_tries.pop(key, None)
            else:
                self.exit_tries[key] = self.exit_tries.get(key, 0) + 1

    def _door_at(self, segment: int, pos: Cell) -> Cell:
        seg = self.segments[segment] if 0 <= segment < len(self.segments) else {}
        if not seg:
            return pos
        near = [(max(abs(ox), abs(oy)), abs(ox) + abs(oy), g) for ox, oy in NEIGHBOURS_8 + ((0, 0),)
                for g in [(pos[0] + ox, pos[1] + oy)] if g in seg and is_door(seg[g])]
        if near:
            return min(near)[2]
        for radius in range(2, DOOR_SNAP_REACH + 1):
            cand = [
                (max(abs(ox), abs(oy)), abs(ox) + abs(oy), (pos[0] + ox, pos[1] + oy))
                for ox in range(-radius, radius + 1)
                for oy in range(-radius, radius + 1)
                if (pos[0] + ox, pos[1] + oy) in seg
                and is_door(seg[(pos[0] + ox, pos[1] + oy)])
                and not self._blocked_barrier_between(seg, pos, (pos[0] + ox, pos[1] + oy))
            ]
            if not cand:
                continue
            doors_in_range = {g for _, _, g in cand}
            seed = min(cand)[2]
            comp, stack = set(), [seed]
            while stack:
                h = stack.pop()
                if h in comp:
                    continue
                comp.add(h)
                for ox, oy in NEIGHBOURS_8:
                    nb = (h[0] + ox, h[1] + oy)
                    if nb in seg and is_door(seg[nb]) and nb not in comp:
                        stack.append(nb)
            return seed if doors_in_range <= comp else pos
        return pos

    def door_labels(self) -> Dict[Tuple[int, Cell], int]:
        cache_key = (
            getattr(self, "step", 0),
            len(getattr(self, "warps", ())),
            len(getattr(self, "warp_moves", ())),
            len(getattr(self, "trail", ())),
            len(getattr(self, "merged_into", {})),
            self.n_cells,
            id(getattr(self, "warps", None)),
            id(getattr(self, "trail", None)),
            id(getattr(self, "_seg_index_cache", None)),
        )
        if getattr(self, "_door_labels_cache_key", None) == cache_key:
            return dict(self._door_labels_cache_val)
        labels: Dict[Tuple[int, Cell], int] = {}
        for idx, (_, a, pa, b, pb) in enumerate(self.warps):
            m = self.warp_moves[idx] if idx < len(self.warp_moves) else None
            if self._is_scripted_cutscene_warp(a, pa, b, pb, m):
                continue
            ra, rpa = self.resolve(a, pa)
            rb, rpb = self.resolve(b, pb)
            if ra == rb:
                continue
            da, db = self._door_at(ra, rpa), self._door_at(rb, rpb)
            seg_a = self.segments[ra] if 0 <= ra < len(self.segments) else {}
            seg_b = self.segments[rb] if 0 <= rb < len(self.segments) else {}
            if (
                self._is_phantom_interior_ground_warp_endpoint(ra, rpa)
                or self._is_phantom_interior_ground_warp_endpoint(rb, rpb)
            ):
                continue
            if da == rpa and da in seg_a and not is_door(seg_a[da]):
                same_a = [
                    p for (s, p), dst in labels.items()
                    if s == ra and dst == rb and p in seg_a and is_door(seg_a[p])
                    and max(abs(p[0] - da[0]), abs(p[1] - da[1])) <= DOOR_SNAP_REACH
                    and not self._blocked_barrier_between(seg_a, da, p)
                ]
                if len(same_a) == 1:
                    da = same_a[0]
            if db == rpb and db in seg_b and not is_door(seg_b[db]):
                same_b = [
                    p for (s, p), dst in labels.items()
                    if s == rb and dst == ra and p in seg_b and is_door(seg_b[p])
                    and max(abs(p[0] - db[0]), abs(p[1] - db[1])) <= DOOR_SNAP_REACH
                    and not self._blocked_barrier_between(seg_b, db, p)
                ]
                if len(same_b) == 1:
                    db = same_b[0]
            if (
                labels.get((ra, da)) not in (None, rb)
                and m in DIRECTIONS
                and self.is_indoor_building_segment(ra)
            ):
                dx_m, dy_m = DIRECTIONS[m]
                door_cells_a = [g for g, c in seg_a.items() if is_door(c)]
                comp_da, stack_da = set(), [da]
                while stack_da:
                    h = stack_da.pop()
                    if h in comp_da:
                        continue
                    comp_da.add(h)
                    for ox, oy in NEIGHBOURS_8:
                        nb = (h[0] + ox, h[1] + oy)
                        if nb in seg_a and is_door(seg_a[nb]) and nb not in comp_da:
                            stack_da.append(nb)
                other_doors_a = [
                    g for g in door_cells_a
                    if g not in comp_da
                    and ((g[0] - da[0]) * dx_m + (g[1] - da[1]) * dy_m) > 0
                    and labels.get((ra, g)) in (None, rb)
                ]
                if other_doors_a:
                    da = min(other_doors_a, key=lambda g: (abs(g[0] - rpa[0]) + abs(g[1] - rpa[1]), g))
            labels[(ra, da)] = rb
            if not self._is_phantom_interior_ground_warp_endpoint(rb, db):
                labels[(rb, db)] = ra
        for i in range(len(self.trail) - 1):
            _, s1, p1 = self.trail[i]
            _, s2, p2 = self.trail[i + 1]
            rs1, rp1 = self.resolve(s1, p1)
            rs2, rp2 = self.resolve(s2, p2)
            if rs1 == rs2 and self.info(rs1).kind != OUTDOORS and abs(rp1[0] - rp2[0]) + abs(rp1[1] - rp2[1]) > MAX_STEP_FILL:
                seg = self.segments[rs1] if 0 <= rs1 < len(self.segments) else {}
                d1, d2 = self._door_at(rs1, rp1), self._door_at(rs1, rp2)
                if d1 != d2 and d1 in seg and d2 in seg and is_door(seg[d1]) and is_door(seg[d2]):
                    labels.setdefault((rs1, d1), rs1)
                    labels.setdefault((rs1, d2), rs1)
        self._door_labels_cache_key = cache_key
        self._door_labels_cache_val = labels
        return dict(labels)

    def area_label(self, segment: int, pos: Optional[Cell] = None) -> str:
        r_seg = self.resolve(segment, (0, 0))[0]
        info = self.info(r_seg)
        if info.kind == OUTDOORS and self.has_multiple_outdoor_localities(r_seg):
            loc = self.resolve_outdoor_locality(segment, pos)
            if loc is not None and loc.get("name"):
                return loc["name"]
        name = info.name
        return name if name else f"area #{segment} (not named yet)"

    def recessed_south_wall_doorways(self, segment: Optional[int] = None) -> List[Cell]:
        si = self.segment if segment is None else segment
        if not (0 <= si < len(self.segments)):
            return []
        seg = self.segments[si]
        kind = self.info(si).kind
        if not seg or kind == OUTDOORS:
            return []
        cache = getattr(self, "_recessed_south_door_cache", None)
        if cache is None:
            cache = {}
            self._recessed_south_door_cache = cache
        cache_key = (self._segment_index(si)[5], kind)
        cached = cache.get(si)
        if cached is not None and cached[0] == cache_key:
            return list(cached[1])
        out: List[Cell] = []
        for (x, y), c in seg.items():
            if c.kind != WALKABLE or is_door(c):
                continue
            if not (c.hashes and len(c.hashes) == 4 and None not in c.hashes):
                continue
            if not (c.hashes[0] == c.hashes[1] and c.hashes[2] == c.hashes[3] and c.hashes[0] != c.hashes[2]):
                continue
            cn = seg.get((x, y + 1))
            cs = seg.get((x, y - 1))
            cw = seg.get((x - 1, y))
            ce = seg.get((x + 1, y))
            if cn is None or cn.kind != WALKABLE or cs is None or cs.kind != BLOCKED:
                continue
            w_wall = (
                cw is not None
                and cw.kind == BLOCKED
                and not is_door(cw)
                and cw.pixels is not None
                and int(cw.pixels.min()) != int(cw.pixels.max())
            )
            e_wall = (
                ce is not None
                and ce.kind == BLOCKED
                and not is_door(ce)
                and ce.pixels is not None
                and int(ce.pixels.min()) != int(ce.pixels.max())
            )
            if not (w_wall and e_wall):
                continue
            cnw = seg.get((x - 1, y + 1))
            cne = seg.get((x + 1, y + 1))
            if not ((cnw is not None and cnw.kind == WALKABLE) or (cne is not None and cne.kind == WALKABLE)):
                continue
            out.append((x, y))
        res = sorted(out)
        cache[si] = (cache_key, res)
        return list(res)

    def side_gatehouse_doorways(self, segment: Optional[int] = None) -> List[Dict[str, Any]]:
        si = self.segment if segment is None else segment
        if not (0 <= si < len(self.segments)):
            return []
        seg = self.segments[si]
        kind = self.info(si).kind
        if not seg or kind != OUTDOORS:
            return []
        blocked_targets = set(self.blocked_cells[si]) if si < len(self.blocked_cells) else set()
        seg_moves = self.segment_blocked_moves(si)
        cache = getattr(self, "_side_gatehouse_cache", None)
        if cache is None:
            cache = {}
            self._side_gatehouse_cache = cache
        cache_key = (
            self._segment_index(si)[5],
            kind,
            len(blocked_targets),
            len(seg_moves),
            sum(len(v) for v in seg_moves.values()),
        )
        cached = cache.get(si)
        if cached is not None and cached[0] == cache_key:
            return [dict(d, road_cells=list(d["road_cells"]), wall_cells=list(d["wall_cells"])) for d in cached[1]]
        doorways: List[Dict[str, Any]] = []
        seen_road: set = set()

        def _is_barrier(cell: Cell) -> bool:
            c = seg.get(cell)
            return c is not None and c.kind == BLOCKED and not is_door(c)

        def _is_horiz_symmetric_barrier(cell: Cell) -> bool:
            c = seg.get(cell)
            if c is None or c.kind != BLOCKED or is_door(c):
                return False
            bh = c.hashes
            return bool(bh and len(bh) == 4 and bh[0] == bh[1] and bh[2] == bh[3])

        wall_set = {
            g
            for g, c in seg.items()
            if c.kind == BLOCKED and "obstacle" in c.tags and set(c.tags) <= {"obstacle", "ground"}
        }
        sorted_walls = sorted(wall_set)
        walk_set = {
            g
            for g, c in seg.items()
            if c.kind == WALKABLE and not is_door(c) and g not in blocked_targets
        }
        sorted_walks = sorted(walk_set)

        for x0, y0 in sorted_walls:
            if (x0, y0 + 1) not in wall_set or (x0 + 1, y0) not in wall_set:
                continue
            block = [(x0 + dx, y0 + dy) for dx in range(4) for dy in range(4)]
            if not all(b in wall_set for b in block):
                continue
            if any(len(seg[b].hashes) != 4 or None in seg[b].hashes or len(set(seg[b].hashes)) == 1 for b in block):
                continue
            if not all(seg[(x0 + 1, y0 + dy)].hashes == seg[(x0 + 2, y0 + dy)].hashes for dy in (0, 2, 3)):
                continue
            if len({seg[(x0 + 1, y0 + dy)].hashes for dy in range(4)}) != 4:
                continue
            if any(seg[(x0, y0 + dy)].hashes == seg[(x0 + 1, y0 + dy)].hashes for dy in range(4)):
                continue
            if any(seg[(x0 + 3, y0 + dy)].hashes == seg[(x0 + 1, y0 + dy)].hashes for dy in range(4)):
                continue
            if not (
                _is_barrier((x0 + 1, y0 - 1))
                and _is_barrier((x0 + 2, y0 - 1))
                and _is_barrier((x0 + 1, y0 + 4))
                and _is_barrier((x0 + 2, y0 + 4))
            ):
                continue
            for wall_x, road_x, step_dir in ((x0 + 3, x0 + 4, "left"), (x0, x0 - 1, "right")):
                road_cells = [(road_x, y0), (road_x, y0 + 1)]
                wall_cells = [(wall_x, y0), (wall_x, y0 + 1)]
                if not all(rc in walk_set for rc in road_cells):
                    continue
                if not (_is_barrier((road_x, y0 - 1)) and _is_barrier((road_x, y0 + 2))):
                    continue
                if all(step_dir in seg_moves.get(rc, ()) for rc in road_cells):
                    continue
                seen_road.add(tuple(road_cells))
                doorways.append({
                    "road_cells": road_cells,
                    "wall_cells": wall_cells,
                    "direction": step_dir,
                })
        for wx, y0 in sorted_walls:
            if (wx, y0 + 1) not in wall_set or (wx, y0 + 2) not in wall_set or (wx, y0 + 3) not in wall_set:
                continue
            col = [(wx, y0 + dy) for dy in range(4)]
            if any(len(seg[b].hashes) != 4 or None in seg[b].hashes or len(set(seg[b].hashes)) == 1 for b in col):
                continue
            h0, h1, h2, h3 = [seg[(wx, y0 + dy)].hashes for dy in range(4)]
            if len({h0, h1, h2, h3}) != 4 or h3[2:4] != h2[0:2]:
                continue
            for side, road_x, inner_step, step_dir in (("right_wall", wx + 1, -1, "left"), ("left_wall", wx - 1, 1, "right")):
                road_cells = [(road_x, y0), (road_x, y0 + 1)]
                if tuple(road_cells) in seen_road:
                    continue
                wall_cells = [(wx, y0), (wx, y0 + 1)]
                if not all(rc in walk_set for rc in road_cells):
                    continue
                if all(step_dir in seg_moves.get(rc, ()) for rc in road_cells):
                    continue
                used_h0_door = False
                if side == "right_wall":
                    if h0[0] == h1[0] and h0[1] == h1[1] == h1[3] and h0[0] != h0[1] and h1[2] != h1[0]:
                        pass
                    elif (
                        h0[0] == h1[0] == h1[2]
                        and h0[1] == h1[1] == h1[3]
                        and h0[0] != h0[1]
                        and h0[2] != h0[0]
                        and h0[3] != h0[1]
                    ):
                        used_h0_door = True
                    else:
                        continue
                else:
                    if h0[1] == h1[1] and h0[0] == h1[0] == h1[2] and h0[0] != h0[1] and h1[3] != h1[1]:
                        pass
                    elif (
                        h0[0] == h1[0] == h1[2]
                        and h0[1] == h1[1] == h1[3]
                        and h0[0] != h0[1]
                        and h0[2] != h0[0]
                        and h0[3] != h0[1]
                    ):
                        used_h0_door = True
                    else:
                        continue
                if used_h0_door and not (
                    _is_barrier((road_x, y0 - 1))
                    and _is_barrier((road_x, y0 + 2))
                    and (_is_horiz_symmetric_barrier((road_x, y0 - 1)) or _is_horiz_symmetric_barrier((road_x, y0 + 2)))
                ):
                    continue
                inner_block = [(wx + inner_step * k, y0 + dy) for k in range(1, 4) for dy in range(4)]
                if not any(b in seg for b in inner_block):
                    continue
                if not used_h0_door and all(b in seg for b in inner_block):
                    continue
                if any(
                    b in seg
                    and (
                        (not used_h0_door and is_door(seg[b]))
                        or (
                            b not in wall_set
                            and not (used_h0_door and b[1] == y0 and is_door(seg[b]))
                            and not (
                                used_h0_door
                                and b[1] == y0 + 1
                                and seg[b].hashes
                                and len(set(seg[b].hashes)) == 1
                            )
                        )
                    )
                    for b in inner_block
                ):
                    continue
                seen_road.add(tuple(road_cells))
                doorways.append({
                    "road_cells": road_cells,
                    "wall_cells": wall_cells,
                    "direction": step_dir,
                })
        for wx, y0 in sorted_walls:
            if (wx, y0 + 1) not in wall_set:
                continue
            c0 = seg[(wx, y0)]
            c1 = seg[(wx, y0 + 1)]
            h0 = c0.hashes
            h1 = c1.hashes
            if (
                not h0
                or not h1
                or len(h0) != 4
                or len(h1) != 4
                or None in h0
                or None in h1
                or len(set(h0)) == 1
                or len(set(h1)) == 1
                or h0 == h1
            ):
                continue
            for side, road_x, inner_step, step_dir in (("right_wall", wx + 1, -1, "left"), ("left_wall", wx - 1, 1, "right")):
                road_cells = [(road_x, y0), (road_x, y0 + 1)]
                if tuple(road_cells) in seen_road:
                    continue
                wall_cells = [(wx, y0), (wx, y0 + 1)]
                if not all(rc in walk_set for rc in road_cells):
                    continue
                if all(step_dir in seg_moves.get(rc, ()) for rc in road_cells):
                    continue
                if side == "right_wall":
                    wall_match = (
                        h0[0] == h1[0] and h0[1] == h1[1] == h1[3] and h0[0] != h0[1] and h1[2] != h1[0]
                    ) or (
                        h0[0] == h1[0] == h1[2]
                        and h0[1] == h1[1] == h1[3]
                        and h0[0] != h0[1]
                        and h0[2] != h0[0]
                        and h0[3] != h0[1]
                    )
                else:
                    wall_match = (
                        h0[1] == h1[1] and h0[0] == h1[0] == h1[2] and h0[0] != h0[1] and h1[3] != h1[1]
                    ) or (
                        h0[0] == h1[0] == h1[2]
                        and h0[1] == h1[1] == h1[3]
                        and h0[0] != h0[1]
                        and h0[2] != h0[0]
                        and h0[3] != h0[1]
                    )
                if not wall_match:
                    continue
                rc0 = seg[road_cells[0]]
                rc1 = seg[road_cells[1]]
                if not (
                    rc0.hashes
                    and rc0.hashes == rc1.hashes
                    and len(rc0.hashes) == 4
                    and None not in rc0.hashes
                    and len(set(rc0.hashes)) == 1
                ):
                    continue
                south_road = seg.get((road_x, y0 - 1))
                north_road = seg.get((road_x, y0 + 2))
                out0 = seg.get((road_x - inner_step, y0))
                out1 = seg.get((road_x - inner_step, y0 + 1))
                if not (
                    south_road is not None
                    and south_road.hashes != rc0.hashes
                    and north_road is not None
                    and north_road.hashes != rc0.hashes
                    and out0 is not None
                    and out0.kind == WALKABLE
                    and out0.hashes != rc0.hashes
                    and out1 is not None
                    and out1.kind == WALKABLE
                    and out1.hashes != rc0.hashes
                ):
                    continue
                seen_road.add(tuple(road_cells))
                doorways.append({
                    "road_cells": road_cells,
                    "wall_cells": wall_cells,
                    "direction": step_dir,
                })
        for x0, ry in sorted_walks:
            if (x0 + 1, ry) not in walk_set:
                continue
            road_cells = [(x0, ry), (x0 + 1, ry)]
            if tuple(road_cells) in seen_road:
                continue
            wall_cells = [(x0, ry - 1), (x0 + 1, ry - 1)]
            if all("down" in seg_moves.get(rc, ()) for rc in road_cells):
                continue
            rc0 = seg[road_cells[0]]
            rc1 = seg[road_cells[1]]
            if not (
                rc0.hashes
                and rc0.hashes == rc1.hashes
                and len(rc0.hashes) == 4
                and None not in rc0.hashes
                and len(set(rc0.hashes)) == 1
            ):
                continue
            w_adj = seg.get((x0 - 1, ry))
            e_adj = seg.get((x0 + 2, ry))
            if (w_adj is not None and w_adj.hashes == rc0.hashes) or (e_adj is not None and e_adj.hashes == rc0.hashes):
                continue
            n0 = seg.get((x0, ry + 1))
            n1 = seg.get((x0 + 1, ry + 1))
            if not (
                n0 is not None
                and n0.kind == WALKABLE
                and n0.hashes != rc0.hashes
                and n1 is not None
                and n1.kind == WALKABLE
                and n1.hashes != rc0.hashes
            ):
                continue
            s_row1 = [(x, ry - 1) for x in (x0 - 1, x0, x0 + 1, x0 + 2)]
            s_row2 = [(x, ry - 2) for x in (x0 - 1, x0, x0 + 1, x0 + 2)]
            if not (
                all(b in wall_set and "ground" not in seg[b].tags for b in s_row1)
                and all(b in wall_set and "ground" not in seg[b].tags for b in s_row2)
            ):
                continue
            if not all(
                seg[(x, ry - 1)].hashes
                and seg[(x, ry - 2)].hashes
                and len(seg[(x, ry - 1)].hashes) == 4
                and len(seg[(x, ry - 2)].hashes) == 4
                and len(set(seg[(x, ry - 1)].hashes)) > 1
                and seg[(x, ry - 1)].hashes[2:4] == seg[(x, ry - 2)].hashes[0:2]
                for x in (x0, x0 + 1)
            ):
                continue
            seen_road.add(tuple(road_cells))
            doorways.append({
                "road_cells": road_cells,
                "wall_cells": wall_cells,
                "direction": "down",
            })
        cache[si] = (cache_key, doorways)
        return [dict(d, road_cells=list(d["road_cells"]), wall_cells=list(d["wall_cells"])) for d in doorways]

    def side_gatehouse_step_direction(self, cell: Cell, segment: Optional[int] = None) -> Optional[str]:
        si = self.segment if segment is None else segment
        for dw in self.side_gatehouse_doorways(si):
            if cell in dw["road_cells"] or cell in dw["wall_cells"]:
                return dw["direction"]
        return None

    def door_list(self, segment: Optional[int] = None) -> List[Dict[str, Any]]:
        si = self.segment if segment is None else segment
        if not (0 <= si < len(self.segments)):
            return []
        seg = self.segments[si]
        if not seg:
            return []
        all_labels = self.door_labels()
        kind = self.info(si).kind
        visits_si = self.visits[si] if 0 <= si < len(self.visits) else {}
        blocked_len = len(self.blocked_cells[si]) if si < len(self.blocked_cells) else 0
        moves_len = len(self.blocked_moves[si]) if si < len(self.blocked_moves) else 0
        cache = getattr(self, "_door_list_cache", None)
        if cache is None:
            cache = {}
            self._door_list_cache = cache
        cache_key = (
            self._segment_index(si)[5],
            kind,
            len(visits_si),
            visits_si.get((0, 0), 0) > 0,
            blocked_len,
            moves_len,
            getattr(self, "_door_labels_cache_key", None),
        )
        cached = cache.get(si)
        if cached is not None and cached[0] == cache_key:
            return [dict(d, cells=list(d["cells"])) for d in cached[1]]
        labels = {p: b for (s, p), b in all_labels.items() if s == si}
        order = {key: i for i, key in enumerate(labels)}
        side_door_cells: set = set()
        for dw in self.side_gatehouse_doorways(si):
            if not any(rc in labels or wc in labels for rc in dw["road_cells"] for wc in dw["wall_cells"]):
                side_door_cells.update(dw["road_cells"])
        cells = {g for g, c in seg.items() if is_door(c)} | set(labels) | side_door_cells
        if kind != OUTDOORS:
            for r_door in self.recessed_south_wall_doorways(si):
                if visits_si.get(r_door, 0) == 0 or r_door in labels:
                    cells.add(r_door)
            c0 = seg.get((0, 0))
            if (
                c0 is not None
                and c0.kind != BLOCKED
                and (visits_si.get((0, 0), 0) > 0 or "player" in (c0.tags or ()) or "entrance" in (c0.tags or ()))
                and (0, -1) not in cells
            ):
                for adj_mat in ((1, 0), (-1, 0)):
                    if adj_mat in cells:
                        ca = seg.get(adj_mat)
                        if ca is not None and ("entrance" in (ca.tags or ()) or adj_mat in labels):
                            cells.add((0, 0))
                            break
            if (
                c0 is not None
                and c0.kind != BLOCKED
                and (visits_si.get((0, 0), 0) > 0 or "player" in (c0.tags or ()) or "entrance" in (c0.tags or ()))
                and (-1, 0) not in cells
                and (1, 0) not in cells
            ):
                for adj_vmat in ((0, 1), (0, -1)):
                    if adj_vmat in cells:
                        ca = seg.get(adj_vmat)
                        beyond_vmat = seg.get((0, 2 * adj_vmat[1]))
                        if (
                            ca is not None
                            and "entrance" in (ca.tags or ())
                            and (beyond_vmat is None or beyond_vmat.kind != BLOCKED)
                            and (
                                (seg.get((-1, 0)) is not None and seg[(-1, 0)].kind == BLOCKED and seg.get((-1, adj_vmat[1])) is not None and seg[(-1, adj_vmat[1])].kind == BLOCKED)
                                or (seg.get((1, 0)) is not None and seg[(1, 0)].kind == BLOCKED and seg.get((1, adj_vmat[1])) is not None and seg[(1, adj_vmat[1])].kind == BLOCKED)
                            )
                        ):
                            cells.add((0, 0))
                            break
            for (mx, my) in list(cells):
                cm = seg.get((mx, my))
                if cm is None or "entrance" not in (cm.tags or ()):
                    continue
                for nbx in (mx - 1, mx + 1):
                    nb = (nbx, my)
                    if nb in cells:
                        continue
                    cnb = seg.get(nb)
                    if (
                        cnb is not None
                        and "entrance" in (cnb.tags or ())
                        and getattr(cm, "pixels", None) is not None
                        and getattr(cnb, "pixels", None) is not None
                        and cm.pixels.shape == (16, 16)
                        and cnb.pixels.shape == (16, 16)
                        and np.array_equal(cm.pixels[15, :], cnb.pixels[15, :])
                        and int(cnb.pixels.min()) >= 160
                    ):
                        cells.add(nb)
        out, seen = [], set()
        for g in sorted(cells):
            if g in seen:
                continue
            group, stack = [], [g]
            while stack:
                h = stack.pop()
                if h in seen or h not in cells:
                    continue
                seen.add(h)
                group.append(h)
                stack += [(h[0] + ox, h[1] + oy) for ox, oy in NEIGHBOURS_8]
            known = sorted((order[h], labels[h]) for h in group if h in labels)
            out.append({"cells": sorted(group), "leads_to": known[-1][1] if known else None})
        cache[si] = (cache_key, out)
        return [dict(d, cells=list(d["cells"])) for d in out]

    def resolve(self, segment: int, pos: Cell) -> Tuple[int, Cell]:
        while segment in self.merged_into:
            segment, (dx, dy) = self.merged_into[segment]
            pos = (pos[0] + dx, pos[1] + dy)
        return segment, pos

    def diff(self, old: "GlobalMap") -> Dict[str, Any]:
        known: Dict[Tuple[int, Cell], MapCell] = {}
        for si, seg in enumerate(old.segments):
            for g, c in seg.items():
                known[self.resolve(si, g)] = c
        new_cells: Dict[int, List[Cell]] = defaultdict(list)
        reclassified: Dict[int, List[Cell]] = defaultdict(list)
        for si, seg in enumerate(self.segments):
            for g, c in seg.items():
                before = known.get((si, g))
                if before is None:
                    new_cells[si].append(g)
                elif before.kind == UNKNOWN and c.kind != UNKNOWN:
                    reclassified[si].append(g)
        return {
            "cells": self.n_cells - old.n_cells,
            "segments": len(self.segments) - len(old.segments),
            "new_cells": dict(new_cells),
            "reclassified": dict(reclassified),
            "opened": list(range(len(old.segments), len(self.segments))),
            "merged": {s: m for s, m in self.merged_into.items() if s not in old.merged_into},
            "steps": self.step - old.step,
            "position": ((old.segment, old.pos), (self.segment, self.pos)),
            "exploring": (old.exploring_until, self.exploring_until),
            "stats": {k: self.stats[k] - old.stats[k] for k in set(self.stats) | set(old.stats)
                      if self.stats[k] != old.stats[k]},
            "doors": self._new_doors(old),
        }

    def record_defeat(self, place: Optional[Tuple[int, Cell]] = None) -> None:
        if place is None:
            place = self.battle_place if self.battle_place is not None else (self.segment, self.pos)
        seg, pos = self.resolve(place[0], place[1])
        cur_place = self.resolve(self.segment, self.pos) if self.pos is not None else (seg, pos)
        if self.defeats:
            last = self.defeats[-1]
            last_seg, last_pos = self.resolve(last["segment"], last["pos"])
            last_step = int(last.get("step", 0))
            if (last_seg, last_pos) == (seg, pos):
                if last_step >= max(1, self.battle_start_step):
                    return
                if int(getattr(self, "last_defeat_battle_start_step", 0)) > 0 and self.battle_start_step <= last_step + 2:
                    return
                if not self.in_battle and cur_place != (seg, pos) and any(
                    t > last_step and self.resolve(s, p) == cur_place
                    for t, s, p in self.trail
                ):
                    return
        if self.battle_start_step > 0 and self.warps:
            kept_warps: List[Tuple[int, int, Cell, int, Cell]] = []
            kept_moves: List[Optional[str]] = []
            for w, m in zip(self.warps, self.warp_moves):
                t, a, pa, b, pb = w
                ra, rpa = self.resolve(a, pa)
                if t >= self.battle_start_step and (ra, rpa) == (seg, pos):
                    continue
                kept_warps.append(w)
                kept_moves.append(m)
            self.warps, self.warp_moves = kept_warps, kept_moves
        self.last_defeat_battle_start_step = max(1, int(getattr(self, "battle_start_step", 0)), self.step)
        self.defeats.append({"step": self.step, "segment": seg, "pos": pos})
        self.stats["defeats"] += 1
        already_relocalised_after_wipe = bool(
            not self.in_battle
            and cur_place != (seg, pos)
            and self.trail
            and self.trail[-1][0] >= max(1, self.battle_start_step)
            and self.resolve(self.trail[-1][1], self.trail[-1][2]) == cur_place
        )
        if not already_relocalised_after_wipe:
            self.faded = True
        self.fade_direction = None
        self.battle_place = None
        self.pending = None

    def defeat_route(self, defeat: Dict[str, Any]) -> str:
        from .routes import plan_route, render_plan
        segment, pos = self.resolve(defeat["segment"], defeat["pos"])
        where = f"{self.area_label(segment, pos)}, at {pos} on that area's map"
        if segment == self.segment:
            dx, dy = pos[0] - self.pos[0], pos[1] - self.pos[1]
            return f"{where}: you are in that area now; it is at ({dx}, {dy}) from you (x = steps right, y = steps up)."
        return f"{where}.\n" + render_plan(self, [segment], plan_route(self, [segment]))

    def entrances(self) -> set:
        return {(si, g) for si, seg in enumerate(self.segments)
                if si not in self.merged_into and self.info(si).kind == OUTDOORS
                for g, c in seg.items() if "entrance" in c.tags}

    def new_entrances(self, seen_towns: Sequence[str] = ()) -> int:
        if self.seen_entrances is None or not self.segments:
            return 0
        si = self.resolve(self.segment, (0, 0))[0]
        info = self.info(si)
        if info.kind != OUTDOORS:
            return 0
        seg_may_have_unseen = self._segment_may_have_unseen_town(info.name, seen_towns)
        known_town_names = {t.strip().casefold() for t in seen_towns if t and t.strip()}
        known_anchors = [
            anc
            for loc in self.outdoor_localities(si)
            if loc["name"].strip().casefold() in known_town_names
            for anc in loc.get("anchors", ())
        ]
        if not seg_may_have_unseen and not known_anchors:
            return 0
        doors = self.door_list(si)
        if len(doors) < 2:
            return 0
        seen_here = {pos for seg_id, pos in (self.resolve(*key) for key in self.seen_entrances) if seg_id == si}
        new_groups = 0
        for door in doors:
            if door["leads_to"] is not None:
                continue
            cells = [c for c in door["cells"] if c in self.segments[si] and "entrance" in self.segments[si][c].tags]
            if not cells:
                continue
            if any(max(abs(c[0] - s[0]), abs(c[1] - s[1])) <= 1 for c in cells for s in seen_here):
                continue
            if not seg_may_have_unseen and any(
                abs(c[0] - ax) + abs(c[1] - ay) <= 28 for c in cells for ax, ay in known_anchors
            ):
                continue
            new_groups += 1
        return new_groups

    @staticmethod
    def _segment_may_have_unseen_town(name: Optional[str], seen_towns: Sequence[str]) -> bool:
        if not name or not name.strip():
            return True
        known = {t.strip().lower() for t in seen_towns if t and t.strip()}
        if not known:
            return True
        name_l = name.strip().lower()
        if name_l in known:
            return False
        parts = [p.strip() for chunk in name.split(",") for p in chunk.split("&") if p.strip()]
        has_known = any(any(k in p.lower() for k in known) for p in parts)
        if not has_known:
            return True
        town_words = ("town", "city", "village", "island", "plateau", "hamlet", "port")
        unknown_town_parts = [
            p for p in parts
            if not any(k in p.lower() for k in known)
            and any(w in p.lower() for w in town_words)
        ]
        return bool(unknown_town_parts)

    def mark_entrances_seen(self) -> None:
        seen = {self.resolve(*key) for key in (self.seen_entrances or set())}
        valid_segments = {si for si in range(len(self.segments)) if si not in self.merged_into}
        self.seen_entrances = {key for key in seen if key[0] in valid_segments} | self.entrances()

    def _new_doors(self, old: "GlobalMap") -> Dict[Tuple[int, Cell], int]:
        before = {self.resolve(*key): self.resolve(b, (0, 0))[0] for key, b in old.door_labels().items()}
        return {k: b for k, b in self.door_labels().items() if before.get(k) != b}

    @property
    def current(self) -> Dict[Cell, MapCell]:
        return self.segments[self.segment]

    @property
    def n_cells(self) -> int:
        return sum(len(s) for s in self.segments)

    @property
    def n_areas(self) -> int:
        return sum(1 for s in self.segments if s)

    def episodes_without_new_cells(self, episodes: Iterable[int]) -> int:
        count = 0
        for ep in sorted(episodes, reverse=True):
            if self.new_cells_by_episode.get(ep, 0) > 0:
                break
            count += 1
        return count

    def _reachability_cache_key(self, si: int) -> Tuple[Any, ...]:
        visits_si = self.visits[si] if 0 <= si < len(self.visits) else {}
        blocked_si = self.blocked_cells[si] if si < len(self.blocked_cells) else set()
        moves_si = self.blocked_moves[si] if si < len(self.blocked_moves) else {}
        guarded = getattr(self, "guarded_refusal_targets", None) or {}
        npcs = getattr(self, "_npcs", None)
        return (
            self._segment_index(si)[5],
            self.info(si).kind,
            len(visits_si),
            sum(visits_si.values()),
            self.segment == si,
            self.pos if self.segment == si else None,
            len(self.warps),
            len(self.merged_into),
            len(blocked_si),
            len(moves_si),
            sum(len(v) for v in moves_si.values()),
            len(guarded),
            sum(len(v) for v in guarded.values()),
            getattr(npcs, "_episode", 0) if npcs is not None else 0,
            len(getattr(npcs, "conversations", {})) if npcs is not None else 0,
            len(getattr(npcs, "npcs", {})) if npcs is not None else 0,
        )

    def reachable_cells(self, segment: Optional[int] = None) -> set:
        from collections import deque
        from .routes import blocked_target_cells, walked_squares

        si = self.segment if segment is None else segment
        seg = self.segments[si] if 0 <= si < len(self.segments) else {}
        if not seg:
            return set()
        cache = getattr(self, "_reachable_cells_cache", None)
        if cache is None:
            cache = {}
            self._reachable_cells_cache = cache
        cache_key = self._reachability_cache_key(si)
        cached = cache.get(si)
        if cached is not None and cached[0] == cache_key:
            return set(cached[1])
        if self.is_entrance_ejected_segment(si):
            visits_si = self.visits[si] if 0 <= si < len(self.visits) else {}
            res = {g for g, v in visits_si.items() if v > 0 and g in seg} or ({(0, 0)} if (0, 0) in seg else set())
            cache[si] = (cache_key, res)
            return set(res)
        seg_moves = self.segment_blocked_moves(si)
        blocked_targets = blocked_target_cells(self, si, seg_moves)
        if self.segment == si and self.pos is not None:
            blocked_targets.discard(self.pos)
        seeds = set(walked_squares(self, si)) - blocked_targets
        if self.segment == si and self.pos in seg:
            seeds.add(self.pos)
        if not seeds:
            res = {g for g, c in seg.items() if c.kind == WALKABLE and g not in blocked_targets}
            cache[si] = (cache_key, res)
            return set(res)
        visited = set(seeds)
        queue = deque(seeds)
        while queue:
            cell = queue.popleft()
            cell_blocked_dirs = seg_moves.get(cell, ())
            for direction, (dx, dy) in DIRECTIONS.items():
                if direction in cell_blocked_dirs:
                    continue
                nxt = (cell[0] + dx, cell[1] + dy)
                if nxt in blocked_targets:
                    continue
                c = seg.get(nxt)
                if c is None:
                    continue
                if (c.kind == LEDGE and direction == "down") or (c.kind == LEDGE_LEFT and direction == "left"):
                    land = (nxt[0] + dx, nxt[1] + dy)
                    if land in blocked_targets:
                        continue
                    lc = seg.get(land)
                    if lc is not None and lc.kind in (WALKABLE, UNKNOWN, OCCUPIED) and land not in visited:
                        visited.add(land)
                        queue.append(land)
                elif is_door(c):
                    if nxt not in visited:
                        visited.add(nxt)
                        if nxt in seeds:
                            queue.append(nxt)
                elif c.kind in (WALKABLE, UNKNOWN, OCCUPIED):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
        cache[si] = (cache_key, visited)
        return set(visited)

    MAX_DOOR_UNEXPLORED_GAP = 6

    def is_door_reachable(
        self,
        segment: int,
        door: Dict[str, Any],
        reachable: Optional[set] = None,
    ) -> bool:
        from collections import deque
        from .routes import blocked_target_cells

        if door.get("leads_to") is not None:
            return True
        seg = self.segments[segment] if 0 <= segment < len(self.segments) else {}
        if not seg:
            return False
        reach = self.reachable_cells(segment) if reachable is None else reachable
        if not reach:
            return True
        for c in door["cells"]:
            if c in reach or any((c[0] + dx, c[1] + dy) in reach for dx, dy in DIRECTIONS.values()):
                return True
        frontier_cells = set(self.frontier(segment, reachable=reach))
        if not frontier_cells:
            return False
        seg_moves = self.segment_blocked_moves(segment)
        blocked_targets = blocked_target_cells(self, segment, seg_moves)
        door_comp = set(door["cells"])
        comp_queue = deque(door["cells"])
        while comp_queue:
            cur = comp_queue.popleft()
            for dx, dy in DIRECTIONS.values():
                nb = (cur[0] + dx, cur[1] + dy)
                if nb in door_comp or nb in blocked_targets:
                    continue
                mc = seg.get(nb)
                if mc is not None and mc.kind in (WALKABLE, UNKNOWN):
                    door_comp.add(nb)
                    comp_queue.append(nb)
        dist = {f: 0 for f in frontier_cells}
        queue = deque(frontier_cells)
        while queue:
            cur = queue.popleft()
            d = dist[cur]
            if cur in door_comp:
                return True
            cur_blocked = seg_moves.get(cur, ())
            for d_name, (dx, dy) in DIRECTIONS.items():
                if d_name in cur_blocked:
                    continue
                nb = (cur[0] + dx, cur[1] + dy)
                if nb in blocked_targets:
                    continue
                if nb in door_comp:
                    return True
                if d < self.MAX_DOOR_UNEXPLORED_GAP and seg.get(nb) is None and nb not in dist:
                    dist[nb] = d + 1
                    queue.append(nb)
        return False

    def reachable_door_list(
        self,
        segment: Optional[int] = None,
        reachable: Optional[set] = None,
    ) -> List[Dict[str, Any]]:
        si = self.segment if segment is None else segment
        reach = self.reachable_cells(si) if reachable is None else reachable
        return [d for d in self.door_list(si) if self.is_door_reachable(si, d, reach)]

    def perimeter_exit_mat_direction(
        self,
        cells: Sequence[Cell],
        segment: Optional[int] = None,
    ) -> Optional[str]:
        si = self.segment if segment is None else segment
        si = self.resolve(si, (0, 0))[0]
        if not cells or not (0 <= si < len(self.segments)):
            return None
        if self.info(si).kind == OUTDOORS:
            return None
        seg = self.segments[si]
        if not seg:
            return None
        d_cells = [tuple(c) for c in cells]
        d_set = set(d_cells)
        rec_south = set(self.recessed_south_wall_doorways(si))
        for c in d_cells:
            mc = seg.get(c)
            if mc is None:
                return None
            tags = set(mc.tags or ())
            if "staircase" in tags or "elevator" in tags:
                return None
            if "entrance" not in tags and c not in rec_south:
                if not (
                    c == (0, 0)
                    and any(
                        (oc_mc := seg.get(oc)) is not None and "entrance" in (oc_mc.tags or ())
                        for oc in d_cells
                        if oc != c
                    )
                ):
                    return None
        for direction in ("down", "up", "left", "right"):
            dx, dy = DIRECTIONS[direction]
            has_inward_walkable = any(
                (mc_in := seg.get((c[0] - dx, c[1] - dy))) is not None and mc_in.kind == WALKABLE
                for c in d_cells
            )
            if not has_inward_walkable:
                continue
            has_walkable_beyond = any(
                getattr(c_mc, "kind", None) == WALKABLE
                and ((cx - c[0]) * dx + (cy - c[1]) * dy) > 0
                and (cx, cy) not in d_set
                for c in d_cells
                for (cx, cy), c_mc in seg.items()
            )
            if has_walkable_beyond:
                continue
            valid_beyond = True
            for c in d_cells:
                nb = (c[0] + dx, c[1] + dy)
                if nb in d_set:
                    continue
                mc_nb = seg.get(nb)
                if mc_nb is not None:
                    if mc_nb.kind != BLOCKED:
                        valid_beyond = False
                        break
                    p = getattr(mc_nb, "pixels", None)
                    if p is not None and getattr(p, "size", 0) > 0:
                        if int(p.min()) != int(p.max()):
                            mc2 = seg.get((nb[0] + dx, nb[1] + dy))
                            if not (
                                mc_nb.hashes
                                and None not in mc_nb.hashes
                                and mc2 is not None
                                and mc2.kind == BLOCKED
                                and mc2.hashes == mc_nb.hashes
                            ):
                                valid_beyond = False
                                break
            if valid_beyond:
                return direction
        return None

    def is_perimeter_exit_mat_door(
        self,
        door_or_cells: Any,
        segment: Optional[int] = None,
    ) -> bool:
        cells = door_or_cells.get("cells", ()) if isinstance(door_or_cells, dict) else door_or_cells
        return self.perimeter_exit_mat_direction(cells, segment=segment) is not None

    def is_compact_enclosed_room(self, segment: Optional[int] = None) -> bool:
        si = self.segment if segment is None else segment
        info = self.info(si)
        if info.kind in (OUTDOORS, CAVE) or not self.is_indoor_building_segment(si):
            return False
        cue = (self.parent_entrance_cue(si) or "").lower()
        name = (info.name or "").lower()
        clean_name = re.sub(
            r"\b(?:north|south|east|west|front|back|left|right)\s+of\s+(?:the\s+)?gym\b",
            "",
            name,
        )
        if any(
            w in cue or w in clean_name
            for w in (
                "gym",
                "tower",
                "theater",
                "theatre",
                "cave",
                "mountain",
                "department",
                "mansion",
                "hideout",
                "headquarters",
                "safari",
                "castle",
                "dungeon",
                "museum",
            )
        ):
            return False
        seg = self.segments[si] if 0 <= si < len(self.segments) else {}
        if not seg:
            return False
        void_cells = {
            g
            for g, mc in seg.items()
            if mc.pixels is not None
            and int(mc.pixels.max()) <= BLACK_LEVEL
            and int(mc.pixels.min()) == int(mc.pixels.max())
        }
        walk_cells = [g for g, mc in seg.items() if mc.kind == WALKABLE and g not in void_cells]
        if not walk_cells or len(walk_cells) > 64:
            return False
        w_xmin, w_xmax = min(g[0] for g in walk_cells), max(g[0] for g in walk_cells)
        w_ymin, w_ymax = min(g[1] for g in walk_cells), max(g[1] for g in walk_cells)
        w_width = w_xmax - w_xmin + 1
        w_height = w_ymax - w_ymin + 1
        if w_width > 12 or w_height > 8:
            return False
        f_cells = self.frontier(si, reachable=set(), ignore_npcs=True)
        if len(f_cells) > 12:
            return False
        if not f_cells:
            return True
        has_lat_or_north_void = any(
            (g[1] >= w_ymin and (g[0] < w_xmin or g[0] > w_xmax or g[0] <= -3 or g[0] >= 4))
            or g[1] > w_ymax
            or g[1] >= 3
            for g in void_cells
        )
        f_left = [g for g in f_cells if g[0] <= min(-4, w_xmin)]
        f_right = [g for g in f_cells if g[0] >= max(5, w_xmax)]
        f_top = [g for g in f_cells if g[1] >= max(4, w_ymax)]
        if has_lat_or_north_void and not (f_left and f_right) and not (f_top and (f_left or f_right)):
            return True
        if (
            len(f_cells) <= 10
            and 4 <= len(f_top) <= 6
            and all(
                seg.get((x, y)) is not None and seg[(x, y)].kind == WALKABLE
                for x in range(-1, 3)
                for y in range(0, 5)
            )
            and all(
                seg.get((wx, y)) is not None and seg[(wx, y)].kind == BLOCKED
                for wx in (-3, 4)
                for y in (2, 3, 4)
            )
        ):
            return True
        if (
            len(f_cells) <= 10
            and not f_left
            and not f_right
            and 4 <= len(f_top) <= 6
            and all(seg.get((-4, y)) is not None and seg[(-4, y)].kind == BLOCKED for y in range(0, 5))
        ):
            return True
        return False

    def is_entrance_ejected_segment(self, segment: Optional[int] = None) -> bool:
        si = self.segment if segment is None else segment
        try:
            si = self.resolve(si, (0, 0))[0]
        except self.FATAL_PROGRAMMING_ERRORS:
            raise
        except Exception:  # noqa: BLE001
            return False
        info = self.info(si)
        if info.kind in (OUTDOORS, CAVE) or not self.is_indoor_building_segment(si):
            return False
        visits_si = self.visits[si] if 0 <= si < len(self.visits) else {}
        visited_pts = [g for g, v in visits_si.items() if v > 0]
        if not visited_pts or not all(abs(x) <= 1 and abs(y) <= 1 for x, y in visited_pts):
            return False
        if self.segment == si and self.pos is not None and (abs(self.pos[0]) > 1 or abs(self.pos[1]) > 1):
            return False
        npcs = getattr(self, "_npcs", None)
        if npcs is None or not hasattr(npcs, "conversations"):
            return False
        for conv in npcs.conversations.values():
            c_seg = getattr(conv, "segment", None)
            if c_seg is None:
                continue
            try:
                r_seg, r_sq = self.resolve(c_seg, getattr(conv, "square", None) or (0, 0))
            except self.FATAL_PROGRAMMING_ERRORS:
                raise
            except Exception:  # noqa: BLE001
                continue
            if r_seg != si or abs(r_sq[0]) > 1 or abs(r_sq[1]) > 1:
                continue
            txt = f"{getattr(conv, 'text', '') or ''} {getattr(conv, 'summary', '') or ''}"
            if self.GUARD_REFUSAL_DIALOGUE_PATTERN.search(txt) or re.search(
                r"\b(?:is\s+absent|have\s+to\s+leave|must\s+leave|cannot\s+enter|can't\s+enter)\b",
                txt,
                re.IGNORECASE,
            ):
                return True
        return False

    def _unexplored_indoor_people_count(self, segment: int) -> int:
        npcs = getattr(self, "_npcs", None)
        if npcs is None or not hasattr(npcs, "map_people"):
            return 0
        info = self.info(segment)
        if info.kind in (OUTDOORS, CAVE) or self.is_entrance_ejected_segment(segment):
            return 0
        try:
            marks = list(npcs.map_people(self, segment))
        except self.FATAL_PROGRAMMING_ERRORS:
            raise
        except Exception as e:  # noqa: BLE001
            self._warn_once(
                f"unexplored_people:{type(e).__name__}",
                f"GlobalMap._unexplored_indoor_people_count map_people skipped: {type(e).__name__}: {e}",
            )
            marks = []
        unconf_n = 0
        if hasattr(npcs, "unconfirmed"):
            try:
                unconf_n = len(list(npcs.unconfirmed(self, segment)))
            except self.FATAL_PROGRAMMING_ERRORS:
                raise
            except Exception as e:  # noqa: BLE001
                self._warn_once(
                    f"unexplored_unconf:{type(e).__name__}",
                    f"GlobalMap._unexplored_indoor_people_count unconfirmed skipped: {type(e).__name__}: {e}",
                )
                unconf_n = 0
        if not marks and unconf_n == 0:
            return 0
        talked_marks = [m for m in marks if getattr(m, "talked", "no") != "no"]
        talked_ids = {getattr(m, "npc_id", None) for m in talked_marks if getattr(m, "npc_id", None)}
        talked_squares = {m.square for m in talked_marks}
        for tm in talked_marks:
            for esq in (getattr(tm, "earlier", None) or ()):
                talked_squares.add(esq)
        talked_n = len(talked_marks)
        seg = self.segments[segment] if 0 <= segment < len(self.segments) else {}
        compact_cleared = talked_n > 0 and self.is_compact_enclosed_room(segment)
        tile_lookup = getattr(self, "_tile_lookup", None) or {}
        npc_dict = getattr(npcs, "npcs", None) or {}
        untalked_marks = []
        for m in marks:
            if getattr(m, "talked", "no") != "no":
                continue
            m_squares = [m.square] + list(getattr(m, "earlier", None) or ())
            if any(abs(msq[0] - ts[0]) + abs(msq[1] - ts[1]) <= 1 for msq in m_squares for ts in talked_squares):
                continue
            npc_obj = npc_dict.get(getattr(m, "npc_id", None))
            if npc_obj is not None and bool(set(getattr(npc_obj, "candidates", None) or ()) & talked_ids):
                continue
            if compact_cleared and getattr(m, "kind", "unknown") not in ("person", "trainer"):
                mc = seg.get(m.square)
                npc_q_cnt = (
                    sum(
                        1
                        for h in mc.hashes
                        if h is not None and self._normalized_tile_tag(h, tile_lookup.get(h)) == "npc"
                    )
                    if (mc is not None and mc.hashes and tile_lookup)
                    else (
                        sum(1 for h in mc.hashes if h is not None)
                        if (mc is not None and mc.hashes and "npc" in (mc.tags or ()))
                        else 0
                    )
                )
                has_non_npc_tag = mc is not None and (
                    "npc" not in (mc.tags or ())
                    or bool(set(mc.tags or ()) & {"unknown", "obstacle", "item"})
                )
                if npc_q_cnt < 3 or has_non_npc_tag:
                    continue
            untalked_marks.append(m)
        untalked_n = len(untalked_marks) + unconf_n
        if untalked_n == 0:
            return 0
        cue = (self.parent_entrance_cue(segment) or "").lower()
        name_text = (info.name or "").lower()
        is_pokecenter_or_mart = any(
            k in name_text or k in cue
            for k in ("pokémon center", "pokemon center", "pokecenter", "poké mart", "poke mart", "pokemart")
        )
        if is_pokecenter_or_mart and talked_n > 0:
            return 0
        reach = self.reachable_cells(segment)
        frontiers = self.frontier(segment, reachable=reach)
        doors = self.reachable_door_list(segment, reach)
        unentered_doors = sum(1 for d in doors if d.get("leads_to") is None)
        is_gym = "gym" in name_text or "gym" in cue
        if unentered_doors == 0 and len(doors) <= 1 and not is_gym:
            if talked_n >= 3 and (not frontiers or (len(frontiers) <= 8 and len(seg) >= 120)):
                return 0
        if not frontiers and unentered_doors == 0:
            if len(doors) == 2 and not is_gym:
                return 0
            if is_gym and talked_n >= 2:
                return 0
        return untalked_n

    def is_cleared_single_door_gym(self, segment: Optional[int] = None) -> bool:
        si = self.segment if segment is None else segment
        if not (0 <= si < len(self.segments)) or not self.segments[si]:
            return False
        info = self.info(si)
        cue = (self.parent_entrance_cue(si) or "").lower()
        name_text = (info.name or "").lower()
        if "gym" not in name_text and "gym" not in cue:
            return False
        visits_si = self.visits[si] if si < len(self.visits) else {}
        if len(visits_si) < 15:
            return False
        reach = self.reachable_cells(si)
        doors = self.reachable_door_list(si, reach)
        if len(doors) > 1 or any(d.get("leads_to") is None for d in doors):
            return False
        if self._unexplored_indoor_people_count(si) > 0:
            return False
        npcs = getattr(self, "_npcs", None)
        if npcs is not None and hasattr(npcs, "map_people"):
            try:
                marks = list(npcs.map_people(self, si))
            except self.FATAL_PROGRAMMING_ERRORS:
                raise
            except Exception:  # noqa: BLE001
                marks = []
            talked_n = sum(1 for m in marks if getattr(m, "talked", "no") != "no")
            if talked_n < 2:
                return False
        frontiers = self.frontier(si, reachable=reach)
        return len(frontiers) <= 4

    def _is_phantom_interior_ground_warp_endpoint(self, segment: int, dpos: Cell) -> bool:
        if dpos == (0, 0) or self.info(segment).kind == OUTDOORS:
            return False
        seg = self.segments[segment] if 0 <= segment < len(self.segments) else {}
        mc = seg.get(dpos)
        if mc is None or mc.kind != WALKABLE or is_door(mc) or mc.tags != ("ground",):
            return False
        has_depart_warp = any(
            self.resolve(wa, wpa)[0] == segment
            and self.resolve(wb, wpb)[0] != segment
            and max(abs(self.resolve(wa, wpa)[1][0] - dpos[0]), abs(self.resolve(wa, wpa)[1][1] - dpos[1])) <= DOOR_REACH
            for _, wa, wpa, wb, wpb in self.warps
        )
        if has_depart_warp:
            return False
        rec_set = set(self.recessed_south_wall_doorways(segment))
        if dpos in rec_set:
            return False
        if any(dpos in dw["road_cells"] or dpos in dw["wall_cells"] for dw in self.side_gatehouse_doorways(segment)):
            return False
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                nb = (dpos[0] + ox, dpos[1] + oy)
                if nb in rec_set or (nb in seg and is_door(seg[nb])):
                    return False
        if None in (mc.hashes or (None,)):
            return False

        def _matches_ground_neighbor(c: Optional[MapCell]) -> bool:
            if c is None:
                return False
            if c.kind == WALKABLE and not is_door(c) and c.hashes == mc.hashes:
                return True
            pr = getattr(c, "prior", None)
            return (
                pr is not None
                and len(pr) >= 3
                and pr[0] == WALKABLE
                and not bool(set(pr[1] or ()) & DOOR_TAGS)
                and pr[2] == mc.hashes
            )

        for (dx1, dy1), (dx2, dy2) in (((0, 1), (0, -1)), ((1, 0), (-1, 0))):
            c1 = seg.get((dpos[0] + dx1, dpos[1] + dy1))
            c2 = seg.get((dpos[0] + dx2, dpos[1] + dy2))
            if _matches_ground_neighbor(c1) and _matches_ground_neighbor(c2):
                return True
        return False

    @staticmethod
    def _is_indoor_corridor_turn_pocket(
        seg: Dict[Cell, MapCell],
        g: Cell,
        dx: int,
        dy: int,
        void_cells: set,
        w_xmin: int,
        w_xmax: int,
        w_ymin: int,
        w_ymax: int,
    ) -> bool:
        w_width = w_xmax - w_xmin + 1
        w_height = w_ymax - w_ymin + 1
        has_interior_l_void = (
            min(w_width, w_height) >= 5
            and max(w_width, w_height) >= 8
            and any(w_xmin <= vx <= w_xmax and w_ymin <= vy <= w_ymax for vx, vy in void_cells)
        )
        if max(w_width, w_height) <= 14 and not has_interior_l_void:
            return False
        px, py = (0, 1) if dx != 0 else (1, 0)
        span_cells = [g]
        left_bound = None
        right_bound = None
        for s in range(1, 5):
            p = (g[0] - s * px, g[1] - s * py)
            mc = seg.get(p)
            if mc is not None and mc.kind == WALKABLE and p not in void_cells:
                span_cells.append(p)
            else:
                left_bound = (p, mc)
                break
        for s in range(1, 5):
            p = (g[0] + s * px, g[1] + s * py)
            mc = seg.get(p)
            if mc is not None and mc.kind == WALKABLE and p not in void_cells:
                span_cells.append(p)
            else:
                right_bound = (p, mc)
                break
        if not (1 <= len(span_cells) <= 3):
            return False
        span_perp = {c[1] if dx != 0 else c[0] for c in span_cells}
        if dx > 0 and g[0] == w_xmax and any(vx > w_xmax and vy in span_perp for vx, vy in void_cells):
            return False
        if dx < 0 and g[0] == w_xmin and any(vx < w_xmin and vy in span_perp for vx, vy in void_cells):
            return False
        if dy > 0 and g[1] == w_ymax and any(vy > w_ymax and vx in span_perp for vx, vy in void_cells):
            return False
        if dy < 0 and g[1] == w_ymin and any(vy < w_ymin and vx in span_perp for vx, vy in void_cells):
            return False
        if (
            left_bound is None
            or left_bound[1] is None
            or left_bound[1].kind != BLOCKED
            or left_bound[0] in void_cells
            or right_bound is None
            or right_bound[1] is None
            or right_bound[1].kind != BLOCKED
            or right_bound[0] in void_cells
        ):
            return False
        u = (g[0] + dx, g[1] + dy)
        at_perimeter = (
            (dx < 0 and u[0] <= w_xmin)
            or (dx > 0 and u[0] >= w_xmax)
            or (dy < 0 and u[1] <= w_ymin)
            or (dy > 0 and u[1] >= w_ymax)
        )
        if at_perimeter:
            for b_pos, _ in (left_bound, right_bound):
                b_fwd = (b_pos[0] + dx, b_pos[1] + dy)
                mc_fwd = seg.get(b_fwd)
                if mc_fwd is not None and mc_fwd.kind == BLOCKED and b_fwd not in void_cells:
                    return False
        has_perp_void_behind_wall = any(
            (left_bound[0][0] - k * px, left_bound[0][1] - k * py) in void_cells
            or (right_bound[0][0] + k * px, right_bound[0][1] + k * py) in void_cells
            for k in (1, 2)
        )
        if not has_perp_void_behind_wall:
            return False
        behind = (g[0] - dx, g[1] - dy)
        mc_behind = seg.get(behind)
        if mc_behind is None or mc_behind.kind != WALKABLE or behind in void_cells:
            return False
        for sx, sy in span_cells:
            for depth in range(0, 4):
                p = (sx - depth * dx, sy - depth * dy)
                mc_p = seg.get(p)
                if mc_p is not None and is_door(mc_p):
                    return False
        return True

    def _uncollected_indoor_items_count(
        self,
        segment: int,
        *,
        exclude_squares: Optional[Collection[Cell]] = None,
    ) -> int:
        info = self.info(segment)
        if info.kind in (OUTDOORS, CAVE) or self.is_entrance_ejected_segment(segment):
            return 0
        if not (0 <= segment < len(self.segments)):
            return 0
        seg = self.segments[segment]
        if not seg:
            return 0
        reach = self.reachable_cells(segment)
        inspected_signs = set(exclude_squares or ())
        npcs = getattr(self, "_npcs", None)
        if npcs is not None:
            for sign in (getattr(npcs, "signs", None) or {}).values():
                try:
                    r_s, r_sq = self.resolve(sign.segment, sign.square)
                    if r_s == segment:
                        inspected_signs.add(r_sq)
                except self.FATAL_PROGRAMMING_ERRORS:
                    raise
                except Exception:  # noqa: BLE001
                    pass
        tile_lookup = getattr(self, "_tile_lookup", None) or {}
        compact_exited = (
            self.is_compact_enclosed_room(segment)
            and self._unexplored_indoor_people_count(segment) == 0
            and any(
                self.resolve(wa, wpa)[0] == segment and self.resolve(wb, wpb)[0] != segment
                for _, wa, wpa, wb, wpb in self.warps
            )
        )
        count = 0
        for pos, mc in seg.items():
            if "item" not in (mc.tags or ()) or pos in inspected_signs:
                continue
            if tile_lookup and mc.hashes:
                q_tags = [
                    self._normalized_tile_tag(h, tile_lookup.get(h))
                    for h in mc.hashes
                    if h is not None
                ]
                if "npc" in q_tags or q_tags.count("item") < 3:
                    continue
            if compact_exited and "ground" in (mc.tags or ()):
                continue
            if any((pos[0] + dx, pos[1] + dy) in reach for dx, dy in ((0, 1), (0, -1), (-1, 0), (1, 0))):
                count += 1
        return count

    def branch_exploration(self, from_segment: int, target_segment: int) -> Dict[str, Any]:
        from collections import deque

        start_seg = self.resolve(from_segment, (0, 0))[0]
        root_target = self.resolve(target_segment, (0, 0))[0]
        if root_target == start_seg or not (0 <= root_target < len(self.segments)) or not self.segments[root_target]:
            return {
                "exhausted": False,
                "connector": False,
                "segments": [],
                "frontiers": 0,
                "unentered_doors": 0,
                "untalked_people": 0,
                "uncollected_items": 0,
            }
        if self.info(root_target).kind == OUTDOORS:
            return {
                "exhausted": False,
                "connector": False,
                "segments": [root_target],
                "frontiers": 0,
                "unentered_doors": 0,
                "untalked_people": 0,
                "uncollected_items": 0,
            }
        indoor_root = self.is_indoor_building_segment(root_target)
        seen = {start_seg, root_target}
        queue = deque([root_target])
        order: List[int] = []
        total_frontiers = 0
        total_unentered = 0
        total_untalked = 0
        total_items = 0
        connects_to_other_area = False
        while queue:
            si = queue.popleft()
            order.append(si)
            reach = self.reachable_cells(si)
            s_doors = self.reachable_door_list(si, reach)
            si_frontiers = len(self.frontier(si, reachable=reach))
            si_untalked = self._unexplored_indoor_people_count(si)
            if (
                len(s_doors) <= 1
                and all(d.get("leads_to") is not None for d in s_doors)
                and si_untalked == 0
                and si_frontiers <= 8
                and 0 <= si < len(self.segments)
                and len(self.segments[si]) >= 120
                and (
                    "gym" not in (self.info(si).name or "").lower()
                    or self.is_cleared_single_door_gym(si)
                )
            ):
                si_frontiers = 0
            total_frontiers += si_frontiers
            total_untalked += si_untalked
            total_items += self._uncollected_indoor_items_count(si)
            start_seg_door_count = 0
            for d in s_doors:
                leads = d.get("leads_to")
                if leads is None:
                    total_unentered += 1
                else:
                    nxt = self.resolve(leads, (0, 0))[0]
                    if nxt == start_seg or not (0 <= nxt < len(self.segments)) or not self.segments[nxt]:
                        if nxt == start_seg:
                            start_seg_door_count += 1
                        continue
                    if (indoor_root and not self.is_indoor_building_segment(nxt)) or self.info(nxt).kind == OUTDOORS:
                        connects_to_other_area = True
                        continue
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append(nxt)
            if indoor_root and start_seg_door_count >= 2:
                connects_to_other_area = True
        local_complete = total_frontiers == 0 and total_unentered == 0 and total_untalked == 0 and total_items == 0
        return {
            "exhausted": local_complete and not connects_to_other_area,
            "connector": local_complete and connects_to_other_area,
            "segments": order,
            "frontiers": total_frontiers,
            "unentered_doors": total_unentered,
            "untalked_people": total_untalked,
            "uncollected_items": total_items,
        }

    def frontier(
        self,
        segment: Optional[int] = None,
        reachable: Optional[set] = None,
        *,
        ignore_npcs: bool = False,
    ) -> List[Cell]:
        si = self.segment if segment is None else segment
        seg = self.segments[si] if 0 <= si < len(self.segments) else {}
        if not seg or self.is_entrance_ejected_segment(si):
            return []
        cache = getattr(self, "_frontier_cache", None)
        if cache is None:
            cache = {}
            self._frontier_cache = cache
        cache_key = None
        if reachable is None and not ignore_npcs:
            cache_key = self._reachability_cache_key(si)
            cached = cache.get(si)
            if cached is not None and cached[0] == cache_key:
                return list(cached[1])
        reach = set() if ignore_npcs else (self.reachable_cells(si) if reachable is None else reachable)
        info = self.info(si)
        visits = self.visits[si] if si < len(self.visits) else Counter()
        check_void = info.kind not in (OUTDOORS, CAVE) and len(visits) > 1
        void_cells = (
            {
                g
                for g, mc in seg.items()
                if mc.pixels is not None
                and int(mc.pixels.max()) <= BLACK_LEVEL
                and int(mc.pixels.min()) == int(mc.pixels.max())
            }
            if check_void
            else set()
        )
        void_cols = {g[0] for g in void_cells}
        void_rows = {g[1] for g in void_cells}
        has_void = bool(void_cells)
        has_north_void = has_south_void = has_west_void = has_east_void = False
        v_xspan = v_yspan = 0
        w_width = w_height = 0
        if has_void:
            walk_cells = [g for g, mc in seg.items() if mc.kind == WALKABLE and g not in void_cells]
            if walk_cells:
                w_xmin = min(g[0] for g in walk_cells)
                w_xmax = max(g[0] for g in walk_cells)
                w_ymin = min(g[1] for g in walk_cells)
                w_ymax = max(g[1] for g in walk_cells)
                w_width = w_xmax - w_xmin + 1
                w_height = w_ymax - w_ymin + 1
                has_north_void = any(w_xmin <= vx <= w_xmax and vy > w_ymax for vx, vy in void_cells)
                has_south_void = any(w_xmin <= vx <= w_xmax and vy < w_ymin for vx, vy in void_cells)
                has_west_void = any(w_ymin <= vy <= w_ymax and vx < w_xmin for vx, vy in void_cells)
                has_east_void = any(w_ymin <= vy <= w_ymax and vx > w_xmax for vx, vy in void_cells)
                if not has_east_void and has_west_void and has_south_void:
                    c_tl = seg.get((w_xmin, w_ymax))
                    c_tr = seg.get((w_xmax, w_ymax))
                    c_bl = seg.get((w_xmin, w_ymin))
                    c_br = seg.get((w_xmax, w_ymin))
                    if (
                        6 <= w_width <= 10
                        and 5 <= w_height <= 8
                        and c_tl is not None and c_tl.kind == BLOCKED
                        and c_tr is not None and c_tr.kind == BLOCKED
                        and c_bl is not None and c_bl.kind == BLOCKED
                        and c_br is not None and c_br.kind == BLOCKED
                        and any(vx == w_xmax and vy < w_ymin for vx, vy in void_cells)
                    ):
                        has_east_void = True
            if visits:
                v_xs = [g[0] for g in visits]
                v_ys = [g[1] for g in visits]
                v_xspan = max(v_xs) - min(v_xs)
                v_yspan = max(v_ys) - min(v_ys)
        cave_void_cells = (
            [
                g
                for g, mc in seg.items()
                if mc.pixels is not None
                and int(mc.pixels.max()) <= BLACK_LEVEL
                and int(mc.pixels.min()) == int(mc.pixels.max())
            ]
            if info.kind == CAVE
            else []
        )
        cave_visited_walk = (
            [g for g, mc in seg.items() if mc.kind == WALKABLE and visits.get(g, 0) > 0]
            if cave_void_cells
            else []
        )
        from .routes import blocked_target_cells

        seg_moves = self.segment_blocked_moves(si)
        if ignore_npcs:
            blocked_targets = set(self.blocked_cells[si]) if 0 <= si < len(self.blocked_cells) else set()
            for g_cell, mc in seg.items():
                if mc.kind == WALKABLE and visits.get(g_cell, 0) == 0:
                    incoming = [
                        (g_cell[0] - dx, d_name)
                        for d_name, (dx, dy) in DIRECTIONS.items()
                        if (g_cell[0] - dx, g_cell[1] - dy) in seg
                        and seg[(g_cell[0] - dx, g_cell[1] - dy)].kind != BLOCKED
                    ]
                    if incoming and all(
                        d_name in seg_moves.get((g_cell[0] - DIRECTIONS[d_name][0], g_cell[1] - DIRECTIONS[d_name][1]), ())
                        for _, d_name in incoming
                    ):
                        blocked_targets.add(g_cell)
        else:
            blocked_targets = blocked_target_cells(self, si, seg_moves)
        out = []
        for g, c in seg.items():
            if c.kind != WALKABLE or g in void_cells or g in blocked_targets or (reach and g not in reach):
                continue
            g_blocked_dirs = seg_moves.get(g, ())
            has_open_unmapped = False
            for d_name, (dx, dy) in DIRECTIONS.items():
                if d_name in g_blocked_dirs:
                    continue
                u = (g[0] + dx, g[1] + dy)
                if u in seg or u in blocked_targets:
                    continue
                if has_void and visits.get(g, 0) == 0:
                    if dx != 0 and (g[0] in void_cols or u[0] in void_cols):
                        side_bounded = (
                            (has_east_void if dx > 0 else has_west_void)
                            or (has_north_void and has_south_void and w_width <= 10 and (v_yspan >= 2 or len(visits) >= 4))
                            or (w_width <= 8 and w_height <= 7 and v_yspan >= 4 and len(visits) >= 4)
                        )
                        if side_bounded and not self._is_indoor_corridor_turn_pocket(
                            seg, g, dx, dy, void_cells, w_xmin, w_xmax, w_ymin, w_ymax
                        ):
                            continue
                    if dy != 0 and (g[1] in void_rows or u[1] in void_rows):
                        side_bounded = (
                            (has_north_void if dy > 0 else has_south_void)
                            or (has_west_void and has_east_void and w_height <= 8 and (v_xspan >= 2 or v_yspan >= 1) and len(visits) >= 3)
                            or (w_width <= 8 and w_height <= 7 and v_xspan >= 4 and len(visits) >= 4)
                        )
                        if side_bounded and not self._is_indoor_corridor_turn_pocket(
                            seg, g, dx, dy, void_cells, w_xmin, w_xmax, w_ymin, w_ymax
                        ):
                            continue
                if cave_void_cells and visits.get(g, 0) == 0:
                    f_void = sum(
                        1
                        for v in cave_void_cells
                        if (dx > 0 and v[0] >= u[0])
                        or (dx < 0 and v[0] <= u[0])
                        or (dy > 0 and v[1] >= u[1])
                        or (dy < 0 and v[1] <= u[1])
                    )
                    if f_void >= 4 and not any(
                        (dx > 0 and w[0] >= g[0])
                        or (dx < 0 and w[0] <= g[0])
                        or (dy > 0 and w[1] >= g[1])
                        or (dy < 0 and w[1] <= g[1])
                        for w in cave_visited_walk
                    ):
                        continue
                if visits.get(g, 0) == 0:
                    enclosed_corner = False
                    if dx != 0:
                        for oy in (-1, 1):
                            c_orth = seg.get((g[0], g[1] + oy))
                            c_orth2 = seg.get((g[0], g[1] + 2 * oy))
                            c_diag = seg.get((u[0], g[1] - oy))
                            c_diag2 = seg.get((u[0], g[1] - 2 * oy))
                            c_diag3 = seg.get((u[0], g[1] - 3 * oy))
                            orth_walled = (
                                c_orth is not None
                                and (
                                    c_orth.kind == BLOCKED
                                    or (
                                        c_orth.kind == WALKABLE
                                        and c_orth2 is not None
                                        and c_orth2.kind == BLOCKED
                                    )
                                )
                            )
                            diag_walled = (
                                (
                                    c_diag is not None
                                    and c_diag.kind == BLOCKED
                                    and (c_diag2 is None or c_diag2.kind == BLOCKED)
                                )
                                or (
                                    c_orth is not None
                                    and c_orth.kind == BLOCKED
                                    and (c_diag is None or c_diag.kind == BLOCKED)
                                    and c_diag2 is not None
                                    and c_diag2.kind == BLOCKED
                                    and (c_diag3 is None or c_diag3.kind == BLOCKED)
                                )
                            )
                            if orth_walled and diag_walled:
                                enclosed_corner = True
                                break
                    elif dy != 0:
                        for ox in (-1, 1):
                            c_orth = seg.get((g[0] + ox, g[1]))
                            c_orth2 = seg.get((g[0] + 2 * ox, g[1]))
                            c_diag = seg.get((g[0] - ox, u[1]))
                            c_diag2 = seg.get((g[0] - 2 * ox, u[1]))
                            c_diag3 = seg.get((g[0] - 3 * ox, u[1]))
                            orth_walled = (
                                c_orth is not None
                                and (
                                    c_orth.kind == BLOCKED
                                    or (
                                        c_orth.kind == WALKABLE
                                        and c_orth2 is not None
                                        and c_orth2.kind == BLOCKED
                                    )
                                )
                            )
                            diag_walled = (
                                (
                                    c_diag is not None
                                    and c_diag.kind == BLOCKED
                                    and (c_diag2 is None or c_diag2.kind == BLOCKED)
                                )
                                or (
                                    c_orth is not None
                                    and c_orth.kind == BLOCKED
                                    and (c_diag is None or c_diag.kind == BLOCKED)
                                    and c_diag2 is not None
                                    and c_diag2.kind == BLOCKED
                                    and (c_diag3 is None or c_diag3.kind == BLOCKED)
                                )
                            )
                            if orth_walled and diag_walled:
                                enclosed_corner = True
                                break
                    if enclosed_corner:
                        continue
                has_open_unmapped = True
                break
            if has_open_unmapped:
                out.append(g)
        if info.kind != OUTDOORS:
            r_doors = [
                r_door
                for r_door in self.recessed_south_wall_doorways(si)
                if r_door not in out
                and visits.get(r_door, 0) == 0
                and r_door not in blocked_targets
                and (not reach or r_door in reach)
            ]
            if r_doors:
                labels_si = {p for (s, p) in self.door_labels() if s == si}
                for r_door in r_doors:
                    if r_door not in labels_si:
                        out.append(r_door)
        if cache_key is not None:
            cache[si] = (cache_key, out)
        return list(out)
