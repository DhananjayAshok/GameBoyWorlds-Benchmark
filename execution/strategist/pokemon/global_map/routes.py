from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple

from .model import BLOCKED, DIRECTIONS, LEDGE, LEDGE_LEFT, OCCUPIED, UNKNOWN, WALKABLE, is_door

if TYPE_CHECKING:
    from .model import Cell, GlobalMap


# Cost of stepping onto a square of each kind; walls and squares never seen cannot be crossed.
# OCCUPIED cells (stationary NPCs and trainers) cost more than any intra-segment walkable detour
# so routes and [next on-screen leg] projections always route around NPCs whenever a walkable path exists.
STEP_COSTS = {WALKABLE: 1, UNKNOWN: 3, OCCUPIED: 500}
# A door the player cannot reach over mapped squares is costed at this many times its straight-line distance.
UNMAPPED_PENALTY = 2
# A straight line between two consecutive recorded positions counts as walked, up to this many squares long.
MAX_WALK_FILL = 8
# A door's departure square that is missing or a wall moves to the nearest walkable square within this distance.
SNAP_RADIUS = 2
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}


def walked_squares(gmap: GlobalMap, segment: int) -> set:
    seg = gmap.segments[segment]
    if hasattr(gmap, "segment_blocked_moves"):
        seg_moves = gmap.segment_blocked_moves(segment)
    else:
        seg_moves = {}
    emp_blocked = blocked_target_cells(gmap, segment, seg_moves)
    points = [p for _, s, p in gmap.trail if s == segment]
    walked = set(points) | set(gmap.visits[segment])
    for a, b in zip(points, points[1:]):
        if (a[0] == b[0]) != (a[1] == b[1]) and abs(a[0] - b[0]) + abs(a[1] - b[1]) <= MAX_WALK_FILL:
            sx, sy = (b[0] > a[0]) - (b[0] < a[0]), (b[1] > a[1]) - (b[1] < a[1])
            walked |= {(a[0] + sx * i, a[1] + sy * i) for i in range(abs(b[0] - a[0]) + abs(b[1] - a[1]))}
    stat_npcs = gmap.stationary_npc_squares(segment) if hasattr(gmap, "stationary_npc_squares") else set()
    cur_pos = gmap.pos if gmap.segment == segment else None
    return {
        g for g in walked
        if g not in emp_blocked
        and g not in stat_npcs
        and (
            g == cur_pos
            or g not in seg
            or seg[g].kind not in (BLOCKED, LEDGE, LEDGE_LEFT, OCCUPIED)
        )
    }


def _snap(gmap: GlobalMap, segment: int, cell: Cell, walked: set) -> Optional[Cell]:
    seg = gmap.segments[segment]

    def usable(q: Cell) -> bool:
        return q in walked or (q in seg and seg[q].kind in STEP_COSTS)
    if usable(cell):
        return cell
    near = [(max(abs(ox), abs(oy)), abs(ox) + abs(oy), (cell[0] + ox, cell[1] + oy))
            for ox in range(-SNAP_RADIUS, SNAP_RADIUS + 1) for oy in range(-SNAP_RADIUS, SNAP_RADIUS + 1)]
    return next((q for _, _, q in sorted(near) if usable(q)), None)


def blocked_target_cells(
    gmap: GlobalMap,
    segment: int,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
) -> set:
    seg = gmap.segments[segment] if 0 <= segment < len(gmap.segments) else {}
    cur_pos = gmap.pos if gmap.segment == segment else None
    out = set(gmap.blocked_cells[segment]) if segment < len(getattr(gmap, "blocked_cells", ())) else set()
    if hasattr(gmap, "guarded_passage_cells"):
        out |= gmap.guarded_passage_cells(segment)
    if cur_pos is not None:
        out.discard(cur_pos)
    eff_moves = (
        gmap.segment_blocked_moves(segment, blocked_moves)
        if hasattr(gmap, "segment_blocked_moves")
        else (blocked_moves or {})
    )
    if not eff_moves:
        return out
    for b_pos, dirs in eff_moves.items():
        for d in dirs:
            if d not in DIRECTIONS:
                continue
            dx, dy = DIRECTIONS[d]
            target = (b_pos[0] + dx, b_pos[1] + dy)
            if target == cur_pos:
                continue
            c = seg.get(target)
            if c is not None and (is_door(c) or c.kind in (LEDGE, LEDGE_LEFT, OCCUPIED)):
                continue
            out.add(target)
    return out


def path_in_segment(
    gmap: GlobalMap,
    segment: int,
    start: Cell,
    goal: Cell,
    walked: Optional[set] = None,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
) -> Optional[Tuple[int, List[Tuple[str, str]]]]:
    import heapq

    seg = gmap.segments[segment]
    walked = walked_squares(gmap, segment) if walked is None else walked
    eff_moves = (
        gmap.segment_blocked_moves(segment, blocked_moves)
        if hasattr(gmap, "segment_blocked_moves")
        else (blocked_moves or {})
    )
    blocked_targets = blocked_target_cells(gmap, segment, eff_moves)
    stat_npcs = gmap.stationary_npc_squares(segment) if hasattr(gmap, "stationary_npc_squares") else set()
    visits = gmap.visits[segment] if 0 <= segment < len(getattr(gmap, "visits", ())) else {}
    best: Dict[Tuple[Cell, Optional[str]], Tuple[int, int, int]] = {(start, None): (0, 0, 0)}
    previous: Dict[Tuple[Cell, Optional[str]], Optional[Tuple[Tuple[Cell, Optional[str]], str, str]]] = {(start, None): None}
    counter = 0
    heap = [(0, 0, 0, 0, start, None)]
    while heap:
        cost, tie_pen, turns, _, cell, prev_dir = heapq.heappop(heap)
        state = (cell, prev_dir)
        if cell == goal:
            moves = []
            cur = state
            while previous[cur] is not None:
                parent, direction, move = previous[cur]
                moves.append((direction, move))
                cur = parent
            return cost, moves[::-1]
        if (cost, tie_pen, turns) > best.get(state, (cost + 1, 0, 0)):
            continue
        cell_blocked_dirs = set(eff_moves.get(cell, ())) if eff_moves else set()
        ordered_dirs = list(DIRECTIONS.items())
        if prev_dir in DIRECTIONS:
            ordered_dirs.sort(key=lambda item: 0 if item[0] == prev_dir else 1)
        for direction, (dx, dy) in ordered_dirs:
            if direction in cell_blocked_dirs:
                continue
            nxt, move = (cell[0] + dx, cell[1] + dy), "walk"
            if nxt in blocked_targets and nxt != goal:
                continue
            c = seg.get(nxt)
            if nxt == goal:
                step = 1
            elif nxt in walked and (c is None or c.kind not in (BLOCKED, LEDGE, LEDGE_LEFT)):
                step = STEP_COSTS[OCCUPIED] if nxt in stat_npcs else 1
            elif c is None:
                continue
            elif (c.kind == LEDGE and direction == "down") or (c.kind == LEDGE_LEFT and direction == "left"):
                nxt, move, step = (nxt[0] + dx, nxt[1] + dy), "jump", 2
                if nxt in blocked_targets and nxt != goal:
                    continue
                landing = seg.get(nxt)
                if nxt != goal and nxt not in walked and (landing is None or landing.kind not in STEP_COSTS):
                    continue
            elif is_door(c):
                continue
            elif nxt in stat_npcs and c.kind == WALKABLE:
                step = STEP_COSTS[OCCUPIED]
            elif c.kind in STEP_COSTS:
                step = STEP_COSTS[c.kind]
            else:
                continue
            nxt_cell = seg.get(nxt)
            nxt_tags = getattr(nxt_cell, "tags", ()) if nxt_cell is not None else ()
            if "tall grass" in nxt_tags:
                step += 2
                step_pen = 2
            elif nxt not in walked and visits.get(nxt, 0) == 0:
                step_pen = 1
            else:
                step_pen = 0
            n_turns = turns + (1 if (prev_dir is not None and direction != prev_dir) else 0)
            cand = (cost + step, tie_pen + step_pen, n_turns)
            next_state = (nxt, direction)
            if cand < best.get(next_state, (cand[0] + 1, 0, 0)):
                best[next_state], previous[next_state] = cand, (state, direction, move)
                counter += 1
                heapq.heappush(heap, (cand[0], cand[1], cand[2], counter, nxt, direction))
    return None


def compress_moves(moves: List[Tuple[str, str]]) -> str:
    runs: List[List[Any]] = []
    for direction, move in moves:
        if move == "walk" and runs and runs[-1][:2] == [direction, "walk"]:
            runs[-1][2] += 1
        else:
            runs.append([direction, move, 1])
    return ", ".join(f"{d} {n}" if m == "walk" else f"jump {d} over the ledge" for d, m, n in runs)


def _exits(gmap: GlobalMap) -> Dict[int, List[Dict[str, Any]]]:
    exits: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for (_, a, pa, b, pb), direction in zip(gmap.warps, gmap.warp_moves):
        if a == b or not gmap.segments[a] or not gmap.segments[b]:
            continue
        if not any(e["depart"] == pa and e["to"] == b for e in exits[a]):
            exits[a].append({"from": a, "depart": pa, "direction": direction, "to": b, "arrive": pb})
    reverse = [
        {
            "from": e["to"],
            "depart": e["arrive"],
            "direction": OPPOSITE.get(e["direction"]),
            "to": a,
            "arrive": e["depart"],
        }
        for a, out in exits.items()
        for e in out
        if not any(x["to"] == a for x in exits.get(e["to"], []))
        and not (
            hasattr(gmap, "_is_phantom_interior_ground_warp_endpoint")
            and gmap._is_phantom_interior_ground_warp_endpoint(e["to"], gmap._door_at(e["to"], e["arrive"]))
        )
    ]
    for e in reverse:
        exits[e["from"]].append(e)
    return exits


_ROUTE_CACHE: Dict[str, Any] = {}


def plan_route(gmap: GlobalMap, targets: Iterable[int]) -> Optional[Dict[str, Any]]:
    import heapq
    import itertools

    targets = {gmap.resolve(t, (0, 0))[0] for t in targets}
    cache_state = (
        id(gmap),
        getattr(gmap, "step", 0),
        len(getattr(gmap, "warps", ())),
        len(getattr(gmap, "merged_into", {})),
        id(getattr(gmap, "_seg_index_cache", None)),
    )
    if _ROUTE_CACHE.get("state") != cache_state:
        _ROUTE_CACHE.clear()
        _ROUTE_CACHE["state"] = cache_state
        _ROUTE_CACHE["walked"] = {}
        _ROUTE_CACHE["paths"] = {}
    walked: Dict[int, set] = _ROUTE_CACHE["walked"]
    seg_cache: Dict[Tuple[int, Cell, Optional[Cell]], Optional[Tuple[int, List[Tuple[str, str]]]]] = _ROUTE_CACHE["paths"]
    exits, order = _exits(gmap), itertools.count()
    heap = [(0, next(order), gmap.segment, gmap.pos, [])]
    settled = set()
    while heap:
        cost, _, segment, cell, hops = heapq.heappop(heap)
        if (segment, cell) in settled:
            continue
        settled.add((segment, cell))
        if segment in targets:
            return {"hops": hops, "cost": cost}
        if segment not in walked:
            walked[segment] = walked_squares(gmap, segment)
        for e in exits.get(segment, []):
            if (e["to"], e["arrive"]) in settled:
                continue
            if hops and e["to"] == hops[-1]["from"] and (
                max(
                    abs(e["arrive"][0] - hops[-1]["depart"][0]),
                    abs(e["arrive"][1] - hops[-1]["depart"][1]),
                ) <= 2
                or max(
                    abs(e["depart"][0] - hops[-1]["arrive"][0]),
                    abs(e["depart"][1] - hops[-1]["arrive"][1]),
                ) <= 2
            ):
                continue
            goal = _snap(gmap, segment, e["depart"], walked[segment])
            key = (segment, cell, goal)
            if key not in seg_cache:
                seg_cache[key] = path_in_segment(gmap, segment, cell, goal, walked[segment]) if goal is not None else None
            found = seg_cache[key]
            if found is not None:
                e = dict(e, depart=goal)
            if found is None:
                walk, moves = UNMAPPED_PENALTY * (abs(e["depart"][0] - cell[0]) + abs(e["depart"][1] - cell[1])), None
            else:
                walk, moves = found
            heapq.heappush(heap, (cost + walk + 1, next(order), e["to"], e["arrive"],
                                  hops + [dict(e, start=cell, moves=moves)]))
    return None


def render_plan(gmap: GlobalMap, targets: Iterable[int], plan: Optional[Dict[str, Any]]) -> str:
    names = " or ".join(gmap.area_label(t) for t in sorted({gmap.resolve(t, (0, 0))[0] for t in targets}))
    if plan is None:
        return f"No way into {names} is known from here yet."
    hops = plan["hops"]
    if not hops:
        return f"You are already in {names}."
    areas = [gmap.area_label(hops[0]["from"], hops[0].get("start") or hops[0].get("depart"))] + [
        gmap.area_label(h["to"], h.get("arrive")) for h in hops
    ]
    lines = [f"Areas to pass through, in order: {' -> '.join(areas)} ({len(hops)} door(s))."]
    first = hops[0]
    first_to_label = gmap.area_label(first["to"], first.get("arrive"))
    dx, dy = first["depart"][0] - first["start"][0], first["depart"][1] - first["start"][1]
    through = (f"walk {first['direction']} through the door into {first_to_label}"
               if first["direction"] else f"go through the door into {first_to_label}")
    if first["moves"] is None:
        lines.append(f"Next: the way into {first_to_label} is from ({dx}, {dy}), but the squares between "
                     f"you and it are not all mapped yet; head that way, then {through}.")
    elif not first["moves"]:
        lines.append(f"Next: you are standing where you need to be; {through}.")
    else:
        lines.append(f"Next: go to ({dx}, {dy}) (x = steps right, y = steps up, from you), "
                     f"{len(first['moves'])} moves: {compress_moves(first['moves'])}; then {through}.")
    return "\n".join(lines)
