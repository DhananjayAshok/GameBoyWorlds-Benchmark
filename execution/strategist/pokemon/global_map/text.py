from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple

from .model import BLOCKED, LEDGE, LEDGE_LEFT, OCCUPIED, UNKNOWN, WALKABLE, is_door
from .render import segment_bounds
from .routes import blocked_target_cells, plan_route, render_plan

if TYPE_CHECKING:
    from .model import Cell, GlobalMap, MapCell


LEGEND = ('@ you   : walked (visited floor)   . unvisited walkable   # blocked   = ledge (jump down only)   '
          '< ledge (jump left only)   D door/stairs   i item ball   " tall grass   ~ water   n person   '
          '% not yet recognised   ? never seen')
SECTORS = ("east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east")


def glyph(c: Optional[MapCell], visited: bool = False) -> str:
    if c is None:
        return "?"
    tags = set(c.tags)
    if c.kind == OCCUPIED:
        return "n"
    if is_door(c):
        return "D"
    if "item" in tags:
        return "i"
    if "water" in tags:
        return "~"
    if c.kind == WALKABLE and "tall grass" in tags:
        return '"'
    if c.kind == WALKABLE:
        return ":" if visited else "."
    return {BLOCKED: "#", LEDGE: "=", LEDGE_LEFT: "<", UNKNOWN: "%"}.get(c.kind, "?")


MAX_WINDOW_SPAN = 61


def window_bounds(gmap: GlobalMap, rx: int = 12, ry: int = 7) -> Tuple[int, int, int, int]:
    px, py = gmap.pos
    bounds = segment_bounds(gmap, gmap.segment)
    if bounds is None:
        return px - rx, px + rx, py - ry, py + ry
    bx0, bx1, by0, by1 = bounds
    bx0, bx1 = min(bx0, px - 1), max(bx1, px + 1)
    by0, by1 = min(by0, py - 1), max(by1, py + 1)
    max_w = max(2 * rx + 1, MAX_WINDOW_SPAN)
    max_h = max(2 * ry + 1, MAX_WINDOW_SPAN)
    if bx1 - bx0 + 1 <= max_w:
        x0, x1 = bx0, bx1
    else:
        half_w = max_w // 2
        x0 = max(bx0, min(px - half_w, bx1 - max_w + 1))
        x1 = x0 + max_w - 1
    if by1 - by0 + 1 <= max_h:
        y0, y1 = by0, by1
    else:
        half_h = max_h // 2
        y0 = max(by0, min(py - half_h, by1 - max_h + 1))
        y1 = y0 + max_h - 1
    return x0, x1, y0, y1


def ascii_window(
    gmap: GlobalMap,
    rx: int = 12,
    ry: int = 7,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
) -> str:
    seg, (px, py) = gmap.current, gmap.pos
    visits = gmap.visits[gmap.segment] if 0 <= gmap.segment < len(gmap.visits) else {}
    blocked_targets = blocked_target_cells(gmap, gmap.segment, blocked_moves)
    x0, x1, y0, y1 = window_bounds(gmap, rx, ry)
    rows = []
    for y in range(y1, y0 - 1, -1):
        rows.append("".join(
            "@" if (x, y) == (px, py)
            else ("#" if (x, y) in blocked_targets else glyph(seg.get((x, y)), visited=visits.get((x, y), 0) > 0))
            for x in range(x0, x1 + 1)
        ))
    return "\n".join(rows)


def sector(dx: int, dy: int) -> str:
    import math
    return SECTORS[int(round(math.atan2(dy, dx) / (math.pi / 4))) % 8]


def blocked_moves_lines(
    gmap: GlobalMap,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
) -> List[str]:
    if not gmap.current:
        return []
    from .model import DIRECTIONS

    eff_moves = (
        gmap.segment_blocked_moves(gmap.segment, blocked_moves)
        if hasattr(gmap, "segment_blocked_moves")
        else (blocked_moves or {})
    )
    if not eff_moves:
        return []
    px, py = gmap.pos
    items = []
    for b_pos in sorted(eff_moves):
        dirs = [d for d in sorted(eff_moves[b_pos]) if d in DIRECTIONS]
        if not dirs:
            continue
        seen_d: List[str] = []
        for d in dirs:
            if d not in seen_d:
                seen_d.append(d)
        dx, dy = b_pos[0] - px, b_pos[1] - py
        here = " [HERE]" if (dx, dy) == (0, 0) else f" (relative ({dx}, {dy}) from you)"
        items.append(f"- at area coordinate {b_pos}{here}: blocked moving {', '.join(seen_d)}")
    if not items:
        return []
    return [
        "Blocked movement directions empirically recorded in this area "
        "(impassable wall/obstacle — never route through these coordinates/directions):",
        *items,
    ]


def _mapped_paths_from_start(
    gmap: GlobalMap,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
    local_kinds: Optional[Dict[Cell, str]] = None,
) -> Dict[Any, Any]:
    import heapq
    from execution.perception.pokemon.navigation import in_bounds
    from .model import DIRECTIONS
    from .routes import STEP_COSTS, walked_squares

    seg = gmap.current
    start = gmap.pos
    px, py = start
    walked = walked_squares(gmap, gmap.segment)
    eff_moves = (
        gmap.segment_blocked_moves(gmap.segment, blocked_moves)
        if hasattr(gmap, "segment_blocked_moves")
        else (blocked_moves or {})
    )
    blocked_targets = blocked_target_cells(gmap, gmap.segment, eff_moves)
    stat_npcs = gmap.stationary_npc_squares(gmap.segment) if hasattr(gmap, "stationary_npc_squares") else set()
    visits = gmap.visits[gmap.segment] if 0 <= gmap.segment < len(getattr(gmap, "visits", ())) else {}
    best: Dict[Tuple[Cell, Optional[str]], Tuple[int, int, int]] = {(start, None): (0, 0, 0)}
    previous_state: Dict[Tuple[Cell, Optional[str]], Optional[Tuple[Tuple[Cell, Optional[str]], str, str]]] = {
        (start, None): None
    }
    best_state_for_cell: Dict[Cell, Tuple[Tuple[int, int, int], Tuple[Cell, Optional[str]]]] = {
        start: ((0, 0, 0), (start, None))
    }
    counter = 0
    heap = [(0, 0, 0, 0, start, None)]
    while heap:
        cost, tie_pen, turns, _, cell, prev_dir = heapq.heappop(heap)
        state = (cell, prev_dir)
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
            if nxt in blocked_targets:
                continue
            if local_kinds is not None:
                rel = (nxt[0] - px, nxt[1] - py)
                if in_bounds(rel) and local_kinds.get(rel) == BLOCKED:
                    continue
            c = seg.get(nxt)
            if c is None:
                continue
            if (c.kind == LEDGE and direction == "down") or (c.kind == LEDGE_LEFT and direction == "left"):
                nxt, move, step = (nxt[0] + dx, nxt[1] + dy), "jump", 2
                if nxt in blocked_targets:
                    continue
                if local_kinds is not None:
                    rel_land = (nxt[0] - px, nxt[1] - py)
                    if in_bounds(rel_land) and local_kinds.get(rel_land) == BLOCKED:
                        continue
                landing = seg.get(nxt)
                if landing is None or landing.kind not in STEP_COSTS:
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
                best[next_state] = cand
                previous_state[next_state] = (state, direction, move)
                counter += 1
                heapq.heappush(heap, (cand[0], cand[1], cand[2], counter, nxt, direction))
            if nxt not in best_state_for_cell or cand < best_state_for_cell[nxt][0]:
                best_state_for_cell[nxt] = (cand, next_state)
    previous: Dict[Any, Any] = {
        c: None if c == start else (previous_state[st][0][0], previous_state[st][1], previous_state[st][2])
        for c, (_, st) in best_state_for_cell.items()
    }
    previous["_state"] = previous_state
    previous["_best"] = best_state_for_cell
    return previous


def _reconstruct_moves(
    previous: Dict[Any, Any],
    goal: Cell,
) -> Optional[List[Tuple[str, str]]]:
    if goal not in previous:
        return None
    if "_state" in previous and "_best" in previous and goal in previous["_best"]:
        prev_st = previous["_state"]
        _, cur = previous["_best"][goal]
        moves_st: List[Tuple[str, str]] = []
        while prev_st.get(cur) is not None:
            parent_state, direction, move = prev_st[cur]
            moves_st.append((direction, move))
            cur = parent_state
        return moves_st[::-1]
    moves: List[Tuple[str, str]] = []
    cell = goal
    while previous[cell] is not None:
        parent, direction, move = previous[cell]
        moves.append((direction, move))
        cell = parent
    return moves[::-1]


def project_route_next_leg(
    gmap: GlobalMap,
    moves: Optional[List[Tuple[str, str]]],
    local_kinds: Optional[Dict[Cell, str]] = None,
    goal_rel: Optional[Cell] = None,
) -> Optional[str]:
    if not moves:
        return None
    from execution.perception.pokemon.navigation import (
        DIRECTIONS,
         edge_cells,
        filter_forward_edge_cells,
        filter_open_lane_edge_cells,
        in_bounds,
        shortest_path,
    )

    seg = gmap.current if gmap is not None else {}
    px, py = (gmap.pos if (gmap is not None and getattr(gmap, "pos", None) is not None) else (0, 0))
    stat_npcs = (
        gmap.stationary_npc_squares(gmap.segment)
        if (gmap is not None and hasattr(gmap, "stationary_npc_squares"))
        else set()
    )
    cur: Cell = (0, 0)
    for d, m in moves:
        if d not in DIRECTIONS:
            break
        dx, dy = DIRECTIONS[d]
        step = 2 if m == "jump" else 1
        nxt = (cur[0] + dx * step, cur[1] + dy * step)
        if not in_bounds(nxt):
            exit_cell = cur
            if local_kinds is not None:
                d_edge = edge_cells(local_kinds, d)
                if d_edge and (
                    exit_cell not in d_edge
                    or shortest_path(local_kinds, (0, 0), [exit_cell]) is None
                ):
                    open_c = filter_open_lane_edge_cells(
                        filter_forward_edge_cells(d_edge, d), d, local_kinds, gmap
                    ) or d_edge
                    reachable_c = [
                        c for c in open_c if shortest_path(local_kinds, (0, 0), [c]) is not None
                    ] or open_c
                    axis = 0 if d in ("up", "down") else 1
                    exit_cell = min(reachable_c, key=lambda c: (abs(c[axis] - cur[axis]), abs(c[axis])))
            return f"MoveOff({d} via ({exit_cell[0]}, {exit_cell[1]}))"
        if local_kinds is not None and local_kinds.get(nxt) == BLOCKED:
            break
        if seg:
            abs_nxt = (px + nxt[0], py + nxt[1])
            mc = seg.get(abs_nxt)
            if ((mc is not None and mc.kind == OCCUPIED) or abs_nxt in stat_npcs) and nxt != goal_rel:
                break
        cur = nxt
    target = goal_rel if (goal_rel is not None and in_bounds(goal_rel)) else cur
    if target != (0, 0) and in_bounds(target):
        return f"MoveTo(({target[0]}, {target[1]}))"
    return None


def classify_frontier_cells(
    gmap: GlobalMap,
    frontier_cells: Optional[Iterable[Cell]] = None,
    previous: Optional[Dict[Any, Any]] = None,
    segment: Optional[int] = None,
) -> Dict[Cell, Dict[str, Any]]:
    from collections import deque
    from .model import DIRECTIONS

    si = gmap.resolve(gmap.segment if segment is None else segment, (0, 0))[0]
    seg = gmap.segments[si] if 0 <= si < len(gmap.segments) else {}
    is_outdoor = gmap.info(si).kind == "outdoors"
    multi_loc = bool(
        is_outdoor
        and hasattr(gmap, "has_multiple_outdoor_localities")
        and gmap.has_multiple_outdoor_localities(si)
    )
    raw_cells = list(gmap.frontier(si) if frontier_cells is None else frontier_cells)
    if previous is None and gmap.resolve(gmap.segment, (0, 0))[0] == si:
        previous = _mapped_paths_from_start(gmap)
    fset = set(raw_cells)
    seen = set()
    world = ((min(c[0] for c in seg), max(c[0] for c in seg), min(c[1] for c in seg), max(c[1] for c in seg))
             if seg else (0, 0, 0, 0))
    cell_meta: Dict[Cell, Dict[str, Any]] = {}
    for f in sorted(fset):
        if f in seen:
            continue
        comp: List[Cell] = []
        q = deque([f])
        seen.add(f)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    if (ox, oy) == (0, 0):
                        continue
                    nb = (cur[0] + ox, cur[1] + oy)
                    if nb in fset and nb not in seen:
                        seen.add(nb)
                        q.append(nb)
        if not is_outdoor:
            loc = gmap.area_label(si)
            for c in comp:
                cell_meta[c] = {
                    "frontier_kind": "corridor_frontier",
                    "cluster_size": len(comp),
                    "locality": loc,
                    "near_sign": False,
                    "has_jump": False,
                }
            continue
        open_dirs = set()
        has_jump = False
        for c in comp:
            if previous is not None:
                m_c = _reconstruct_moves(previous, c)
                if m_c and any(m == "jump" for _, m in m_c):
                    has_jump = True
            for d_name, (dx, dy) in DIRECTIONS.items():
                if (c[0] + dx, c[1] + dy) not in seg:
                    open_dirs.add(d_name)
        near_sign = any(
            seg.get((c[0] + ox, c[1] + oy)) is not None and "sign" in seg[(c[0] + ox, c[1] + oy)].tags
            for c in comp
            for ox in range(-3, 4)
            for oy in range(-3, 4)
        )
        xs = [c[0] for c in comp]
        ys = [c[1] for c in comp]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        flanked_both_sides = False
        if len(open_dirs) == 1:
            d0 = next(iter(open_dirs))
            if d0 in ("left", "right"):
                top_blocked = any(
                    seg.get((x, max_y + dy)) is not None
                    and (
                        seg[(x, max_y + dy)].kind in (BLOCKED, LEDGE, LEDGE_LEFT)
                        or "water" in seg[(x, max_y + dy)].tags
                    )
                    for x in range(min_x, max_x + 1)
                    for dy in (1, 2)
                )
                bot_blocked = any(
                    seg.get((x, min_y - dy)) is not None
                    and (
                        seg[(x, min_y - dy)].kind in (BLOCKED, LEDGE, LEDGE_LEFT)
                        or "water" in seg[(x, min_y - dy)].tags
                    )
                    for x in range(min_x, max_x + 1)
                    for dy in (1, 2)
                )
                flanked_both_sides = top_blocked and bot_blocked
            else:
                left_blocked = any(
                    seg.get((min_x - dx, y)) is not None
                    and (
                        seg[(min_x - dx, y)].kind in (BLOCKED, LEDGE, LEDGE_LEFT)
                        or "water" in seg[(min_x - dx, y)].tags
                    )
                    for y in range(min_y, max_y + 1)
                    for dx in (1, 2)
                )
                right_blocked = any(
                    seg.get((max_x + dx, y)) is not None
                    and (
                        seg[(max_x + dx, y)].kind in (BLOCKED, LEDGE, LEDGE_LEFT)
                        or "water" in seg[(max_x + dx, y)].tags
                    )
                    for y in range(min_y, max_y + 1)
                    for dx in (1, 2)
                )
                flanked_both_sides = left_blocked and right_blocked
        is_pocket = (
            len(comp) <= 2
            and len(open_dirs) == 1
            and not near_sign
            and not has_jump
            and (len(comp) == 1 or flanked_both_sides)
        )
        on_world_edge = near_sign or any(
            c[0] - world[0] <= EXIT_EDGE_REACH or world[1] - c[0] <= EXIT_EDGE_REACH
            or c[1] - world[2] <= EXIT_EDGE_REACH or world[3] - c[1] <= EXIT_EDGE_REACH
            for c in comp
        )
        if on_world_edge and len(comp) >= 2:
            is_pocket = False
        f_kind = "local_pocket" if is_pocket else "road_or_corridor_exit" if on_world_edge else "interior_frontier"
        tried = max((gmap.exit_tries.get(exit_key(si, c), 0) for c in comp), default=0)
        for c in comp:
            loc = gmap.area_label(si, c) if multi_loc else gmap.area_label(si)
            cell_meta[c] = {
                "frontier_kind": f_kind,
                "cluster_size": len(comp),
                "locality": loc,
                "near_sign": near_sign,
                "has_jump": has_jump,
                "tried": tried,
            }
    return cell_meta


EXIT_EDGE_REACH = 1
EXIT_BUCKET = 4
EXIT_TRIES_LIMIT = 2


def untried_object_lines(gmap: GlobalMap, register: bool = False) -> List[str]:
    if gmap.is_indoor_building_segment(gmap.segment) or any(
            door["leads_to"] is None for door in gmap.reachable_door_list()):
        return []
    cells = gmap.untried_objects(register=register)
    if not cells:
        return []
    px, py = gmap.pos
    spots = ", ".join(f"({x - px}, {y - py})" for x, y in cells)
    return [f"Before treating this area as a dead end: {len(cells)} object(s) beside the walkable ground look unlike "
            f"anything else here and nobody has pressed A on them yet, at {spots} (x = steps right, y = steps up from "
            f"the player). Stand next to each, face it and press A; a hole, a crack, a switch or an odd rock can be "
            f"the way on."]


def exit_key(segment: int, cell: Cell) -> Tuple[int, int, int]:
    return segment, cell[0] // EXIT_BUCKET, cell[1] // EXIT_BUCKET


def frontier_rank(target: Dict[str, Any]) -> int:
    kind = target.get("frontier_kind")
    if kind == "road_or_corridor_exit":
        return 3 if target.get("tried", 0) >= EXIT_TRIES_LIMIT else 0
    return 2 if kind == "local_pocket" else 1


def frontier_tag(target: Dict[str, Any]) -> str:
    kind = target.get("frontier_kind")
    if kind == "road_or_corridor_exit":
        tried = target.get("tried", 0)
        return (" [way out of the mapped area]" if not tried else
                f" [way out of the mapped area; approached {tried} time(s) without reaching anywhere new]")
    return " [narrow local pocket]" if kind == "local_pocket" else " [gap inside the mapped area]"


def current_locality_has_active_targets(
    gmap: GlobalMap,
    segment: Optional[int] = None,
    cell_meta: Optional[Dict[Cell, Dict[str, Any]]] = None,
) -> bool:
    si = gmap.resolve(gmap.segment if segment is None else segment, (0, 0))[0]
    if gmap.info(si).kind != "outdoors":
        return False
    if not (hasattr(gmap, "has_multiple_outdoor_localities") and gmap.has_multiple_outdoor_localities(si)):
        return False
    pos = gmap.pos if gmap.resolve(gmap.segment, (0, 0))[0] == si else None
    here_loc = gmap.area_label(si, pos)
    for d in gmap.reachable_door_list(si):
        cells = d.get("cells") or []
        if not cells or gmap.area_label(si, cells[0]) != here_loc:
            continue
        lt = d.get("leads_to")
        if lt is None:
            return True
        if gmap.resolve(lt, (0, 0))[0] != si and not gmap.branch_exploration(si, lt)["exhausted"]:
            return True
    if cell_meta is None:
        cell_meta = classify_frontier_cells(gmap, segment=si)
    return any(m.get("locality") == here_loc and frontier_rank(m) == 0 for m in cell_meta.values())


def frontier_targets(
    gmap: GlobalMap,
    local_kinds: Optional[Dict[Cell, str]] = None,
    limit: int = 8,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
    include_other_localities: bool = False,
) -> Tuple[List[Dict[str, Any]], Counter]:
    # dx, dy are relative to the player: x right, y up
    from execution.perception.pokemon.navigation import shortest_path, in_bounds
    from .routes import compress_moves

    px, py = gmap.pos
    si = gmap.resolve(gmap.segment, (0, 0))[0]
    multi_loc = bool(
        gmap.info(si).kind == "outdoors"
        and hasattr(gmap, "has_multiple_outdoor_localities")
        and gmap.has_multiple_outdoor_localities(si)
    )
    here_loc = gmap.area_label(si, gmap.pos) if multi_loc else gmap.area_label(si)
    previous = _mapped_paths_from_start(gmap, blocked_moves=blocked_moves, local_kinds=local_kinds)
    raw_frontiers = list(gmap.frontier())
    cell_meta = classify_frontier_cells(gmap, raw_frontiers, previous=previous, segment=si)
    suppress_prior = (
        multi_loc
        and not include_other_localities
        and current_locality_has_active_targets(gmap, si, cell_meta=cell_meta)
    )
    mass: Counter = Counter()
    nearest: Dict[str, Dict[str, Any]] = {}

    def order(t: Dict[str, Any]) -> Tuple[Any, ...]:
        return (t["path_steps"] is None, t["locality"] != here_loc, frontier_rank(t),
                t["path_steps"] or t["steps"], t["steps"])

    for g in raw_frontiers:
        dx, dy = g[0] - px, g[1] - py
        if (dx, dy) == (0, 0):
            continue
        meta = cell_meta.get(
            g,
            {
                "frontier_kind": "road_or_corridor_exit",
                "cluster_size": 1,
                "locality": here_loc,
                "near_sign": False,
                "has_jump": False,
            },
        )
        if suppress_prior and meta["locality"] != here_loc:
            continue
        on_screen = local_kinds is not None and in_bounds((dx, dy))
        if on_screen and shortest_path(local_kinds, (0, 0), [(dx, dy)]) is None:
            continue
        moves = _reconstruct_moves(previous, g)
        t = {
            "dx": dx,
            "dy": dy,
            "steps": abs(dx) + abs(dy),
            "sector": sector(dx, dy),
            "on_screen": on_screen,
            "path_steps": len(moves) if moves is not None else None,
            "path_moves": compress_moves(moves) if moves else None,
            "next_leg": project_route_next_leg(gmap, moves, local_kinds=local_kinds, goal_rel=(dx, dy)) if moves else None,
            "frontier_kind": meta["frontier_kind"],
            "cluster_size": meta["cluster_size"],
            "locality": meta["locality"],
            "near_sign": bool(meta.get("near_sign")),
            "has_jump": bool(meta.get("has_jump")),
            "tried": meta.get("tried", 0),
        }
        mass[t["sector"]] += 1
        cur = nearest.get(t["sector"])
        if cur is None or order(t) < order(cur):
            nearest[t["sector"]] = t
    return sorted(nearest.values(), key=order)[:limit], mass


def segment_ascii(gmap: GlobalMap, segment: int, mark: Optional[Cell] = None) -> str:
    seg, bounds = gmap.segments[segment], segment_bounds(gmap, segment)
    if bounds is None:
        return "(empty)"
    visits = gmap.visits[segment] if 0 <= segment < len(gmap.visits) else {}
    x0, x1, y0, y1 = bounds
    return "\n".join(
        "".join(
            "X" if (x, y) == mark
            else glyph(seg.get((x, y)), visited=visits.get((x, y), 0) > 0)
            for x in range(x0, x1 + 1)
        )
        for y in range(y1, y0 - 1, -1)
    )


def _door_text(gmap: GlobalMap, segment: int) -> str:
    doors = gmap.reachable_door_list(segment)
    leads = [gmap.area_label(d["leads_to"]) for d in doors if d["leads_to"] is not None]
    unentered = sum(1 for d in doors if d["leads_to"] is None)
    parts = [f"one to {name}" for name in leads] + ([f"{unentered} not entered yet"] if unentered else [])
    return ", ".join(parts) or "none known"


def route_lines(gmap: GlobalMap) -> List[str]:
    lines = []
    for r in gmap.routes:
        plan = plan_route(gmap, r["targets"])
        if plan is not None and plan.get("hops"):
            first_to = plan["hops"][0]["to"]
            if gmap.branch_exploration(gmap.segment, first_to)["exhausted"]:
                continue
        lines.append(f"Route you looked up to \"{r['request']}\":\n" + render_plan(gmap, r["targets"], plan))
    return lines


MAX_DOOR_LINES = 12


def _outdoor_town_door_context(
    gmap: GlobalMap,
    segment: Optional[int] = None,
    doors: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    si = gmap.segment if segment is None else segment
    si = gmap.resolve(si, (0, 0))[0]
    seg = gmap.segments[si] if 0 <= si < len(gmap.segments) else {}
    is_outdoor = gmap.info(si).kind == "outdoors"
    doors_list = list(doors) if doors is not None else gmap.reachable_door_list(si)
    if (
        is_outdoor
        and hasattr(gmap, "has_multiple_outdoor_localities")
        and gmap.has_multiple_outdoor_localities(si)
        and getattr(gmap, "pos", None) is not None
    ):
        here_loc = gmap.area_label(si, gmap.pos if gmap.resolve(gmap.segment, (0, 0))[0] == si else None)
        local_doors = [
            d for d in doors_list
            if d.get("cells") and gmap.area_label(si, d["cells"][0]) == here_loc
        ]
        if local_doors:
            doors_list = local_doors
    hub_cells: List[Cell] = []
    if is_outdoor and seg:
        for d in doors_list:
            lt = d.get("leads_to")
            cells = d.get("cells") or []
            if lt is not None:
                lname = (gmap.info(gmap.resolve(lt, (0, 0))[0]).name or "").lower()
                if "center" in lname or "gym" in lname:
                    hub_cells.extend(cells)
            else:
                for dc in cells:
                    for ox in range(-3, 4):
                        for oy in range(-1, 2):
                            nb = (dc[0] + ox, dc[1] + oy)
                            c = seg.get(nb)
                            if c is not None and "sign" in c.tags and hasattr(gmap, "cell_facility_sign_label"):
                                lbl = gmap.cell_facility_sign_label(si, nb)
                                if lbl in ("Pokémon Center sign", "Gym sign"):
                                    hub_cells.append(dc)
    town_doors: List[Dict[str, Any]] = []
    for d in doors_list:
        cells = d.get("cells") or []
        if not cells:
            continue
        c0 = cells[0]
        if not hub_cells or min(abs(c0[0] - hc[0]) + abs(c0[1] - hc[1]) for hc in hub_cells) <= 35:
            town_doors.append(d)
    if not town_doors:
        town_doors = list(doors_list)
    town_ys = [c[1] for d in town_doors for c in (d.get("cells") or [])] or [0]
    town_xs = [c[0] for d in town_doors for c in (d.get("cells") or [])] or [0]
    return {
        "is_outdoor": is_outdoor,
        "hub_cells": hub_cells,
        "town_doors": town_doors,
        "min_ty": min(town_ys),
        "max_ty": max(town_ys),
        "min_tx": min(town_xs),
        "max_tx": max(town_xs),
    }


def _perimeter_road_exit_direction(
    gmap: GlobalMap,
    door_cells: List[Cell],
    ctx: Optional[Dict[str, Any]] = None,
    segment: Optional[int] = None,
) -> Optional[str]:
    if not door_cells:
        return None
    si = gmap.segment if segment is None else segment
    si = gmap.resolve(si, (0, 0))[0]
    seg = gmap.segments[si] if 0 <= si < len(gmap.segments) else {}
    if not seg:
        return None
    if ctx is None:
        ctx = _outdoor_town_door_context(gmap, si)
    if not ctx.get("is_outdoor") or len(ctx.get("town_doors") or ()) < 4:
        return None
    c0 = door_cells[0]
    hub_cells = ctx.get("hub_cells") or []
    in_hub = not hub_cells or min(abs(c0[0] - hc[0]) + abs(c0[1] - hc[1]) for hc in hub_cells) <= 35
    if not in_hub:
        return None
    min_ty, max_ty = int(ctx["min_ty"]), int(ctx["max_ty"])
    min_tx, max_tx = int(ctx["min_tx"]), int(ctx["max_tx"])
    south_road = 0
    for step in range(1, 20):
        if any(
            seg.get((c0[0] + ox, c0[1] - step)) is not None
            and seg[(c0[0] + ox, c0[1] - step)].kind == WALKABLE
            for ox in (-1, 0, 1)
        ):
            south_road += 1
        else:
            break
    if c0[1] >= max_ty - 2 and max_ty - min_ty >= 12 and south_road >= 8:
        return "northern"
    is_side_gate = len(door_cells) >= 2 and any(c[1] != c0[1] for c in door_cells)
    if c0[0] <= min_tx + 2 and max_tx - min_tx >= 12 and is_side_gate:
        return "western"
    if c0[0] >= max_tx - 2 and max_tx - min_tx >= 12 and is_side_gate:
        return "eastern"
    return None


def _door_priority_tier(
    gmap: GlobalMap,
    leads_to: Optional[int],
    door_cells: List[Cell],
    cues: str,
    ctx: Dict[str, Any],
    segment: Optional[int] = None,
) -> int:
    si = gmap.segment if segment is None else segment
    si = gmap.resolve(si, (0, 0))[0]
    if not ctx.get("is_outdoor"):
        if leads_to is None:
            return 0
        branch = gmap.branch_exploration(si, leads_to)
        return 2 if branch["exhausted"] else 1
    c0 = door_cells[0] if door_cells else (0, 0)
    hub_cells = ctx.get("hub_cells") or []
    in_hub = not hub_cells or min(abs(c0[0] - hc[0]) + abs(c0[1] - hc[1]) for hc in hub_cells) <= 35
    if leads_to is None:
        if "perimeter road exit/gatehouse candidate" in cues:
            return 0
        if any(lbl in cues for lbl in ("Poké Mart sign", "Pokémon Center sign", "Gym sign")):
            return 0
        if "sign" in cues and in_hub:
            return 1
        if in_hub:
            return 2
        return 3
    branch = gmap.branch_exploration(si, leads_to)
    if branch["exhausted"]:
        return 5
    target_seg = gmap.resolve(leads_to, (0, 0))[0]
    is_local_building = (
        gmap.info(target_seg).kind not in ("outdoors", "cave")
        and len(branch.get("segments", ())) <= 6
    )
    if is_local_building:
        if int(branch.get("unentered_doors", 0) or 0) > 0:
            return 1
        if (
            int(branch.get("frontiers", 0) or 0) > 0
            or int(branch.get("untalked_people", 0) or 0) > 0
            or int(branch.get("uncollected_items", 0) or 0) > 0
        ):
            return 2
    return 4


def _obstacle_detour_info(
    gmap: GlobalMap,
    goal_cell: Cell,
    local_kinds: Optional[Dict[Cell, str]] = None,
    reached: Optional[Dict[Cell, Optional[Tuple[Cell, str, str]]]] = None,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
) -> Optional[Dict[str, Any]]:
    from collections import deque
    import heapq
    from execution.perception.pokemon.navigation import in_bounds, shortest_path
    from .model import DIRECTIONS
    from .routes import compress_moves

    seg = gmap.current
    px, py = gmap.pos
    start = (px, py)
    if not seg or start == goal_cell:
        return None
    eff_moves = (
        gmap.segment_blocked_moves(gmap.segment, blocked_moves)
        if hasattr(gmap, "segment_blocked_moves")
        else (blocked_moves or {})
    )
    if reached is None:
        reached = _mapped_paths_from_start(gmap, blocked_moves=eff_moves)
    blocked_targets = blocked_target_cells(gmap, gmap.segment, eff_moves)

    on_screen_reached = {start}
    if local_kinds is not None:
        queue = deque([(0, 0)])
        seen_local = {(0, 0)}
        while queue:
            lx, ly = queue.popleft()
            on_screen_reached.add((px + lx, py + ly))
            for ox, oy in DIRECTIONS.values():
                nl = (lx + ox, ly + oy)
                if in_bounds(nl) and nl not in seen_local and local_kinds.get(nl) == WALKABLE:
                    seen_local.add(nl)
                    queue.append(nl)
    effective_reached = set(reached) | on_screen_reached
    frontier_set = set(gmap.frontier(gmap.segment)) | on_screen_reached

    def kind_at(g: Cell) -> str:
        if g in blocked_targets and g != goal_cell:
            return BLOCKED
        if local_kinds is not None:
            lx, ly = g[0] - px, g[1] - py
            if in_bounds((lx, ly)):
                return local_kinds.get((lx, ly), BLOCKED)
        c = seg.get(g)
        return c.kind if c is not None else "unexplored"

    walkable_approaches = [
        (goal_cell[0] + ox, goal_cell[1] + oy)
        for ox, oy in DIRECTIONS.values()
        if kind_at((goal_cell[0] + ox, goal_cell[1] + oy)) == WALKABLE
    ]
    targets = set(walkable_approaches) if walkable_approaches else {goal_cell}
    xs = [g[0] for g in seg] + [start[0], goal_cell[0]]
    ys = [g[1] for g in seg] + [start[1], goal_cell[1]]
    x_min, x_max = min(xs) - 4, max(xs) + 4
    y_min, y_max = min(ys) - 4, max(ys) + 4

    best: Dict[Cell, int] = {start: 0}
    prev: Dict[Cell, Optional[Tuple[Cell, str]]] = {start: None}
    heap = [(0, start)]
    while heap:
        cost, cur = heapq.heappop(heap)
        if cur in targets:
            path: List[Tuple[str, Cell]] = []
            c = cur
            while prev[c] is not None:
                p, d = prev[c]
                path.append((d, c))
                c = p
            path.reverse()
            leave_edge: Optional[Tuple[str, Cell]] = None
            for i, (d, (gx, gy)) in enumerate(path):
                lx, ly = gx - px, gy - py
                if not in_bounds((lx, ly)):
                    prev_gx, prev_gy = start if i == 0 else path[i - 1][1]
                    leave_edge = (d, (prev_gx - px, prev_gy - py))
                    break
            exit_frontier = start
            for _, cell in path:
                if cell in effective_reached:
                    exit_frontier = cell
                else:
                    break
            frontier_rel: Optional[Cell] = None
            frontier_steps: Optional[int] = None
            frontier_moves: Optional[str] = None
            frontier_next_leg: Optional[str] = None
            if exit_frontier != start:
                frontier_rel = (exit_frontier[0] - px, exit_frontier[1] - py)
                m_list = None
                if exit_frontier in reached:
                    m_list = _reconstruct_moves(reached, exit_frontier)
                elif local_kinds is not None and in_bounds(frontier_rel):
                    sp = shortest_path(local_kinds, (0, 0), [frontier_rel])
                    if sp:
                        m_list = [(d, m) for d, m, _ in sp]
                if m_list:
                    frontier_steps = len(m_list)
                    frontier_moves = compress_moves(m_list)
                    frontier_next_leg = project_route_next_leg(
                        gmap, m_list, local_kinds=local_kinds, goal_rel=frontier_rel
                    )
            frontier_door_dist = abs(exit_frontier[0] - goal_cell[0]) + abs(exit_frontier[1] - goal_cell[1])
            if leave_edge is None and frontier_rel is None:
                return None
            return {
                "leave_edge": leave_edge,
                "frontier_rel": frontier_rel,
                "frontier_door_dist": frontier_door_dist,
                "frontier_steps": frontier_steps,
                "frontier_moves": frontier_moves,
                "frontier_next_leg": frontier_next_leg,
            }
        if cost > best[cur]:
            continue
        cur_blocked_dirs = set(eff_moves.get(cur, ())) if eff_moves else set()
        for d, (ox, oy) in DIRECTIONS.items():
            if d in cur_blocked_dirs:
                continue
            nxt = (cur[0] + ox, cur[1] + oy)
            if not (x_min <= nxt[0] <= x_max and y_min <= nxt[1] <= y_max):
                continue
            if walkable_approaches and nxt == goal_cell:
                continue
            k = kind_at(nxt)
            if nxt in effective_reached and k == WALKABLE:
                step_cost = 1
            elif nxt in targets or k in (WALKABLE, "unexplored", UNKNOWN):
                if cur in effective_reached and k == "unexplored" and cur not in frontier_set:
                    continue
                step_cost = 4
            else:
                continue
            if cost + step_cost < best.get(nxt, cost + step_cost + 1):
                best[nxt] = cost + step_cost
                prev[nxt] = (cur, d)
                heapq.heappush(heap, (cost + step_cost, nxt))
    return None


def _unentered_door_cues(
    gmap: GlobalMap,
    door_cells: List[Cell],
    ctx: Optional[Dict[str, Any]] = None,
) -> str:
    seg = gmap.current
    if not seg:
        return ""
    px, py = gmap.pos
    sign_cells = set()
    unmapped_above = False
    for dc in door_cells:
        if seg.get((dc[0], dc[1] + 1)) is None:
            unmapped_above = True
        for ox in range(-3, 4):
            for oy in range(-1, 2):
                if (ox, oy) == (0, 0):
                    continue
                nb = (dc[0] + ox, dc[1] + oy)
                c = seg.get(nb)
                if c is not None and "sign" in c.tags:
                    sign_cells.add(nb)
    cues = []
    perim_dir = _perimeter_road_exit_direction(gmap, door_cells, ctx=ctx)
    if perim_dir:
        cues.append(f"perimeter road exit/gatehouse candidate at {perim_dir} end of road")
    if sign_cells:
        nearest = min(sign_cells, key=lambda s: abs(s[0] - px) + abs(s[1] - py))
        facility_label = None
        if hasattr(gmap, "cell_facility_sign_label"):
            for sc in sorted(sign_cells, key=lambda s: abs(s[0] - px) + abs(s[1] - py)):
                facility_label = gmap.cell_facility_sign_label(gmap.segment, sc)
                if facility_label:
                    nearest = sc
                    break
        if facility_label:
            cues.append(f"adjacent {facility_label} at ({nearest[0] - px}, {nearest[1] - py})")
        else:
            cues.append(f"adjacent signpost at ({nearest[0] - px}, {nearest[1] - py})")
    elif hasattr(gmap, "door_facility_facade_label"):
        facade_label = gmap.door_facility_facade_label(gmap.segment, door_cells)
        if facade_label:
            cues.append(f"adjacent {facade_label}")
    if unmapped_above:
        cues.append("upper roof/facade above doorway not yet seen")
    return ("; " + "; ".join(cues)) if cues else ""


def _leads_to_description(
    gmap: GlobalMap,
    leads_to: int,
    door_cells: Optional[List[Cell]] = None,
) -> str:
    dest_pos = (
        gmap.door_destination_pos(gmap.segment, door_cells, leads_to)
        if hasattr(gmap, "door_destination_pos")
        else None
    )
    label = gmap.area_label(leads_to, dest_pos)
    target_seg = gmap.resolve(leads_to, (0, 0))[0]
    if hasattr(gmap, "is_entrance_ejected_segment") and gmap.is_entrance_ejected_segment(target_seg):
        return (
            f"leads to {label} (blocked at entrance by guard/refusal until prerequisite is met — "
            f"no reachable interior edges or people)"
        )
    branch = gmap.branch_exploration(gmap.segment, leads_to)
    if branch["exhausted"]:
        chain = [gmap.area_label(si) for si in branch["segments"]]
        if len(chain) > 1:
            return (
                f"leads to {label} -> {' -> '.join(chain[1:])} "
                f"(dead-end branch, fully explored — no unentered doors or unexplored exits)"
            )
        return f"leads to {label} (dead-end branch, fully explored — no unentered doors or unexplored exits)"
    target_seg = gmap.resolve(leads_to, (0, 0))[0]
    if gmap.info(target_seg).kind not in ("outdoors", "cave") and len(branch.get("segments", ())) <= 6:
        rem_parts = []
        f_cnt = int(branch.get("frontiers", 0) or 0)
        d_cnt = int(branch.get("unentered_doors", 0) or 0)
        p_cnt = int(branch.get("untalked_people", 0) or 0)
        i_cnt = int(branch.get("uncollected_items", 0) or 0)
        if f_cnt > 0:
            rem_parts.append(f"{f_cnt} unexplored edge square{'s' if f_cnt != 1 else ''}")
        if d_cnt > 0:
            rem_parts.append(f"{d_cnt} unentered door{'s' if d_cnt != 1 else ''}/stairs")
        if p_cnt > 0:
            rem_parts.append(f"{p_cnt} untalked-to {'person' if p_cnt == 1 else 'people'}")
        if i_cnt > 0:
            rem_parts.append(f"{i_cnt} uncollected item ball{'s' if i_cnt != 1 else ''}")
        if rem_parts:
            return f"leads to {label} (not fully explored: {', '.join(rem_parts)} inside)"
    cur_seg = gmap.resolve(gmap.segment, (0, 0))[0]
    if gmap.info(target_seg).kind not in ("outdoors", "cave") and not gmap.frontier(target_seg):
        t_doors = gmap.reachable_door_list(target_seg)
        if len(t_doors) == 2:
            d_from = [
                d for d in t_doors
                if d.get("leads_to") is not None and gmap.resolve(d["leads_to"], (0, 0))[0] == cur_seg and d.get("cells")
            ]
            d_to = [
                d for d in t_doors
                if d.get("leads_to") is not None and gmap.resolve(d["leads_to"], (0, 0))[0] != cur_seg and d.get("cells")
            ]
            if len(d_from) == 2 and not d_to and door_cells:
                c0 = door_cells[0]
                entry_idx = None
                for _, a, pa, b, pb in getattr(gmap, "warps", ()):
                    ra, rpa = gmap.resolve(a, pa)
                    rb, rpb = gmap.resolve(b, pb)
                    if ra == cur_seg and rb == target_seg and max(abs(rpa[0] - c0[0]), abs(rpa[1] - c0[1])) <= 2:
                        for idx, td in enumerate(t_doors):
                            if any(max(abs(rpb[0] - tc[0]), abs(rpb[1] - tc[1])) <= 2 for tc in td.get("cells", ())):
                                entry_idx = idx
                                break
                    elif rb == cur_seg and ra == target_seg and max(abs(rpb[0] - c0[0]), abs(rpb[1] - c0[1])) <= 2:
                        for idx, td in enumerate(t_doors):
                            if any(max(abs(rpa[0] - tc[0]), abs(rpa[1] - tc[1])) <= 2 for tc in td.get("cells", ())):
                                entry_idx = idx
                                break
                    if entry_idx is not None:
                        break
                if entry_idx is not None:
                    d_from = [t_doors[entry_idx]]
                    d_to = [t_doors[1 - entry_idx]]
            if len(d_from) == 1 and len(d_to) == 1:
                c_from = d_from[0]["cells"][0]
                c_to = d_to[0]["cells"][0]
                cdx, cdy = c_to[0] - c_from[0], c_to[1] - c_from[1]
                c_steps = abs(cdx) + abs(cdy)
                if 1 <= c_steps <= 14:
                    c_dir = (
                        ("right" if cdx > 0 else "left")
                        if abs(cdx) >= abs(cdy)
                        else ("up" if cdy > 0 else "down")
                    )
                    other_lbl = gmap.area_label(d_to[0]["leads_to"])
                    return (
                        f"leads to {label}, fully explored "
                        f"(pass-through corridor: {c_steps} moves {c_dir} across room to exit doorway -> {other_lbl})"
                    )
    if gmap.info(leads_to).explored is not None and not gmap.frontier(leads_to):
        return f"leads to {label}, fully explored"
    return f"leads to {label}"


def door_lines(
    gmap: GlobalMap,
    local_kinds: Optional[Dict[Cell, str]] = None,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
) -> List[str]:
    from execution.perception.pokemon.navigation import approach_cells, in_bounds, shortest_path
    from .routes import _snap, compress_moves, path_in_segment, walked_squares

    px, py = gmap.pos
    walked = walked_squares(gmap, gmap.segment)
    reached = _mapped_paths_from_start(gmap, blocked_moves=blocked_moves, local_kinds=local_kinds)
    raw_doors = gmap.reachable_door_list()
    ctx = _outdoor_town_door_context(gmap, gmap.segment, doors=raw_doors)
    doors = []
    for door in raw_doors:
        leads_to = door["leads_to"]
        if leads_to is not None and gmap.resolve(leads_to, (0, 0))[0] == gmap.segment:
            continue
        goal_cell = min(door["cells"], key=lambda g: abs(g[0] - px) + abs(g[1] - py))
        dx, dy = goal_cell[0] - px, goal_cell[1] - py
        snapped = _snap(gmap, gmap.segment, goal_cell, walked)
        found = (
            path_in_segment(gmap, gmap.segment, (px, py), snapped, walked, blocked_moves=blocked_moves)
            if snapped is not None
            else None
        )
        path_moves = compress_moves(found[1]) if (found is not None and found[1]) else None
        path_steps = len(found[1]) if found is not None else None
        on_screen_blocked = False
        if local_kinds is not None and in_bounds((dx, dy)) and (dx, dy) != (0, 0):
            goals = [(dx, dy)] if local_kinds.get((dx, dy)) == WALKABLE else list(approach_cells(local_kinds, (dx, dy)))
            if not goals or shortest_path(local_kinds, (0, 0), goals) is None:
                on_screen_blocked = True
        next_leg = (
            project_route_next_leg(
                gmap,
                found[1],
                local_kinds=local_kinds,
                goal_rel=None if on_screen_blocked else (dx, dy),
            )
            if (found is not None and found[1])
            else None
        )
        if on_screen_blocked and next_leg and next_leg.startswith("MoveTo("):
            next_leg = None
        detour_info = (
            _obstacle_detour_info(gmap, goal_cell, local_kinds, reached=reached, blocked_moves=blocked_moves)
            if (path_moves is None or on_screen_blocked)
            else None
        )
        cues = _unentered_door_cues(gmap, door["cells"], ctx=ctx) if leads_to is None else ""
        tier = _door_priority_tier(gmap, leads_to, door["cells"], cues, ctx, gmap.segment)
        doors.append((tier, abs(dx) + abs(dy), dx, dy, leads_to, path_steps, path_moves, next_leg, on_screen_blocked, detour_info, cues, door["cells"], goal_cell, None))
    cut_items = cuttable_obstacle_info(gmap, local_kinds=local_kinds, blocked_moves=blocked_moves)
    seen_door_goals = {d[12] for d in doors}
    for cit in cut_items:
        for ud in cit.get("unlocked_doors", ()):
            goal_cell = ud["goal_cell"]
            if goal_cell in seen_door_goals:
                continue
            seen_door_goals.add(goal_cell)
            dx, dy = ud["dx"], ud["dy"]
            cues = ud.get("cues") or ""
            tier = _door_priority_tier(gmap, None, ud["cells"], cues, ctx, gmap.segment)
            doors.append((tier, abs(dx) + abs(dy), dx, dy, None, None, None, None, False, None, cues, ud["cells"], goal_cell, cit))
    if not doors:
        return []
    here_loc = gmap.area_label(gmap.segment, gmap.pos)
    multi_loc = bool(hasattr(gmap, "has_multiple_outdoor_localities") and gmap.has_multiple_outdoor_localities(gmap.segment))
    suppress_prior = multi_loc and current_locality_has_active_targets(gmap, gmap.segment)
    if suppress_prior:
        filtered_doors = [
            d for d in doors
            if gmap.area_label(gmap.segment, d[12]) == here_loc
        ]
        if filtered_doors:
            doors = filtered_doors
    lines = ["Doors and stairs in this area (x = steps to the right, y = steps up, measured from you):"]
    for _tier, steps, dx, dy, leads_to, path_steps, path_moves, next_leg, on_screen_blocked, detour_info, cues, d_cells, goal_cell, cut_gate in sorted(
        doors,
        key=lambda d: (
            multi_loc and gmap.area_label(gmap.segment, d[12]) != here_loc,
            d[0],
            d[1],
            d[2],
            d[3],
        ),
    )[:MAX_DOOR_LINES]:
        d_loc = gmap.area_label(gmap.segment, goal_cell) if multi_loc else here_loc
        loc_tag = f", in {d_loc}" if (multi_loc and d_loc != here_loc) else ""
        behind = (_leads_to_description(gmap, leads_to, door_cells=d_cells)
                  if leads_to is not None else f"NOT entered yet{cues}")
        leg_note = f" [next on-screen leg: {next_leg}]" if next_leg else ""
        if path_moves:
            if on_screen_blocked:
                route_suffix = f" (separated by obstacle barrier on current screen — must route off screen first; mapped route, {path_steps} moves: {path_moves}{leg_note})"
            else:
                route_suffix = f" (mapped route, {path_steps} moves: {path_moves}{leg_note})"
        elif detour_info is not None:
            prefix = "separated by obstacle barrier on current screen — " if on_screen_blocked else ""
            parts = [f"{prefix}no direct mapped path yet"]
            f_rel = detour_info.get("frontier_rel")
            f_moves = detour_info.get("frontier_moves")
            f_steps = detour_info.get("frontier_steps")
            f_dist = detour_info.get("frontier_door_dist")
            f_leg = detour_info.get("frontier_next_leg")
            f_leg_note = f" [next on-screen leg: {f_leg}]" if f_leg else ""
            if f_rel is not None and f_moves:
                parts.append(
                    f"nearest reachable unexplored edge toward this door is {f_rel} "
                    f"({f_dist} step{'s' if f_dist != 1 else ''} from door; mapped route, {f_steps} moves: {f_moves}{f_leg_note})"
                )
            leave_edge = detour_info.get("leave_edge")
            if leave_edge is not None:
                d, edge_cell = leave_edge
                parts.append(f"shortest route around mapped obstacles leaves screen {d} via {edge_cell}")
            route_suffix = " (" + "; ".join(parts) + ")"
        elif cut_gate is not None:
            ba = cut_gate["best_approach"]
            a_leg_note = f" [next on-screen leg: {ba['next_leg']}]" if ba.get("next_leg") else ""
            a_route = (
                f"; mapped route to approach tile ({ba['dx']}, {ba['dy']}) [area ({ba['cell'][0]}, {ba['cell'][1]})], "
                f"{ba['path_steps']} moves: {ba['path_moves']}{a_leg_note}"
                if ba.get("path_moves")
                else (f"; currently standing at approach tile (0, 0) [area ({ba['cell'][0]}, {ba['cell'][1]})]" if ba.get("steps") == 0 else "")
            )
            route_suffix = (
                f" (gated behind cuttable tree/bush at ({cut_gate['dx']}, {cut_gate['dy']}) "
                f"[area ({cut_gate['pos'][0]}, {cut_gate['pos'][1]})] — stand at ({ba['dx']}, {ba['dy']}) "
                f"[area ({ba['cell'][0]}, {ba['cell'][1]})] facing {ba['face_dir']} and use CUT from the POKéMON menu{a_route})"
            )
        elif on_screen_blocked:
            route_suffix = " (separated by obstacle barrier on current screen — no direct mapped path yet)"
        else:
            route_suffix = ""
        lines.append(f"- ({dx}, {dy}) [area ({goal_cell[0]}, {goal_cell[1]}){loc_tag}], {steps} steps {sector(dx, dy) if steps else 'here'}: {behind}{route_suffix}")
    return lines


def traversed_walkway_info(
    gmap: GlobalMap,
    local_kinds: Optional[Dict[Cell, str]] = None,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
) -> List[Dict[str, Any]]:
    from .model import DIRECTIONS
    from .routes import compress_moves

    if not gmap.current or not hasattr(gmap, "_is_traversed_dark_walkway_cell"):
        return []
    cur_seg, (px, py) = gmap.resolve(gmap.segment, gmap.pos)
    seg = gmap.segments[cur_seg] if 0 <= cur_seg < len(gmap.segments) else gmap.current
    visits_here = gmap.visits[cur_seg] if 0 <= cur_seg < len(getattr(gmap, "visits", ())) else {}
    dark_visited = {
        pos
        for pos, cnt in visits_here.items()
        if cnt > 0
        and seg.get(pos) is not None
        and seg[pos].kind == WALKABLE
        and gmap._is_traversed_dark_walkway_cell(cur_seg, pos, seg.get(pos))
    }
    if len(dark_visited) < 3:
        return []
    platform_entries_set = set()
    for dpos in sorted(dark_visited):
        for ox, oy in DIRECTIONS.values():
            nb = (dpos[0] + ox, dpos[1] + oy)
            if nb not in dark_visited and visits_here.get(nb, 0) > 0:
                mc = seg.get(nb)
                if mc is not None and mc.kind == WALKABLE:
                    platform_entries_set.add(nb)
    platform_entries = sorted(platform_entries_set)
    if not platform_entries:
        return []
    endpoints: List[Tuple[Cell, Cell]] = []
    seen_targets = set()
    for pe in platform_entries:
        comp = {pe}
        queue = [pe]
        while queue:
            cur = queue.pop(0)
            for ox, oy in DIRECTIONS.values():
                nb = (cur[0] + ox, cur[1] + oy)
                if nb not in comp and nb not in dark_visited and visits_here.get(nb, 0) > 0:
                    if abs(nb[0] - pe[0]) + abs(nb[1] - pe[1]) <= 2:
                        mc = seg.get(nb)
                        if mc is not None and mc.kind == WALKABLE:
                            comp.add(nb)
                            queue.append(nb)
        best_c = pe
        comp_has_door = any(
            seg.get((c[0] + ox, c[1] + oy)) is not None and is_door(seg[(c[0] + ox, c[1] + oy)])
            for c in comp
            for ox in (-1, 0, 1)
            for oy in (-1, 0, 1)
        )
        if not comp_has_door:
            for c in sorted(comp):
                has_occ = any(
                    seg.get((c[0] + ox, c[1] + oy)) is not None and seg[(c[0] + ox, c[1] + oy)].kind == OCCUPIED
                    for ox, oy in DIRECTIONS.values()
                )
                if has_occ:
                    best_c = c
        if best_c not in seen_targets:
            seen_targets.add(best_c)
            endpoints.append((pe, best_c))
    previous = _mapped_paths_from_start(gmap, blocked_moves=blocked_moves, local_kinds=local_kinds)
    items: List[Dict[str, Any]] = []
    for pe, target_c in endpoints:
        if target_c == (px, py) or pe == (px, py):
            continue
        moves = _reconstruct_moves(previous, target_c)
        if not moves:
            continue
        cx, cy = px, py
        dark_cnt = 1 if (px, py) in dark_visited else 0
        for d, m in moves:
            dx_step, dy_step = DIRECTIONS[d]
            step = 2 if m == "jump" else 1
            cx, cy = cx + dx_step * step, cy + dy_step * step
            if (cx, cy) in dark_visited:
                dark_cnt += 1
        if dark_cnt == 0:
            continue
        dx, dy = target_c[0] - px, target_c[1] - py
        steps = abs(dx) + abs(dy)
        p_moves = compress_moves(moves)
        p_steps = len(moves)
        next_leg = project_route_next_leg(gmap, moves, local_kinds=local_kinds, goal_rel=(dx, dy))
        items.append({
            "entry": pe,
            "target": target_c,
            "dx": dx,
            "dy": dy,
            "steps": steps,
            "sector": sector(dx, dy) if steps else "here",
            "dark_steps": dark_cnt,
            "path_steps": p_steps,
            "path_moves": p_moves,
            "next_leg": next_leg,
        })
    items.sort(key=lambda it: (-it["dark_steps"], -it["path_steps"], it["steps"]))
    return items


def traversed_walkway_lines(
    gmap: GlobalMap,
    local_kinds: Optional[Dict[Cell, str]] = None,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
) -> List[str]:
    items = traversed_walkway_info(gmap, local_kinds=local_kinds, blocked_moves=blocked_moves)
    if not items:
        return []
    lines = [
        "Traversed walkway path across dark/invisible floor in this area "
        "(x = steps to the right, y = steps up, measured from you):"
    ]
    for it in items:
        tx, ty = it["target"]
        leg_note = f" [next on-screen leg: {it['next_leg']}]" if it.get("next_leg") else ""
        lines.append(
            f"- to ({it['dx']}, {it['dy']}) [area ({tx}, {ty})], {it['steps']} steps {it['sector']}: "
            f"mapped route ({it['path_steps']} moves): {it['path_moves']}{leg_note}"
        )
    return lines


def door_uses(gmap: GlobalMap, segment: int, cells) -> int:
    cells, count = set(cells), 0
    for _, a, pa, _, _ in gmap.warps:
        a, pa = gmap.resolve(a, pa)
        if a == segment and gmap._door_at(a, pa) in cells:
            count += 1
    return count


def entrance(gmap: GlobalMap, segment: int) -> Optional[Tuple[int, Cell]]:
    """The area and square the player last left to come into `segment` through a door."""
    segment = gmap.resolve(segment, (0, 0))[0]
    for _, a, pa, b, _ in reversed(gmap.warps):
        a, pa = gmap.resolve(a, pa)
        if gmap.resolve(b, (0, 0))[0] == segment and a != segment:
            return a, pa
    return None


def entrance_text(gmap: GlobalMap, segment: int) -> Optional[str]:
    came = entrance(gmap, segment)
    if came is None:
        return None
    source, pos = came
    door, name = gmap._door_at(source, pos), gmap.area_label(source)
    # Placed among the other doors there, not within the area's bounds, which other ground on the same map skews.
    others = [d["cells"][0] for d in gmap.door_list(source)
              if d["leads_to"] is None or gmap.resolve(d["leads_to"], (0, 0))[0] != source]
    if len(others) < 2:
        return f"a door in {name}, the only door found there so far"

    def third(value: int, low: int, high: int, names: Tuple[str, str]) -> str:
        if high == low:
            return ""
        t = (value - low) / (high - low)
        return names[0] if t < 1 / 3 else names[1] if t > 2 / 3 else ""

    ns = third(door[1], min(g[1] for g in others), max(g[1] for g in others), ("south", "north"))
    ew = third(door[0], min(g[0] for g in others), max(g[0] for g in others), ("west", "east"))
    where = "-".join(part for part in (ns, ew) if part) or "middle"
    return f"the {where} one of the {len(others)} doors found so far in {name}"


def elsewhere_lines(gmap: GlobalMap, groups: List[Dict[str, Any]]) -> List[str]:
    lines = []
    for i, g in enumerate(groups, 1):
        areas = []
        for si, plan in g["areas"]:
            n = len(gmap.frontier(si))
            reach = gmap.reachable_cells(si)
            u_doors = sum(1 for d in gmap.reachable_door_list(si, reach) if d.get("leads_to") is None)
            u_people = gmap._unexplored_indoor_people_count(si) if hasattr(gmap, "_unexplored_indoor_people_count") else 0
            parts = []
            if n > 0 or (u_doors == 0 and u_people == 0):
                parts.append(f"{n} unexplored edge square{'s' if n != 1 else ''}")
            if u_doors > 0:
                parts.append(f"{u_doors} unentered door{'s' if u_doors != 1 else ''}/stairs")
            if u_people > 0:
                parts.append(f"{u_people} untalked-to {'person' if u_people == 1 else 'people'}")
            edge = ", ".join(parts)
            target_label = (
                gmap.area_label(si, plan["hops"][-1].get("arrive"))
                if (plan and plan.get("hops"))
                else gmap.area_label(si)
            )
            if plan is None:
                areas.append(f"{target_label} ({edge})")
                continue
            chain = " -> ".join(
                [gmap.area_label(plan["hops"][0]["from"], plan["hops"][0].get("start") or plan["hops"][0].get("depart"))]
                + [gmap.area_label(h["to"], h.get("arrive")) for h in plan["hops"]]
            )
            areas.append(f"{target_label} ({edge}; {chain}, {len(plan['hops'])} door(s))")
        if g["plan"] is None:
            lines.append(f"{i}. No way there is known from here yet: " + "; ".join(areas) + ".")
            continue
        lines.append(f"{i}. " + "; ".join(areas) + ".")
        lines.append("   " + render_plan(gmap, [g["target"]], g["plan"]).splitlines()[-1])
    return lines


_CUTTABLE_TREE_DESC_RE = __import__("re").compile(r"\b(?:cuttable|tree|bush|shrub|sapling)\b", __import__("re").IGNORECASE)
_NON_GROUND_APPROACH_DESC_RE = __import__("re").compile(r"\b(?:hedge|fence|wall|tree|bush|barrier)\b", __import__("re").IGNORECASE)


def is_cuttable_obstacle_cell(
    gmap: GlobalMap,
    segment: int,
    cell: Cell,
    mc: Optional[MapCell] = None,
) -> bool:
    seg = gmap.segments[segment] if 0 <= segment < len(gmap.segments) else {}
    c = seg.get(cell) if mc is None else mc
    if c is None or c.kind != BLOCKED:
        return False
    tags = set(c.tags or ())
    if "interactable object" not in tags or bool(tags & {"npc", "item", "sign"}):
        return False
    lookup = getattr(gmap, "_tile_lookup", None) or {}
    if lookup and c.hashes:
        descs = [
            str(getattr(lookup.get(h), "description", "") or "")
            for h in c.hashes
            if h and h in lookup
        ]
        if any(_CUTTABLE_TREE_DESC_RE.search(d) for d in descs):
            return True
        if descs:
            return False
    return gmap.info(segment).kind == "outdoors" and "obstacle" not in tags


def cuttable_obstacle_info(
    gmap: GlobalMap,
    local_kinds: Optional[Dict[Cell, str]] = None,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
    segment: Optional[int] = None,
) -> List[Dict[str, Any]]:
    from collections import deque
    from execution.perception.pokemon.navigation import in_bounds, shortest_path
    from .model import DIRECTIONS
    from .routes import compress_moves, path_in_segment, walked_squares

    if not gmap.segments:
        return []
    si = gmap.segment if segment is None else segment
    si = gmap.resolve(si, (0, 0))[0]
    seg = gmap.segments[si] if 0 <= si < len(gmap.segments) else {}
    if not seg:
        return []
    cur_seg, (px, py) = (
        gmap.resolve(gmap.segment, gmap.pos)
        if getattr(gmap, "pos", None) is not None
        else (si, (0, 0))
    )
    if cur_seg != si:
        px, py = (0, 0)
    cuttable_cells = [
        pos for pos, mc in sorted(seg.items())
        if is_cuttable_obstacle_cell(gmap, si, pos, mc)
    ]
    if not cuttable_cells:
        return []
    reach = gmap.reachable_cells(si)
    walked = walked_squares(gmap, si)
    visits = gmap.visits[si] if 0 <= si < len(getattr(gmap, "visits", ())) else {}
    eff_moves = (
        gmap.segment_blocked_moves(si, blocked_moves)
        if hasattr(gmap, "segment_blocked_moves")
        else (blocked_moves or {})
    )
    blocked_targets = blocked_target_cells(gmap, si, eff_moves)
    lookup = getattr(gmap, "_tile_lookup", None) or {}
    cuttable_set = set(cuttable_cells)
    all_doors = gmap.door_list(si)
    reach_door_keys = {tuple(d["cells"]) for d in gmap.reachable_door_list(si, reach)}
    unreachable_unentered = [
        d for d in all_doors
        if tuple(d["cells"]) not in reach_door_keys and d.get("leads_to") is None and d.get("cells")
    ]
    ctx = _outdoor_town_door_context(gmap, si, doors=all_doors)

    items: List[Dict[str, Any]] = []
    for c_pos in cuttable_cells:
        approaches: List[Dict[str, Any]] = []
        for face_dir, (ox, oy) in (("down", (0, 1)), ("up", (0, -1)), ("right", (-1, 0)), ("left", (1, 0))):
            nb = (c_pos[0] + ox, c_pos[1] + oy)
            if nb in blocked_targets:
                continue
            nb_c = seg.get(nb)
            if nb_c is None or nb_c.kind != WALKABLE or (reach and nb not in reach):
                continue
            adx, ady = nb[0] - px, nb[1] - py
            if cur_seg == si and local_kinds is not None and in_bounds((adx, ady)):
                if local_kinds.get((adx, ady)) != WALKABLE:
                    continue
                if (adx, ady) != (0, 0) and shortest_path(local_kinds, (0, 0), [(adx, ady)]) is None:
                    continue
            found = (
                path_in_segment(gmap, si, (px, py), nb, walked, blocked_moves=eff_moves)
                if nb != (px, py)
                else (0, [])
            )
            p_steps = len(found[1]) if (found is not None and found[1]) else (0 if nb == (px, py) else None)
            p_moves = compress_moves(found[1]) if (found is not None and found[1]) else None
            next_leg = (
                project_route_next_leg(
                    gmap,
                    found[1],
                    local_kinds=local_kinds if cur_seg == si else None,
                    goal_rel=(adx, ady),
                )
                if (found is not None and found[1])
                else None
            )
            is_walked = visits.get(nb, 0) > 0 or (cur_seg == si and nb == (px, py))
            w_nbrs = sum(
                1 for nx_o, ny_o in DIRECTIONS.values()
                if seg.get((nb[0] + nx_o, nb[1] + ny_o)) is not None
                and seg[(nb[0] + nx_o, nb[1] + ny_o)].kind == WALKABLE
            )
            nb_descs = [
                str(getattr(lookup.get(h), "description", "") or "")
                for h in (nb_c.hashes or ())
                if h and h in lookup
            ]
            suspect_unwalked_hedge = (
                not is_walked
                and w_nbrs <= 1
                and any(_NON_GROUND_APPROACH_DESC_RE.search(d) for d in nb_descs)
            )
            approaches.append({
                "cell": nb,
                "dx": adx,
                "dy": ady,
                "steps": abs(adx) + abs(ady),
                "face_dir": face_dir,
                "is_walked": is_walked,
                "w_nbrs": w_nbrs,
                "suspect_unwalked_hedge": suspect_unwalked_hedge,
                "path_steps": p_steps,
                "path_moves": p_moves,
                "next_leg": next_leg,
            })
        if not approaches:
            continue
        approaches.sort(key=lambda a: (
            a["path_steps"] is None,
            a["suspect_unwalked_hedge"],
            not a["is_walked"] and a["w_nbrs"] <= 1,
            a["path_steps"] if a["path_steps"] is not None else a["steps"],
            a["steps"],
        ))
        unlocked_doors: List[Dict[str, Any]] = []
        if unreachable_unentered:
            q = deque([(c_pos, 0)])
            seen_bfs = {c_pos}
            while q:
                cur, dist = q.popleft()
                if dist > 20:
                    continue
                for dx_b, dy_b in DIRECTIONS.values():
                    nb = (cur[0] + dx_b, cur[1] + dy_b)
                    if nb in seen_bfs or nb in blocked_targets:
                        continue
                    mc_nb = seg.get(nb)
                    if mc_nb is not None and (
                        mc_nb.kind == WALKABLE or nb in cuttable_set or is_door(mc_nb)
                    ):
                        seen_bfs.add(nb)
                        q.append((nb, dist + 1))
                    elif mc_nb is None and dist < 8:
                        seen_bfs.add(nb)
                        q.append((nb, dist + 1))
            for ud in unreachable_unentered:
                if any(
                    dc in seen_bfs
                    or any((dc[0] + dx_d, dc[1] + dy_d) in seen_bfs for dx_d, dy_d in DIRECTIONS.values())
                    for dc in ud["cells"]
                ):
                    goal_cell = min(ud["cells"], key=lambda g: abs(g[0] - px) + abs(g[1] - py))
                    ddx, ddy = goal_cell[0] - px, goal_cell[1] - py
                    cues = _unentered_door_cues(gmap, ud["cells"], ctx=ctx)
                    unlocked_doors.append({
                        "cells": list(ud["cells"]),
                        "goal_cell": goal_cell,
                        "dx": ddx,
                        "dy": ddy,
                        "steps": abs(ddx) + abs(ddy),
                        "sector": sector(ddx, ddy) if (ddx or ddy) else "here",
                        "cues": cues,
                    })
        cdx, cdy = c_pos[0] - px, c_pos[1] - py
        csteps = abs(cdx) + abs(cdy)
        best_a = approaches[0]
        items.append({
            "pos": c_pos,
            "dx": cdx,
            "dy": cdy,
            "steps": csteps,
            "sector": sector(cdx, cdy) if csteps else "here",
            "best_approach": best_a,
            "approaches": approaches,
            "unlocked_doors": unlocked_doors,
        })
    here_loc = gmap.area_label(si, (px, py) if cur_seg == si else None)
    multi_loc = bool(
        gmap.info(si).kind == "outdoors"
        and hasattr(gmap, "has_multiple_outdoor_localities")
        and gmap.has_multiple_outdoor_localities(si)
    )
    if multi_loc and cur_seg == si and current_locality_has_active_targets(gmap, si):
        items = [
            it for it in items
            if gmap.area_label(si, it["pos"]) == here_loc
            or bool(it["unlocked_doors"])
            or it["steps"] <= 20
        ]
    items.sort(key=lambda it: (
        multi_loc and gmap.area_label(si, it["pos"]) != here_loc,
        not bool(it["unlocked_doors"]),
        it["best_approach"]["path_steps"] is None,
        it["best_approach"]["path_steps"] if it["best_approach"]["path_steps"] is not None else it["steps"],
        it["steps"],
    ))
    return items


def cuttable_obstacle_lines(
    gmap: GlobalMap,
    local_kinds: Optional[Dict[Cell, str]] = None,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
) -> List[str]:
    items = cuttable_obstacle_info(gmap, local_kinds=local_kinds, blocked_moves=blocked_moves)
    if not items:
        return []
    lines = [
        "Cuttable trees/bushes in this area (x = steps to the right, y = steps up, measured from you):"
    ]
    for it in items[:4]:
        cx, cy = it["pos"]
        ba = it["best_approach"]
        ax, ay = ba["cell"]
        leg_note = f" [next on-screen leg: {ba['next_leg']}]" if ba.get("next_leg") else ""
        if ba.get("path_moves"):
            route_note = f" (mapped route to approach tile ({ba['dx']}, {ba['dy']}), {ba['path_steps']} moves: {ba['path_moves']}{leg_note})"
        elif ba.get("steps") == 0:
            route_note = " (you are currently standing on this approach tile)"
        else:
            route_note = ""
        unlock_note = ""
        if it.get("unlocked_doors"):
            ud = it["unlocked_doors"][0]
            ugx, ugy = ud["goal_cell"]
            unlock_note = (
                f", blocking unentered door/stairs at ({ud['dx']}, {ud['dy']}) "
                f"[area ({ugx}, {ugy})]{ud.get('cues') or ''}"
            )
        lines.append(
            f"- ({it['dx']}, {it['dy']}) [area ({cx}, {cy})], {it['steps']} steps {it['sector']}: "
            f"cuttable tree/bush{unlock_note} — walkable approach tile at ({ba['dx']}, {ba['dy']}) "
            f"[area ({ax}, {ay})] (stand at ({ba['dx']}, {ba['dy']}) facing {ba['face_dir']} and use CUT "
            f"from the POKéMON menu){route_note}"
        )
    return lines
