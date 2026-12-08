from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple

from .routes import _snap, compress_moves, path_in_segment, plan_route, walked_squares
from .text import (LEGEND, _door_priority_tier, _mapped_paths_from_start, _obstacle_detour_info,
                   _outdoor_town_door_context, _unentered_door_cues, ascii_window, blocked_moves_lines,
                   current_locality_has_active_targets, cuttable_obstacle_lines, door_lines, elsewhere_lines,
                   frontier_tag, frontier_targets, project_route_next_leg, route_lines, sector,
                   traversed_walkway_lines, untried_object_lines)

if TYPE_CHECKING:
    from .model import Cell, GlobalMap

# Episodes without a new cell, or failed in a row, before the strategist is asked whether it is stuck.
STALE_EPISODES = 3
FAILURE_EPISODES = 3
# Episodes that reached no new place, whatever cells they added, before the same question is asked.
STALE_PLACE_EPISODES = 6
# Episodes exploration stays in charge once the strategist judges itself stuck.
EXPLORE_EPISODES = 3


def _segment_needs_elsewhere_exploration(gmap: GlobalMap, si: int) -> bool:
    if gmap.frontier(si):
        return True
    if gmap.info(si).kind in ("outdoors", "cave"):
        return False
    reach = gmap.reachable_cells(si)
    if any(d.get("leads_to") is None for d in gmap.reachable_door_list(si, reach)):
        return True
    if hasattr(gmap, "_unexplored_indoor_people_count") and gmap._unexplored_indoor_people_count(si) > 0:
        return True
    return False


def explore_elsewhere(gmap: GlobalMap) -> List[Dict[str, Any]]:
    groups: Dict[Any, Dict[str, Any]] = {}
    unreachable = []
    for si, seg in enumerate(gmap.segments):
        if not seg or si in gmap.merged_into or si == gmap.segment or not _segment_needs_elsewhere_exploration(gmap, si):
            continue
        plan = plan_route(gmap, [si])
        if plan is None or not plan["hops"]:
            unreachable.append(si)
            continue
        first = plan["hops"][0]
        group = groups.setdefault((first["depart"], first["to"]), {"plan": plan, "target": si, "areas": []})
        group["areas"].append((si, plan))
        if plan["cost"] < group["plan"]["cost"]:
            group["plan"], group["target"] = plan, si
    out = sorted(groups.values(), key=lambda g: g["plan"]["cost"])
    for g in out:
        g["areas"].sort(key=lambda a: a[1]["cost"])
    if unreachable:
        out.append({"plan": None, "target": None, "areas": [(si, None) for si in unreachable]})
    return out


def explore_text(
    gmap: GlobalMap,
    local_kinds: Optional[Dict[Cell, str]] = None,
    blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None,
) -> str:
    here, lines = gmap.area_label(gmap.segment, gmap.pos), []
    multi_loc = bool(hasattr(gmap, "has_multiple_outdoor_localities") and gmap.has_multiple_outdoor_localities(gmap.segment))
    lines += blocked_moves_lines(gmap, blocked_moves)
    lines += traversed_walkway_lines(gmap, local_kinds, blocked_moves=blocked_moves)
    lines += cuttable_obstacle_lines(gmap, local_kinds, blocked_moves=blocked_moves)
    frontier_cells = list(gmap.frontier())
    edge = len(frontier_cells)
    if not edge:
        lines += untried_object_lines(gmap)
    doors = gmap.reachable_door_list()
    unentered = sum(door["leads_to"] is None for door in doors)
    visits_here = gmap.visits[gmap.segment] if 0 <= gmap.segment < len(gmap.visits) else {}
    is_indoor_here = gmap.is_indoor_building_segment(gmap.segment) if hasattr(gmap, "is_indoor_building_segment") else (gmap.info(gmap.segment).kind == "building")
    untalked_here_cnt = (
        int(gmap._unexplored_indoor_people_count(gmap.segment))
        if hasattr(gmap, "_unexplored_indoor_people_count")
        else 0
    )
    is_completed_1door_here = (
        gmap.is_completed_single_door_room(gmap.segment)
        if hasattr(gmap, "is_completed_single_door_room")
        else (
            is_indoor_here
            and unentered == 0
            and len(doors) <= 1
            and untalked_here_cnt == 0
            and len(visits_here) > 1
            and len(gmap.current) >= 120
            and ("gym" not in here.lower() or (hasattr(gmap, "is_cleared_single_door_gym") and gmap.is_cleared_single_door_gym(gmap.segment)))
        )
    )
    if edge:
        if is_completed_1door_here:
            lines.append(
                f"- {here}, where you are: single-door dead-end room already checked (0 unentered interior doors/stairs, "
                f"all occupants spoken to; exit via the entrance door/mat to leave the building)."
            )
        elif is_indoor_here and unentered == 0 and len(doors) <= 1 and edge <= 16 and len(visits_here) > 1:
            lines.append(
                f"- {here}, where you are: {edge} unexplored edge square{'s' if edge != 1 else ''} "
                f"(no unentered doors/stairs in this room — reveal the room layout, talk to up to 2-3 nearby people/clerks "
                f"inside, and exit through the entrance door/stairs so this dead-end room is finished)."
            )
        elif is_indoor_here and unentered > 0:
            lines.append(
                f"- {here}, where you are: {edge} unexplored edge square{'s' if edge != 1 else ''} on this floor "
                f"(prioritize following the open corridor frontier on this floor before taking side staircases to other floors or optional side cabins)."
            )
        elif multi_loc:
            from collections import Counter as _Counter
            by_loc: _Counter = _Counter(gmap.area_label(gmap.segment, fc) for fc in frontier_cells)
            here_cnt = by_loc.get(here, 0)
            suppress_prior = current_locality_has_active_targets(gmap, gmap.segment)
            other_parts = [f"{cnt} in connected {loc}" for loc, cnt in by_loc.items() if loc != here and cnt > 0]
            if suppress_prior and here_cnt > 0:
                lines.append(f"- {here}, where you are: {here_cnt} unexplored edge square{'s' if here_cnt != 1 else ''}.")
            elif other_parts:
                lines.append(
                    f"- {here}, where you are: {here_cnt} unexplored edge square{'s' if here_cnt != 1 else ''} here "
                    f"(plus {', '.join(other_parts)}; {edge} total on contiguous outdoor map)."
                )
            else:
                lines.append(f"- {here}, where you are: {edge} unexplored edge square{'s' if edge != 1 else ''}.")
        else:
            lines.append(f"- {here}, where you are: {edge} unexplored edge square{'s' if edge != 1 else ''}.")
        targets, mass = frontier_targets(gmap, local_kinds, blocked_moves=blocked_moves)
        if targets:
            px, py = gmap.pos
            for t in targets:
                t_loc = gmap.area_label(gmap.segment, (px + t["dx"], py + t["dy"])) if multi_loc else here
                loc_tag = f" [in {t_loc}]" if (multi_loc and t_loc != here) else ""
                kind_tag = frontier_tag(t) if "frontier_kind" in t else ""
                leg_note = f" [next on-screen leg: {t['next_leg']}]" if t.get("next_leg") else ""
                route_note = f" (mapped route, {t['path_steps']} moves: {t['path_moves']}{leg_note})" if t.get("path_moves") else ""
                lines.append(f"  - nearest unexplored edge {t['sector']} at ({t['dx']}, {t['dy']}){loc_tag}{kind_tag}, {t['steps']} steps{route_note}")
            lines.append("  - most unexplored edge lies: " + ", ".join(f"{s} ({n} squares)" for s, n in mass.most_common(3)) + ".")
    if unentered:
        lines.append(f"- {here}, where you are: {unentered} door(s) or stairs not entered yet.")
        px, py = gmap.pos
        walked_here = walked_squares(gmap, gmap.segment)
        reached_here = _mapped_paths_from_start(gmap, blocked_moves=blocked_moves, local_kinds=local_kinds)
        ctx = _outdoor_town_door_context(gmap, gmap.segment, doors=doors)
        unentered_items = []
        for door in doors:
            if door.get("leads_to") is not None:
                continue
            goal_cell = min(door["cells"], key=lambda g: abs(g[0] - px) + abs(g[1] - py))
            dx, dy = goal_cell[0] - px, goal_cell[1] - py
            steps = abs(dx) + abs(dy)
            snapped = _snap(gmap, gmap.segment, goal_cell, walked_here)
            found = (
                path_in_segment(gmap, gmap.segment, (px, py), snapped, walked_here, blocked_moves=blocked_moves)
                if snapped is not None
                else None
            )
            p_moves = compress_moves(found[1]) if (found is not None and found[1]) else None
            p_steps = len(found[1]) if found is not None else None
            next_leg = (
                project_route_next_leg(gmap, found[1], local_kinds=local_kinds, goal_rel=(dx, dy))
                if (found is not None and found[1])
                else None
            )
            detour_info = (
                _obstacle_detour_info(gmap, goal_cell, local_kinds, reached=reached_here, blocked_moves=blocked_moves)
                if p_moves is None
                else None
            )
            cues = _unentered_door_cues(gmap, door["cells"], ctx=ctx)
            tier = _door_priority_tier(gmap, None, door["cells"], cues, ctx, gmap.segment)
            unentered_items.append((tier, steps, dx, dy, cues, p_steps, p_moves, next_leg, detour_info, goal_cell))
        for _tier, steps, dx, dy, cues, p_steps, p_moves, next_leg, detour_info, goal_cell in sorted(unentered_items, key=lambda x: x[:4])[:8]:
            d_loc = gmap.area_label(gmap.segment, goal_cell) if multi_loc else here
            loc_tag = f", in {d_loc}" if (multi_loc and d_loc != here) else ""
            leg_note = f" [next on-screen leg: {next_leg}]" if next_leg else ""
            if p_moves:
                route_note = f" (mapped route, {p_steps} moves: {p_moves}{leg_note})"
            elif detour_info is not None and detour_info.get("frontier_rel") is not None and detour_info.get("frontier_moves"):
                f_rel = detour_info["frontier_rel"]
                f_dist = detour_info.get("frontier_door_dist")
                f_steps = detour_info.get("frontier_steps")
                f_moves = detour_info.get("frontier_moves")
                f_leg = detour_info.get("frontier_next_leg")
                f_leg_note = f" [next on-screen leg: {f_leg}]" if f_leg else ""
                route_note = (
                    f" (no direct mapped path yet; nearest reachable unexplored edge toward this door is {f_rel}, "
                    f"{f_dist} step{'s' if f_dist != 1 else ''} from door; mapped route, {f_steps} moves: {f_moves}{f_leg_note})"
                )
            else:
                route_note = ""
            lines.append(
                f"  - unentered door/stairs at ({dx}, {dy}) [area ({goal_cell[0]}, {goal_cell[1]}){loc_tag}], {steps} steps {sector(dx, dy) if steps else 'here'}: "
                f"NOT entered yet{cues}{route_note}"
            )
    suppress_prior_doors = multi_loc and current_locality_has_active_targets(gmap, gmap.segment)
    for door in doors:
        leads_to = door["leads_to"]
        if leads_to is None or gmap.resolve(leads_to, (0, 0))[0] == gmap.segment:
            continue
        door_cell = door["cells"][0] if door.get("cells") else None
        door_here = gmap.area_label(gmap.segment, door_cell) if (multi_loc and door_cell is not None) else here
        branch = gmap.branch_exploration(gmap.segment, leads_to)
        if suppress_prior_doors and door_here != here and branch["exhausted"]:
            continue
        chain = " -> ".join(gmap.area_label(si) for si in branch["segments"])
        if branch["exhausted"]:
            lines.append(
                f"- Door/stairs in {door_here} leading to {chain}: dead-end branch, fully explored "
                f"(0 unexplored edges, 0 unentered doors)."
            )
        elif gmap.info(gmap.resolve(leads_to, (0, 0))[0]).kind not in ("outdoors", "cave") and len(branch.get("segments", ())) <= 6:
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
                lines.append(
                    f"- Door/stairs in {door_here} leading to {chain}: partially explored building branch "
                    f"({', '.join(rem_parts)} inside)."
                )
    groups = explore_elsewhere(gmap)
    if groups:
        lines.append("Other areas with unexplored edges, grouped by the way out of here:")
        lines += elsewhere_lines(gmap, groups)
    return "\n".join(lines) or "(none)"


def exploring(gmap: GlobalMap, episode: Optional[int]) -> bool:
    return episode is not None and gmap.exploring_until is not None and episode <= gmap.exploring_until


def keep_exploring(gmap: GlobalMap, until: int) -> None:
    gmap.exploring_until = until


def stuck_signs(gmap: GlobalMap, recent_episodes: Iterable[int], failure_streak: int) -> Optional[str]:
    stale = gmap.episodes_without_new_cells(list(recent_episodes))
    signs = []
    if stale >= STALE_EPISODES:
        signs.append(f"the last {stale} episodes found nothing new for your map")
    nowhere = gmap.episodes_without_new_place(list(recent_episodes))
    if nowhere >= STALE_PLACE_EPISODES and stale < STALE_EPISODES:
        signs.append(f"the last {nowhere} episodes reached no new place: the map only grew at its edges, so the "
                     "player is going round an area it already knows")
    if failure_streak >= FAILURE_EPISODES:
        signs.append(f"the last {failure_streak} episodes did not complete their task")
    return " and ".join(signs) if signs else None


def prompt_block(gmap: GlobalMap, recent_episodes: Iterable[int],
                 local_kinds: Optional[Dict[Cell, str]] = None,
                 explore: bool = False, episode: Optional[int] = None,
                 failed_tasks: Iterable[str] = (), busy: bool = False,
                 blocked_moves: Optional[Dict[Cell, Iterable[str]]] = None) -> Tuple[str, Optional[Dict[str, Any]]]:
    """The map section of the dispatch prompt and, when exploring, the target that overrides the task.
    Does not change the map: the caller applies override["until"] with `keep_exploring`.
    `busy`: the building survey already sets this episode's task, so exploring does not override it."""
    recent = list(recent_episodes)
    if episode is not None:
        gmap.offer_episode = episode
    stale = gmap.episodes_without_new_cells(recent)
    targets, mass = frontier_targets(gmap, local_kinds, blocked_moves=blocked_moves)
    import re
    here = gmap.info(gmap.segment)
    here_label = gmap.area_label(gmap.segment, gmap.pos)
    multi_loc = bool(hasattr(gmap, "has_multiple_outdoor_localities") and gmap.has_multiple_outdoor_localities(gmap.segment))
    raw_desc = gmap.place_description() if hasattr(gmap, "place_description") else here.description
    here_desc = raw_desc or ""
    if targets and here_desc:
        here_desc = re.sub(r"\bdead[-\s]+end\s+", "", here_desc, flags=re.IGNORECASE)
        here_desc = re.sub(r",\s*with\s+no\s+forward\s+exit\b[^.]*", "", here_desc, flags=re.IGNORECASE)
    lines = [f"You are in the area you named {gmap.place_label()}: {here_desc}"] if here.name else []
    if here.explored is not None and not targets:
        lines.append("You have fully explored this area: no edge of its map is left unexplored.")
    lines += [
        "MAP OF EVERYTHING YOU HAVE SEEN IN THIS AREA (north is up, one character per step):",
        ascii_window(gmap, blocked_moves=blocked_moves),
        "Legend: " + LEGEND,
        f"Squares mapped here: {len(gmap.current)} (in {gmap.n_areas} separate area(s) overall). "
        f"New squares found in the last episode: "
        f"{gmap.new_cells_by_episode.get(max(recent), 0) if recent else 0}; "
        f"episodes in a row with nothing new: {stale}.",
    ]
    lines += blocked_moves_lines(gmap, blocked_moves)
    lines += traversed_walkway_lines(gmap, local_kinds, blocked_moves=blocked_moves)
    lines += cuttable_obstacle_lines(gmap, local_kinds, blocked_moves=blocked_moves)
    lines += door_lines(gmap, local_kinds, blocked_moves=blocked_moves)
    lines += route_lines(gmap)
    if targets:
        px, py = gmap.pos
        lines.append("The nearest edge of the map you have NOT explored yet in each direction "
                     "(x = steps to the right, y = steps up, measured from you):")
        for t in targets:
            t_loc = gmap.area_label(gmap.segment, (px + t["dx"], py + t["dy"])) if multi_loc else here_label
            loc_tag = f" [in {t_loc}]" if (multi_loc and t_loc != here_label) else ""
            kind_tag = frontier_tag(t) if "frontier_kind" in t else ""
            where = "on screen, reachable" if t["on_screen"] else "off screen"
            leg_note = f" [next on-screen leg: {t['next_leg']}]" if t.get("next_leg") else ""
            if t.get("path_moves"):
                route_note = f"{where}; mapped route ({t['path_steps']} moves): {t['path_moves']}{leg_note}"
            elif t.get("path_steps") is None:
                route_note = f"{where}; no direct mapped path yet"
            else:
                route_note = where
            lines.append(f"- ({t['dx']}, {t['dy']}){loc_tag}{kind_tag}: {t['steps']} steps {t['sector']} ({route_note})")
        lines.append("Most unexplored edge lies: " +
                     ", ".join(f"{s} ({n} squares)" for s, n in mass.most_common(3)) + ".")
        doors_here = gmap.reachable_door_list()
        unentered_here = sum(d["leads_to"] is None for d in doors_here)
        edge_here = len(gmap.frontier())
        visits_here = gmap.visits[gmap.segment] if 0 <= gmap.segment < len(gmap.visits) else {}
        untalked_here = int(
            gmap._unexplored_indoor_people_count(gmap.segment)
            if hasattr(gmap, "_unexplored_indoor_people_count")
            else 0
        )
        nearest_dist = targets[0].get("path_steps") if targets[0].get("path_steps") is not None else targets[0].get("steps")
        is_indoor_here = gmap.is_indoor_building_segment(gmap.segment) if hasattr(gmap, "is_indoor_building_segment") else (here.kind == "building")
        is_compact_here = (
            gmap.is_compact_enclosed_room(gmap.segment)
            if hasattr(gmap, "is_compact_enclosed_room")
            else (edge_here <= 10)
        )
        if is_indoor_here and len(visits_here) <= 1 and len(doors_here) <= 2 and edge_here >= 1:
            if is_compact_here and unentered_here <= 1 and edge_here <= 12 and untalked_here <= 2:
                lines.append(
                    f"Important: You have just entered this small room/gatehouse at {gmap.pos} "
                    f"({edge_here} reachable unexplored edge square{'s' if edge_here != 1 else ''} remain off screen, nearest at "
                    f"({targets[0]['dx']}, {targets[0]['dy']}), {targets[0]['steps']} steps {targets[0]['sector']}). "
                    f"Task the player with walking into the room to reveal those unexplored edge squares, talking to the currently "
                    f"visible person(s) as well as any additional person or counter clerk in the room, and then exiting through the "
                    f"unentered outgoing doorway (if a second doorway is present or revealed in the room, such as the opposite exit "
                    f"of a gatehouse) or walking back to the entrance mat/door to leave the building in the same episode."
                )
            else:
                lines.append(
                    f"Important: You have just entered this building/room at {gmap.pos} and only the initial camera view has been mapped "
                    f"({edge_here} reachable unexplored edge square{'s' if edge_here != 1 else ''} remain off screen, nearest at "
                    f"({targets[0]['dx']}, {targets[0]['dy']}), {targets[0]['steps']} steps {targets[0]['sector']}). "
                    f"Upper walls, counters, elevators, staircases, or additional people may lie beyond those unexplored edges. "
                    f"Task the player with walking into the room to reveal the unexplored edges, talking to up to 2-3 nearby people or "
                    f"counter clerks inside, and if no unentered interior doorway or staircase is revealed inside, exiting back out the "
                    f"entrance door/mat."
                )
        elif (
            gmap.is_completed_single_door_room(gmap.segment)
            if hasattr(gmap, "is_completed_single_door_room")
            else (
                is_indoor_here
                and unentered_here == 0
                and len(doors_here) <= 1
                and untalked_here == 0
                and len(gmap.current) >= 120
                and (
                    "gym" not in (here.name or "").lower()
                    or (
                        hasattr(gmap, "is_cleared_single_door_gym")
                        and gmap.is_cleared_single_door_gym(gmap.segment)
                    )
                )
            )
        ):
            lines.append(
                "Important: This is a single-door dead-end room with 0 unentered interior doors/stairs and all required "
                "people inside already spoken to. Do not spend another episode sweeping remaining wall corners or flavor NPCs: "
                "task the player with walking directly to the exit mat/door to leave the building."
            )
        elif is_indoor_here and unentered_here >= 1 and len(doors_here) >= 2 and not is_compact_here:
            lines.append(
                f"Important: This indoor floor/corridor still has {edge_here} reachable unexplored corridor edge square{'s' if edge_here != 1 else ''} "
                f"(nearest at ({targets[0]['dx']}, {targets[0]['dy']}), {targets[0]['steps']} steps {targets[0]['sector']}). "
                f"Prioritize following the current floor's open corridor frontier to reveal where the main hallway leads before "
                f"taking an unentered staircase to a different floor or entering optional side rooms."
            )
        elif is_indoor_here and unentered_here <= 1 and len(doors_here) <= 2 and 1 <= edge_here <= 16 and nearest_dist is not None and nearest_dist <= 15:
            if is_compact_here and untalked_here <= 2 and edge_here <= 10:
                lines.append(
                    f"Important: Only {edge_here} reachable unexplored edge square{'s' if edge_here != 1 else ''} "
                    f"(nearest at ({targets[0]['dx']}, {targets[0]['dy']}), {targets[0]['steps']} steps {targets[0]['sector']}) "
                    f"and {untalked_here} untalked-to {'person' if untalked_here == 1 else 'people'} remain in this room. "
                    f"Task the player with finishing those remaining edge squares, talking to any remaining untalked-to people/clerk, "
                    f"and then exiting through the unentered outgoing doorway (if present/revealed) or the exit door/mat to leave the "
                    f"room in the same episode."
                )
            else:
                lines.append(
                    f"Important: Only {edge_here} reachable unexplored edge square{'s' if edge_here != 1 else ''} remain in this room "
                    f"(nearest at ({targets[0]['dx']}, {targets[0]['dy']}), {targets[0]['steps']} steps {targets[0]['sector']}) "
                    f"and there are no other unentered doors or stairs here. Before leaving this room through the exit door/stairs, "
                    f"finish revealing those remaining unexplored edge squares and talk to up to 2-3 nearby untalked-to people or "
                    f"counter clerks in this room, then exit back out the entrance door/mat."
                )
    else:
        lines.append("Every reachable edge of this area has been explored; the way on is a door, "
                     "stairs or a path you have not tried.")
        untried = untried_object_lines(gmap, register=True)
        if untried:
            lines.append("Important: " + untried[0] + " Task the player with doing that for these objects now, "
                         "before leaving this area or calling it a dead end.")
        doors_here = gmap.reachable_door_list()
        unentered_here = sum(d["leads_to"] is None for d in doors_here)
        untalked_here = int(
            gmap._unexplored_indoor_people_count(gmap.segment)
            if hasattr(gmap, "_unexplored_indoor_people_count")
            else 0
        )
        uncollected_items_here = int(
            gmap._uncollected_indoor_items_count(gmap.segment)
            if hasattr(gmap, "_uncollected_indoor_items_count")
            else 0
        )
        is_indoor_here = gmap.is_indoor_building_segment(gmap.segment) if hasattr(gmap, "is_indoor_building_segment") else (here.kind == "building")
        if is_indoor_here and unentered_here == 0 and len(doors_here) == 1 and 1 <= untalked_here <= 2:
            item_clause = " and collecting any uncollected item ball inside" if uncollected_items_here > 0 else ""
            lines.append(
                f"Important: All walls of this room are mapped with 0 unentered interior doors/stairs and only "
                f"{untalked_here} untalked-to {'person' if untalked_here == 1 else 'people'} remaining. Task the player "
                f"with talking to the remaining untalked-to {'person' if untalked_here == 1 else 'people'}/clerk{item_clause} and then "
                f"walking to the exit mat/door to exit back outside in the same episode."
            )
        elif is_indoor_here and unentered_here == 0 and len(doors_here) == 1 and untalked_here == 0 and uncollected_items_here > 0:
            lines.append(
                f"Important: All walls of this room are mapped and all people inside have been talked to, but "
                f"{uncollected_items_here} uncollected item ball{'s' if uncollected_items_here != 1 else ''} still "
                f"remain{'s' if uncollected_items_here == 1 else ''} in this room. Task the player with picking up the "
                f"remaining item ball{'s' if uncollected_items_here != 1 else ''} and then walking to the exit mat/door "
                f"to leave the room in the same episode."
            )
        elif is_indoor_here and unentered_here == 0 and len(doors_here) == 1 and untalked_here == 0:
            lines.append(
                "Important: All walls of this room are mapped, all people inside have been talked to, and there are "
                "0 unentered interior doors or stairs. Task the player with walking directly to the exit mat/door to "
                "leave the building back outside."
            )
        elif is_indoor_here and unentered_here == 1 and len(doors_here) == 2 and 1 <= untalked_here <= 2:
            lines.append(
                f"Important: All walls of this room/gatehouse are mapped with 1 unentered outgoing doorway and only "
                f"{untalked_here} untalked-to {'person' if untalked_here == 1 else 'people'} remaining. Task the player "
                f"with talking to the remaining untalked-to {'person' if untalked_here == 1 else 'people'}/clerk and then "
                f"exiting through the unentered outgoing doorway in the same episode."
            )
    px, py = gmap.pos
    walked_here = walked_squares(gmap, gmap.segment)
    reached_here = _mapped_paths_from_start(gmap, blocked_moves=blocked_moves, local_kinds=local_kinds)
    unentered_door_routes: List[Dict[str, Any]] = []
    for door in gmap.reachable_door_list():
        if door.get("leads_to") is not None:
            continue
        goal_cell = min(door["cells"], key=lambda g: abs(g[0] - px) + abs(g[1] - py))
        dx, dy = goal_cell[0] - px, goal_cell[1] - py
        snapped = _snap(gmap, gmap.segment, goal_cell, walked_here)
        found = (
            path_in_segment(gmap, gmap.segment, (px, py), snapped, walked_here, blocked_moves=blocked_moves)
            if snapped is not None
            else None
        )
        p_moves = compress_moves(found[1]) if (found is not None and found[1]) else None
        p_steps = len(found[1]) if found is not None else None
        detour = (
            _obstacle_detour_info(gmap, goal_cell, local_kinds, reached=reached_here, blocked_moves=blocked_moves)
            if p_moves is None
            else None
        )
        unentered_door_routes.append({
            "dx": dx,
            "dy": dy,
            "steps": abs(dx) + abs(dy),
            "sector": sector(dx, dy) if (dx or dy) else "here",
            "path_steps": p_steps,
            "path_moves": p_moves,
            "next_leg": project_route_next_leg(gmap, found[1], local_kinds=local_kinds, goal_rel=(dx, dy)) if (found is not None and found[1]) else None,
            "detour": detour,
        })
    unentered_door_routes.sort(
        key=lambda d: (
            d["path_steps"] is None,
            d["path_steps"] if d["path_steps"] is not None else (
                (d["detour"].get("frontier_steps") or d["steps"]) + (d["detour"].get("frontier_door_dist") or 0)
                if d["detour"] is not None else d["steps"]
            ),
            d["steps"],
        )
    )
    last_new_places = gmap.new_places_by_episode.get(max(recent), 0) if recent else 0
    if not explore and exploring(gmap, episode):
        if last_new_places > 0 or any(d["path_moves"] is not None for d in unentered_door_routes):
            gmap.exploring_until = None
    override = None
    triggered = explore and episode is not None and not busy
    # Exploration stays in charge for a few episodes: one is not enough to rule a direction out.
    active = exploring(gmap, episode) and not busy
    elsewhere = explore_elsewhere(gmap) if (triggered or active) and not targets and not unentered_door_routes else []
    if (triggered or active) and (targets or unentered_door_routes or elsewhere):
        until = gmap.exploring_until if active else episode + EXPLORE_EPISODES - 1
        left = until - episode + 1
        stuck = (f"You judged that you are stuck, so what you have been trying is not working, and you are exploring "
                 f"({left} episode(s) of exploring left).")
        direct_door = next((d for d in unentered_door_routes if d["path_moves"] is not None), None)
        detour_door = next(
            (d for d in unentered_door_routes if d["detour"] is not None and d["detour"].get("frontier_rel") is not None),
            None,
        )
        if direct_door is not None:
            override = {
                "dx": direct_door["dx"],
                "dy": direct_door["dy"],
                "steps": direct_door["steps"],
                "sector": direct_door["sector"],
                "kind": "edge",
                "area": gmap.segment,
                "until": until,
            }
            lines.append(
                f"{stuck} This episode's task MUST be to walk to the unentered door or stairs in "
                f"{gmap.area_label(gmap.segment)} at ({direct_door['dx']}, {direct_door['dy']}), "
                f"{direct_door['steps']} steps {direct_door['sector']}, and enter it."
            )
        elif detour_door is not None:
            f_rel = detour_door["detour"]["frontier_rel"]
            f_steps = abs(f_rel[0]) + abs(f_rel[1])
            f_sec = sector(f_rel[0], f_rel[1]) if (f_rel[0] or f_rel[1]) else "here"
            matched = next((t for t in targets if (t["dx"], t["dy"]) == f_rel), None)
            if matched is None:
                matched = {
                    "dx": f_rel[0],
                    "dy": f_rel[1],
                    "steps": f_steps,
                    "sector": f_sec,
                }
            override = dict(matched, kind="edge", area=gmap.segment, until=until)
            lines.append(
                f"{stuck} This episode's task MUST be to walk to the unexplored edge of {gmap.area_label(gmap.segment)} "
                f"at ({override['dx']}, {override['dy']}), {override['steps']} steps {override['sector']} "
                f"(approaching the unentered door/stairs at ({detour_door['dx']}, {detour_door['dy']})), "
                f"and continue through to enter that door/stairs."
            )
        elif targets:
            heading = mass.most_common(1)[0][0]
            override = next(t for t in targets if t["sector"] == heading)   # every direction with mass has one
            override = dict(override, kind="edge", area=gmap.segment, until=until)
            lines.append(
                f"{stuck} This episode's task MUST be to walk to the unexplored edge of {gmap.area_label(gmap.segment)} "
                f"at ({override['dx']}, {override['dy']}), {override['steps']} steps {override['sector']}, "
                f"and keep going into the area beyond it.")
        else:
            override = {"kind": "elsewhere", "areas": [si for g in elsewhere for si, _ in g["areas"]],
                        "until": until}
            lines.append(
                f"{stuck} Nothing is left to explore in {gmap.area_label(gmap.segment)}. This episode's task MUST "
                f"be to head for one of the areas below that still has unexplored edges, and explore them. "
                f"Areas that share the way out of here are listed together:")
            lines += elsewhere_lines(gmap, elsewhere)
        failed = [t for t in dict.fromkeys(failed_tasks) if t][:3]
        if failed:
            lines.append("Do NOT set any of these recent tasks again — each of them failed: " +
                         "; ".join(f'"{t}"' for t in failed) + ".")
    return "\n".join(lines), override
