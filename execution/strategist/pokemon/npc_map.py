from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

from execution.strategist.pokemon.global_map import (LEGEND, OCCUPIED, GlobalMap, MapCell,
                                                     ascii_window, door_lines, glyph, sector)

Cell = Tuple[int, int]

PEOPLE_LEGEND = (LEGEND.replace("n person", "o maybe a person, not confirmed (listed if never seen whole)")
                 + "   1-9 a person (listed under the map)   + a person who may have moved")
MAX_PEOPLE_LINES = 8
MAX_MAYBE_LINES = 4
# The game does not know a person's label, so a model must never use one as a target.
LABEL_NOTE = "not a name the game knows: refer to a person by where they stand, never by this label"
# held: no fade, so remembered positions still hold; away: the player may be elsewhere, so no positions.
WHERE_NOTES = {
    "held": "Nobody can be recognised on the screen now (it is not free roam): this is the list as remembered, "
            "measured from where you stand.",
    "away": "The screen now could not be placed on the map (you may have gone through a door): this is the list as "
            "remembered for the area the map last had you in, without positions.",
}
# Must match the text map's first line as prompt_block writes it.
MAP_HEADER = "MAP OF EVERYTHING YOU HAVE SEEN IN THIS AREA (north is up, one character per step):"


def people_glyph(c: Optional[MapCell], visited: bool = False) -> str:
    if c is not None and c.kind == OCCUPIED:
        return "#" if "obstacle" in set(c.tags) else "o"
    return glyph(c, visited=visited)


def people_marks(gmap: GlobalMap, people: Iterable[Any]) -> Tuple[List[Any], Dict[Cell, str]]:
    px, py = gmap.pos
    ordered = sorted(people, key=lambda m: (abs(m.square[0] - px) + abs(m.square[1] - py), m.number))
    grid = {}
    for i, m in enumerate(ordered):
        grid.setdefault(m.square, "+" if m.stale else str(i + 1) if i < 9 else "*")
    return ordered, grid


def people_window(gmap: GlobalMap, grid: Dict[Cell, str], rx: int = 12, ry: int = 7) -> str:
    from execution.strategist.pokemon.global_map.text import window_bounds

    seg, (px, py) = gmap.current, gmap.pos
    visits = gmap.visits[gmap.segment] if 0 <= gmap.segment < len(gmap.visits) else {}
    x0, x1, y0, y1 = window_bounds(gmap, rx, ry)
    rows = []
    for y in range(y1, y0 - 1, -1):
        rows.append("".join(
            "@" if (x, y) == (px, py)
            else grid.get((x, y)) or people_glyph(seg.get((x, y)), visited=visits.get((x, y), 0) > 0)
            for x in range(x0, x1 + 1)
        ))
    return "\n".join(rows)


def maybe_lines(gmap: GlobalMap, maybe: Iterable[Cell]) -> List[str]:
    px, py = gmap.pos
    lines = []
    for x, y in sorted(maybe, key=lambda q: (abs(q[0] - px) + abs(q[1] - py), q))[:MAX_MAYBE_LINES]:
        dx, dy = x - px, y - py
        lines.append(f"- someone may be at ({dx}, {dy}), {abs(dx) + abs(dy)} steps {sector(dx, dy)}, not seen whole "
                     f"yet (in tall grass or cut off): go look and talk.")
    return lines


def people_lines(gmap: GlobalMap, ordered: List[Any], where: str = "here", maybe: Iterable[Cell] = ()) -> List[str]:
    maybe = [] if where == "away" else list(maybe)
    if not ordered and not maybe:
        return []
    px, py = gmap.pos
    lines = ["People in this area (x = steps to the right, y = steps up, measured from you; each quoted name is a "
             f"label for this list, {LABEL_NOTE}):"]
    if where in WHERE_NOTES:
        lines.append(WHERE_NOTES[where])
    for i, m in enumerate(ordered[:MAX_PEOPLE_LINES]):
        dx, dy = m.square[0] - px, m.square[1] - py
        steps = abs(dx) + abs(dy)
        what = ", ".join(x for x in (m.kind if m.kind != "unknown" else "", f"faces {m.facing}" if m.facing else "")
                         if x)
        if m.talked == "no":
            talked = "NOT talked to yet"
        else:
            talked = (f"{'probably ' if m.talked == 'probably' else ''}talked to here {m.times_talked} time(s)"
                      + (", the same words each time: nothing new to hear" if m.same_words else ""))
        at = "" if where == "away" else f' at ({dx}, {dy}), {steps} steps {sector(dx, dy) if steps else "here"}'
        lines.append(f'- {i + 1} "{m.name}"{f" ({what})" if what else ""}{at}, {m.when}: {talked}.')
    if len(ordered) > MAX_PEOPLE_LINES:
        lines.append(f"...and {len(ordered) - MAX_PEOPLE_LINES} more.")
    lines += maybe_lines(gmap, maybe)
    untalked_n = sum(m.talked == "no" for m in ordered) + len(maybe)
    total_n = len(ordered) + len(maybe)
    lines.append(f"Not yet talked to here: {untalked_n} of {total_n}.")
    if where == "here" and untalked_n > 0 and gmap.info(gmap.segment).kind not in ("outdoors", "cave"):
        doors_here = gmap.reachable_door_list()
        unentered_here = sum(d.get("leads_to") is None for d in doors_here)
        edge_here = len(gmap.frontier())
        talked_n = sum(m.talked != "no" for m in ordered)
        is_compact_here = (
            gmap.is_compact_enclosed_room(gmap.segment)
            if hasattr(gmap, "is_compact_enclosed_room")
            else (edge_here <= 10)
        )
        if unentered_here == 0 and len(doors_here) <= 1 and talked_n == 0:
            if is_compact_here and untalked_n <= 2 and edge_here <= 12:
                lines.append(
                    f"Important: You have not spoken to anyone in this room yet ({untalked_n} untalked-to "
                    f"{'person' if untalked_n == 1 else 'people'} here). Before exiting through any doorway/stairs, "
                    f"talk to the untalked-to {'person' if untalked_n == 1 else 'people'} or counter clerk inside first, "
                    f"and then exit through the outgoing doorway (if a second doorway is revealed in the room, such as in a "
                    f"gatehouse) or back out the entrance mat/door in the same task."
                )
            else:
                lines.append(
                    f"Important: You have not spoken to anyone in this room yet ({untalked_n} untalked-to "
                    f"{'person' if untalked_n == 1 else 'people'} here). Before exiting through the doorway/stairs, "
                    f"talk to the untalked-to {'person' if untalked_n == 1 else 'people'} or counter clerk inside first "
                    f"(and do not combine talking to people inside with exiting the building in the same task)."
                )
        elif (is_compact_here or edge_here == 0) and unentered_here == 1 and len(doors_here) == 2 and untalked_n <= 2 and edge_here <= 10:
            lines.append(
                f"Important: There {'is' if untalked_n == 1 else 'are'} {untalked_n} untalked-to "
                f"{'person' if untalked_n == 1 else 'people'} and 1 unentered outgoing doorway in this small room/gatehouse. "
                f"Task the player with talking to the untalked-to {'person' if untalked_n == 1 else 'people'} or counter clerk "
                f"inside first and then exiting through the unentered outgoing doorway in the same task."
            )
    return lines


def with_people(text: str, gmap: GlobalMap, people: Iterable[Any], where: str = "here",
                maybe: Iterable[Cell] = ()) -> str:
    ordered, grid = people_marks(gmap, people)
    lines = text.split("\n")
    plain = ascii_window(gmap).split("\n")
    if MAP_HEADER in lines:
        at = lines.index(MAP_HEADER) + 1
        if lines[at:at + len(plain)] == plain:
            lines[at:at + len(plain)] = people_window(gmap, grid).split("\n")
    if "Legend: " + LEGEND in lines:
        lines[lines.index("Legend: " + LEGEND)] = "Legend: " + PEOPLE_LEGEND
    added = people_lines(gmap, ordered, where, maybe)
    if added:
        doors = door_lines(gmap)
        squares = next((i for i, line in enumerate(lines) if line.startswith("Squares mapped here: ")), None)
        if squares is not None and lines[squares + 1:squares + 1 + len(doors)] == doors:
            lines[squares + 1 + len(doors):squares + 1 + len(doors)] = added
        else:
            lines += added
    return "\n".join(lines)
