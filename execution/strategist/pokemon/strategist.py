from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from execution.artifact import episode_dirs
from execution.game_api import AgentState, WaitAction
from execution.perception.pokemon.battle import (has_bottom_dialogue_box, has_modal_preview_box,
                                                 has_player_pokemon_fainted_text, is_battle_defeat_text,
                                                 is_healing_item_name)
from execution.perception.pokemon.tiles import TileRecognizer, describe_state_screen, verbalize_tiles
from execution.pokemon.executors import CombatExecutor, settle_overworld_free_roam
from execution.pokemon.supervisors import PokemonPlayThroughSupervisor
from execution.report import (EnvironmentStepRecord, ExecutorVLMCallRecord, SupervisorReport, SupervisorVLMCallRecord,
                              action_name, per_prompt_token_counts)
from execution.run_record import RunRecord
from execution.strategist.pokemon import buildings
from execution.strategist.pokemon import prompts as P
from execution.strategist.pokemon.asking import ask, single_value
from execution.strategist.pokemon.goals import (GoalNode, GoalSubtree, PokemonGoalTree, check_goals,
                                                create_subgoals, frontier_text, goal_path_text,
                                                is_broad_area_exploration_goal)
from execution.strategist.pokemon.guide import (NEW_TOWN, StrategyGuide, battle_tips, guide_block, load_seeds,
                                                record_events, record_new_town, reflect_on_defeat, town_question,
                                                update_guide)
from execution.strategist.pokemon.knowledge import (DEFAULT_CATEGORY_DESCRIPTIONS, PokemonKnowledgeTree,
                                                    compact_active_story, has_recorded_knowledge, remember_all,
                                                    tree_entries)
from execution.strategist.pokemon.notepad import ThoughtNotepad
from execution.strategist.pokemon.party_state import PartyInventoryState
from execution.strategist.pokemon.npc_map import with_people
from execution.strategist.pokemon.npcs import PLACED_STATUS, STALE_EPISODES, NPCRegistry
from execution.strategist.pokemon.global_map import (FAILURE_EPISODES, GlobalMap, MappingEnvironment, explore_text,
                                                     exploring, judge_merge, judge_stuck, keep_exploring,
                                                     name_segment, navigate_map, prompt_block, stuck_signs)
from execution.perception.pokemon.navigation import cell_kinds, verbalize_edges
from execution.strategist.report import (REPORT_DETAILS, EpisodeArchive, EpisodeRecord, StrategistReport,
                                         StrategistVLMCallRecord, load_episode_report, save_episode_report,
                                         saved_episode_reports, trim_episode)
from python_scripts.paths import playthrough_dir, playthrough_session_rel
from utils import VLM, load_parameters, log_error, log_info, log_warn
from utils.lm_inference import clean_value, parse_key_value
from utils.parsing import parse_list

PROVENANCE_PREFIX = "provenance"
MAX_BATTLE_REASON = 200
# A door warp leaves grey lines, so a frame counts as black when most, not all, pixels are dark.
BLACK_PIXEL_LEVEL = 10
BLACK_FRACTION = 0.95
MAX_SETTLE_STEPS = 8
FIXED_GOAL_SOURCES = ("initial", "default", "override")


def settle_screen(env) -> None:
    """While the screen is black or a scripted cutscene/warp is in progress, let the game settle before closing the episode."""
    for _ in range(MAX_SETTLE_STEPS):
        frame = np.asarray(env.get_info()["core"]["current_frame"])
        if float(np.mean(frame <= BLACK_PIXEL_LEVEL)) < BLACK_FRACTION:
            break
        obs, *_ = env.step_high_level_action(WaitAction)
        if obs is None:
            return

    def _get_state():
        return env.get_info()["pokemon_core"]["agent_state"]

    def _get_frame():
        return np.asarray(env.get_info()["core"]["current_frame"])

    def _is_done():
        emu = getattr(env, "_emulator", None) or getattr(getattr(env, "_env", None), "_emulator", None)
        return bool(emu.check_if_done()) if emu is not None and hasattr(emu, "check_if_done") else False

    def _step_wait():
        before = _get_frame()
        env.step_high_level_action(WaitAction)
        return before, _get_frame()

    if _get_state() == AgentState.FREE_ROAM and not _is_done():
        settle_overworld_free_roam(
            env=env,
            get_state_fn=_get_state,
            get_frame_fn=_get_frame,
            is_done_fn=_is_done,
            step_wait_fn=_step_wait,
            settle_wait=2,
            max_cutscene_wait=30,
            post_motion_wait=5,
            post_warp_banner_wait=6,
            stop_on_overlay=True,
            include_top_box=True,
            record_dialogue_settled=False,
            respect_last_settled=True,
        )


HEALING_DIGEST_PATTERN = re.compile(
    r"\b(?:fighting\s+fit|fully\s+healed|restored\s+(?:your\s+POK[eé]MON\s+)?to\s+full\s+health"
    r"|healed\s+(?:the\s+|your\s+|all\s+)?(?:POK[eé]MON|party)|take\s+a\s+rest)\b",
    re.IGNORECASE,
)
HEALING_ITEM_BOUGHT_PATTERN = re.compile(
    r"\b(?:here\s+you\s+are!\s*thank\s+you!|bought\s+\d*\s*(?:super\s+|hyper\s+|max\s+)?potions?"
    r"|bought\s+as\s+many\s+potions)\b",
    re.IGNORECASE,
)
HEALING_ITEM_USED_PATTERN = re.compile(
    r"\b(?:recovered(?:\s+by)?|restored)\s+(\d+)(?:\s*HP)?\b",
    re.IGNORECASE,
)
HEALING_BAG_EMPTY_PATTERN = re.compile(
    r"(?:No\s+healing\s+item\s+was\s+used\s+in\s+menu"
    r"|bag\s+is\s+empty\s*(?:\(only\s+CANCEL\)|—\s*only\s+CANCEL)"
    r"|checked\s+all\s+bag\s+slots\s*—\s*no\s+usable\s+healing\s+item\s+in\s+bag"
    r"|closed\s+the\s+bag\s+without\s+using\s+an\s+item;\s*do\s+not\s+choose\s+bag\s+again"
    r"|\ball\s+potions\s+(?:in\s+the\s+bag\s+)?have\s+(?:now\s+)?been\s+used\s+up\b"
    r"|\b(?:used|using)\s+up\s+(?:all\s+)?(?:our\s+|the\s+)?remaining\s+potions\b"
    r"|\bno\s+(?:usable\s+)?healing\s+items\s+(?:left\s+|remaining\s+)?in\s+(?:the\s+)?bag\b)",
    re.IGNORECASE,
)


def is_healing_item_bought_digest(digest: str) -> bool:
    if not digest:
        return False
    if HEALING_ITEM_BOUGHT_PATTERN.search(digest):
        return True
    return bool("here you are!" in digest.lower() and "potion" in digest.lower())


def is_healing_bag_empty_digest(digest: str) -> bool:
    if not digest or is_healing_digest(digest) or is_healing_item_bought_digest(digest):
        return False
    bag_info = CombatExecutor.extract_bag_items_from_text(digest)
    if bag_info is not None:
        bag_items, all_checked = bag_info
        if any(is_healing_item_name(it) for it in bag_items):
            return False
        if all_checked:
            return True
    if HEALING_BAG_EMPTY_PATTERN.search(digest):
        return True
    if "Text seen along the way, in order:" in digest:
        text_sec = digest.split("Text seen along the way, in order:", 1)[1]
        chunks = re.split(r"\n-\s+while\s+doing\s+\"", text_sec)
        for ch in chunks[1:]:
            if "\":" not in ch:
                continue
            obj, body = ch.split("\":", 1)
            body = body.strip()
            if (
                re.search(r"\b(?:item|bag|potion|restore\s+hp)\b", obj, re.IGNORECASE)
                and body.startswith("Presses:")
                and len(body.splitlines()) == 1
                and not HEALING_ITEM_USED_PATTERN.search(body)
            ):
                return True
    return False
BATTLE_CHUNK_PATTERN = re.compile(
    r"\b(?:Wild\s+[A-Z0-9♀♂.'-]+\s+appeared|wants\s+to\s+(?:battle|fight)"
    r"|sent\s+out\s+[A-Z0-9♀♂.'-]+!|used\s+[A-Z0-9♀♂.' -]+!|Got\s+away\s+safely!)",
    re.IGNORECASE,
)
USED_MOVE_PATTERN = re.compile(r"\bused\s+[A-Z0-9♀♂.' -]+!")


def is_healing_digest(digest: str) -> bool:
    return bool(digest and HEALING_DIGEST_PATTERN.search(digest))


def is_real_battle_loss(record: EpisodeRecord) -> bool:
    if getattr(record, "status", "") != "lost_battle":
        return False
    digest = record.supervisor_report.digest if getattr(record, "supervisor_report", None) else ""
    if "Text seen along the way, in order:" not in digest:
        return True
    text_sec = digest.split("Text seen along the way, in order:", 1)[1]
    if not text_sec.strip():
        return True
    return bool(is_battle_defeat_text([text_sec]) or has_player_pokemon_fainted_text([text_sec]))


def fought_and_fled_battles_in_digest(digest: str) -> Tuple[int, int]:
    if not digest or "Text seen along the way, in order:" not in digest:
        return 0, 0
    text_sec = digest.split("Text seen along the way, in order:", 1)[1]
    chunks = re.split(r"\n-\s+while\s+doing\s+\"", text_sec)
    fought, fled = 0, 0
    for ch in chunks[1:]:
        obj, body = ch.split("\":", 1) if "\":" in ch else ("", ch)
        if obj.strip().lower().startswith("clear the dialogue"):
            continue
        if not BATTLE_CHUNK_PATTERN.search(body):
            continue
        if "got away safely" in body.lower() and not USED_MOVE_PATTERN.search(body):
            fled += 1
        else:
            fought += 1
    return fought, fled


def sanitize_false_loss_summary(summary: str) -> str:
    if not summary:
        return summary
    return re.sub(
        r",?\s*(?:before\s+losing|then\s+lost)\s+a\s+(?:subsequent\s+|wild\s+)?battle\s+and\s+"
        r"(?:black(?:ing|ed)|whit(?:ing|ed))\s+out",
        "",
        summary,
        flags=re.IGNORECASE,
    )


NARRATIVE_COORD_RE = re.compile(
    r"\[Area coordinate:\s*\((-?\d+),\s*(-?\d+)\)\s*->\s*\((-?\d+),\s*(-?\d+)\)([^\]]*)\]"
)
BLOCKED_AT_COORD_RE = re.compile(
    r"\bBlocked\s+moving\s+(up|down|left|right)\s+at\s+\((-?\d+),\s*(-?\d+)\)",
    re.IGNORECASE,
)
BLOCKED_DIR_NOTE_RE = re.compile(
    r"\b(?:Blocked|Stopped|Could not finish)\s+moving\s+(up|down|left|right)\b",
    re.IGNORECASE,
)


def extract_blocked_moves_from_narrative(
    narrative: Optional[ List[str] ],
    end_pos: Optional[Tuple[int, int]] = None,
) -> Dict[Tuple[int, int], List[str]]:
    if not narrative:
        return {}
    lines = list(narrative)
    last_new_area_idx = -1
    last_after_pos: Optional[Tuple[int, int]] = None
    for i, line in enumerate(lines):
        m_coord = NARRATIVE_COORD_RE.search(line)
        if m_coord:
            last_after_pos = (int(m_coord.group(3)), int(m_coord.group(4)))
            if "entered new area" in m_coord.group(5).lower():
                last_new_area_idx = i
    if end_pos is not None and last_after_pos is not None and last_after_pos != end_pos:
        return {}
    out: Dict[Tuple[int, int], List[str]] = {}
    for line in lines[last_new_area_idx + 1:]:
        for m_at in BLOCKED_AT_COORD_RE.finditer(line):
            d = m_at.group(1).lower()
            pos = (int(m_at.group(2)), int(m_at.group(3)))
            if d not in out.get(pos, ()):
                out.setdefault(pos, []).append(d)
        if "did not work: move_blocked" in line:
            m_coord = NARRATIVE_COORD_RE.search(line)
            m_dir = BLOCKED_DIR_NOTE_RE.search(line)
            if m_coord and m_dir:
                after_pos = (int(m_coord.group(3)), int(m_coord.group(4)))
                d = m_dir.group(1).lower()
                if d not in out.get(after_pos, ()):
                    out.setdefault(after_pos, []).append(d)
    return out


def rewrite_healed_shifts_in_text(
    text: str,
    gmap: GlobalMap,
) -> str:
    if not text or not gmap.current:
        return text
    shifts = [
        sh for sh in getattr(gmap, "healed_shifts", ())
        if gmap.resolve(sh.get("segment", -1), (0, 0))[0] == gmap.segment
        and (sh.get("ox", 0), sh.get("oy", 0)) != (0, 0)
    ]
    if not shifts:
        return text
    last_sh = shifts[-1]
    ox, oy = int(last_sh["ox"]), int(last_sh["oy"])
    old_pos = tuple(last_sh["old_pos"])
    post_old_positions = {old_pos}
    d_step = int(last_sh.get("from_step", 0))
    if d_step > 0:
        for t, s, p in gmap.trail:
            if t >= d_step and gmap.resolve(s, (0, 0))[0] == gmap.segment:
                rp = gmap.resolve(s, p)[1]
                post_old_positions.add((rp[0] - ox, rp[1] - oy))
    if not any(
        f"({op[0]}, {op[1]})" in text or f"({op[0]},{op[1]})" in text
        for op in post_old_positions
    ):
        return text

    def _shift_narrative_bracket(m: re.Match) -> str:
        p1 = (int(m.group(1)), int(m.group(2)))
        p2 = (int(m.group(3)), int(m.group(4)))
        if p1 not in post_old_positions and p2 not in post_old_positions:
            return m.group(0)
        x1, y1 = p1[0] + ox, p1[1] + oy
        x2, y2 = p2[0] + ox, p2[1] + oy
        rest = m.group(5)
        rest = re.sub(
            r"(episode\s+start\s+)\((-?\d+),\s*(-?\d+)\)",
            lambda ms: f"{ms.group(1)}({int(ms.group(2)) + ox}, {int(ms.group(3)) + oy})",
            rest,
        )
        return f"[Area coordinate: ({x1}, {y1}) -> ({x2}, {y2}){rest}]"

    out = NARRATIVE_COORD_RE.sub(_shift_narrative_bracket, text)
    np_coord = (old_pos[0] + ox, old_pos[1] + oy)
    out = re.sub(
        rf"(`?)\({old_pos[0]},\s*{old_pos[1]}\)(`?)",
        lambda m, npc=np_coord: f"{m.group(1)}({npc[0]}, {npc[1]}){m.group(2)}",
        out,
    )
    return out


def sanitize_unentered_indoor_door_coords_in_text(
    text: str,
    gmap: GlobalMap,
) -> str:
    if not text or not gmap.current:
        return text
    from execution.strategist.pokemon.global_map.model import is_door

    cur_seg, _ = gmap.resolve(gmap.segment, gmap.pos)
    if not gmap.is_indoor_building_segment(cur_seg):
        return text
    seg = gmap.segments[cur_seg]
    unent = [d for d in gmap.reachable_door_list(cur_seg) if d.get("leads_to") is None and d.get("cells")]
    if len(unent) != 1:
        return text
    door_cell = unent[0]["cells"][0]
    door_str = f"({door_cell[0]}, {door_cell[1]})"
    door_cells_all = {c for d in gmap.reachable_door_list(cur_seg) for c in d.get("cells", ())}

    pat = re.compile(
        r"(\b(?:hole|breach|opening|door(?:way)?|exit)\b[^\n.;]{0,50}?\b(?:at\s+)?(?:interior\s+|area\s+)?(?:coordinate\s+)?)(\((-?\d+),\s*(-?\d+)\))",
        re.IGNORECASE,
    )
    def _repl(m: re.Match) -> str:
        prefix, xs, ys = m.group(1), int(m.group(3)), int(m.group(4))
        c = (xs, ys)
        if c == door_cell or c in door_cells_all:
            return m.group(0)
        mc = seg.get(c)
        if mc is not None and not is_door(mc) and abs(c[0] - door_cell[0]) + abs(c[1] - door_cell[1]) <= 4:
            return f"{prefix}{door_str}"
        return m.group(0)

    out = pat.sub(_repl, text)
    out = re.sub(
        r"annotated on map as dead-end branch,\s*fully explored\s*[—-]\s*0 unexplored edges,\s*0 unentered doors",
        f"1 unentered door at interior coordinate {door_str}",
        out,
        flags=re.IGNORECASE,
    )
    return out


def sanitize_stale_notepad_routes(
    text: str,
    gmap: GlobalMap,
    blocked_moves: Optional[Dict[Tuple[int, int], Any]] = None,
) -> str:
    if not text or not gmap.current:
        return text
    text = sanitize_unentered_indoor_door_coords_in_text(text, gmap)
    from execution.strategist.pokemon.global_map.model import BLOCKED, DIRECTIONS, LEDGE, LEDGE_LEFT
    from execution.strategist.pokemon.global_map.routes import blocked_target_cells, compress_moves, path_in_segment

    text = rewrite_healed_shifts_in_text(text, gmap)

    cur_seg, (px, py) = gmap.resolve(gmap.segment, gmap.pos)
    seg = gmap.segments[cur_seg] if 0 <= cur_seg < len(gmap.segments) else gmap.current
    visits_here = gmap.visits[cur_seg] if 0 <= cur_seg < len(getattr(gmap, "visits", ())) else {}
    blocked_targets = blocked_target_cells(gmap, cur_seg, blocked_moves)

    def trace_is_blocked(seq_str: str) -> Tuple[bool, Tuple[int, int]]:
        cx, cy = px, py
        hit_blocked = False
        for part in seq_str.split(","):
            tokens = part.strip().lower().split()
            if len(tokens) != 2 or tokens[0] not in DIRECTIONS or not tokens[1].isdigit():
                return False, (cx, cy)
            d, count = tokens[0], int(tokens[1])
            dx, dy = DIRECTIONS[d]
            for _ in range(count):
                if blocked_moves and d in blocked_moves.get((cx, cy), ()):
                    hit_blocked = True
                nx, ny = cx + dx, cy + dy
                c = seg.get((nx, ny))
                is_visited_safe = visits_here.get((nx, ny), 0) > 0 and (nx, ny) not in blocked_targets
                if (nx, ny) in blocked_targets or (
                    not is_visited_safe and c is not None and c.kind in (BLOCKED, LEDGE, LEDGE_LEFT)
                ):
                    hit_blocked = True
                cx, cy = nx, ny
        return hit_blocked, (cx, cy)

    pattern = re.compile(
        r"(?:(mapped\s+route(?:,\s*|\s*\()\s*)(\d+)(\s+moves\s*(?:\):\s*|:\s*)))?"
        r"(\b(?:up|down|left|right)\s+\d+(?:\s*,\s*(?:up|down|left|right)\s+\d+)+)",
        re.IGNORECASE,
    )

    def repl(m: re.Match) -> str:
        prefix, mid, seq = m.group(1), m.group(3), m.group(4)
        full_src = m.string
        line_start = full_src.rfind("\n", 0, m.start()) + 1
        line_end = full_src.find("\n", m.end())
        if line_end == -1:
            line_end = len(full_src)
        line_str = full_src[line_start:line_end]
        if prefix is None:
            all_line_matches = list(pattern.finditer(line_str))
            if len(all_line_matches) > 1:
                return m.group(0)
            m_from = re.search(r"\bfrom\s*(?:\((-?\d+),\s*(-?\d+)\)|`\((-?\d+),\s*(-?\d+)\)`)", line_str, re.IGNORECASE)
            if m_from:
                fx = int(m_from.group(1) if m_from.group(1) is not None else m_from.group(3))
                fy = int(m_from.group(2) if m_from.group(2) is not None else m_from.group(4))
                if (fx, fy) != (px, py) and (fx, fy) != (0, 0):
                    return m.group(0)
            elif re.search(r"\b(?:step\s+onto|from\s+north\s+of|from\s+south\s+of|from\s+east\s+of|from\s+west\s+of|zig-?zag)\b", line_str, re.IGNORECASE):
                return m.group(0)
        is_blk, goal = trace_is_blocked(seq)
        if not is_blk:
            return m.group(0)
        goal_cell = seg.get(goal)
        goal_ok = (
            goal_cell is None
            or goal_cell.kind not in (BLOCKED, LEDGE, LEDGE_LEFT)
            or (visits_here.get(goal, 0) > 0 and goal not in blocked_targets)
        )
        found = (
            path_in_segment(gmap, cur_seg, (px, py), goal, blocked_moves=blocked_moves)
            if goal_ok
            else None
        )
        if found is not None and found[1]:
            new_seq = compress_moves(found[1])
            new_count = str(len(found[1]))
            if prefix is not None:
                return f"{prefix}{new_count}{mid}{new_seq}"
            return new_seq
        return "route blocked by wall — use live mapped routes below" 
    frontiers_here = gmap.frontier(cur_seg)
    cur_label = gmap.area_label(cur_seg)
    merged_into_cur = {
        src for src in getattr(gmap, "merged_into", {})
        if gmap.resolve(src, (0, 0))[0] == cur_seg
    }
    if merged_into_cur:
        for src in sorted(merged_into_cur):
            text = re.sub(rf"\barea\s+#{src}\b", cur_label, text, flags=re.IGNORECASE)
    m_num = re.match(r"^area\s+#(\d+)\b", cur_label, re.IGNORECASE)
    cur_num = int(m_num.group(1)) if m_num else cur_seg

    loc_match = re.search(
        r"^\s*-\s*(?:In|Inside|Currently\s+in|(?:Current\s+)?Location\s*:)\s*area\s+#(\d+)\b(?:[^\n]*?\bat\s+(?:area\s+)?(?:coordinate\s*)?\((-?\d+),\s*(-?\d+)\))?",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    stale_seg_id: Optional[int] = None
    stale_seg_name: Optional[str] = None
    loc_changed = False
    if loc_match:
        raw_loc_seg = int(loc_match.group(1))
        resolved_loc_seg = gmap.resolve(raw_loc_seg, (0, 0))[0] if 0 <= raw_loc_seg < len(gmap.segments) else raw_loc_seg
        if resolved_loc_seg != cur_seg:
            stale_seg_id = raw_loc_seg
            if 0 <= raw_loc_seg < len(gmap.segments):
                stale_seg_name = gmap.info(raw_loc_seg).name or gmap.info(resolved_loc_seg).name
            loc_changed = True
        elif loc_match.group(2) is not None and loc_match.group(3) is not None:
            old_lx, old_ly = int(loc_match.group(2)), int(loc_match.group(3))
            if (old_lx, old_ly) != (px, py):
                loc_changed = True

    if not loc_changed:
        text = pattern.sub(repl, text)

    unentered_cnt = sum(1 for d in gmap.reachable_door_list(cur_seg) if d.get("leads_to") is None)
    location_now = (
        f"area #{cur_seg} ({cur_label}) at area coordinate ({px}, {py}) "
        f"({len(frontiers_here)} unexplored edge square{'s' if len(frontiers_here) != 1 else ''}, "
        f"{unentered_cnt} unentered door{'s' if unentered_cnt != 1 else ''}/stairs)."
    )
    is_indoor_cur = (
        gmap.is_indoor_building_segment(cur_seg)
        if hasattr(gmap, "is_indoor_building_segment")
        else (gmap.info(cur_seg).kind == "building")
    )
    cleaned: List[str] = []
    skipping_unexplored_list = False
    in_current_status = False
    in_immediate_plan = False
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^Current\s+status\s*:", stripped, re.IGNORECASE):
            in_current_status = True
            in_immediate_plan = False
            cleaned.append(line)
            continue
        if re.match(r"^Immediate\s+plan\s*:", stripped, re.IGNORECASE):
            in_current_status = False
            in_immediate_plan = True
            cleaned.append(line)
            continue
        if loc_changed and in_current_status:
            if re.match(r"^\s*-\s*(?:In|Inside|Currently\s+in)\s+area\s+#\d+\b", line, re.IGNORECASE):
                cleaned.append(f"- In {location_now}")
                continue
            if "route blocked by wall — use live mapped routes below" in line:
                continue
            if stale_seg_id is not None and (
                re.search(rf"\barea\s+#{stale_seg_id}\b", line, re.IGNORECASE)
                or (
                    stale_seg_name
                    and re.search(rf"\b{re.escape(stale_seg_name)}\b", line, re.IGNORECASE)
                    and re.search(r"\b(?:unentered\s+doors?|unexplored\s+edge|accessible\s+doorway|mapped\s+route|route\s+blocked\s+by\s+wall)\b", line, re.IGNORECASE)
                )
            ):
                continue
        if loc_changed and not in_current_status and not in_immediate_plan:
            if re.match(r"^\s*-\s*(?:In|Inside|Currently\s+in|(?:Current\s+)?Location\s*:)\s*area\s+#\d+\b", line, re.IGNORECASE):
                cleaned.append(f"- Current location: {location_now}")
                continue
            if stale_seg_id is not None and (
                re.search(rf"\barea\s+#{stale_seg_id}\b", line, re.IGNORECASE)
                or re.match(r"^\s+-\s+Doors\s+and\s+stairs\s+in\s+this\s+area\s*:", line, re.IGNORECASE)
            ):
                continue
        if stale_seg_id is not None and in_immediate_plan and re.search(rf"\barea\s+#{stale_seg_id}\b", line, re.IGNORECASE):
            continue
        if stale_seg_id is not None and in_immediate_plan:
            if (
                cur_label
                and not cur_label.lower().startswith("area #")
                and re.match(r"^\s*1\.\s+", line)
                and re.search(rf"\benter\s+the\s+{re.escape(cur_label)}\b", line, re.IGNORECASE)
            ):
                continue
        m_in = re.match(r"^\s*-\s*Inside\s+area\s+#(\d+)\b", line, re.IGNORECASE)
        if m_in and int(m_in.group(1)) != cur_num:
            continue
        if not is_indoor_cur and re.match(r"^\s*-\s*Town\s+progression\s+portal\s+priority\s*:", line, re.IGNORECASE):
            continue
        if is_indoor_cur and frontiers_here:
            if re.search(r"(?<!\w)`?0`?\s+unexplored\s+edges?(?:\s+squares?)?\b", line, re.IGNORECASE):
                continue
        elif is_indoor_cur and not frontiers_here:
            if re.search(r"\bRemaining\s+unexplored\s+edge\s+squares\s+in\s+this\s+indoor\s+room\b", line, re.IGNORECASE):
                skipping_unexplored_list = True
                continue
            if skipping_unexplored_list:
                if re.match(r"^\s*-\s+(?:North|South|East|West)\b", line, re.IGNORECASE):
                    continue
                skipping_unexplored_list = False
            m_rev_exit = re.match(
                r"^(\s*1\.\s+)Reveal\s+the\s+remaining\b[^\n]*?\bthen\s+(exit\s+through\b.*)",
                line,
                re.IGNORECASE,
            )
            if m_rev_exit:
                tail = m_rev_exit.group(2)
                cleaned.append(f"{m_rev_exit.group(1)}{tail[0].upper()}{tail[1:]}")
                continue
        cleaned.append(line)
    text = "\n".join(cleaned)
    placeholder_re = re.compile(
        r"`?route\s+blocked\s+by\s+wall\s+[—-]\s+use\s+live\s+mapped\s+routes\s+below`?",
        re.IGNORECASE,
    )
    if placeholder_re.search(text):
        repaired_lines: List[str] = []
        for ln_r in text.splitlines():
            if placeholder_re.search(ln_r):
                m_to_coord = re.search(r"\bto\s+`?\((-?\d+),\s*(-?\d+)\)`?", ln_r, re.IGNORECASE)
                repaired_coord = False
                if m_to_coord:
                    tx_c, ty_c = int(m_to_coord.group(1)), int(m_to_coord.group(2))
                    for goal_cand in ((px + tx_c, py + ty_c), (tx_c, ty_c)):
                        found_c = path_in_segment(
                            gmap, cur_seg, (px, py), goal_cand, blocked_moves=blocked_moves
                        )
                        if found_c is not None and found_c[1]:
                            ln_r = placeholder_re.sub(f"`{compress_moves(found_c[1])}`", ln_r)
                            repaired_coord = True
                            break
                if not repaired_coord:
                    continue
            repaired_lines.append(ln_r)
        text = "\n".join(repaired_lines)
    return _reconcile_notepad_branches_with_global_map(text, gmap)


def _non_exhausted_segment_items(gmap: GlobalMap) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for si, seg in enumerate(gmap.segments):
        if not seg or si in gmap.merged_into:
            continue
        info = gmap.info(si)
        is_indoor_or_cave_si = (
            (hasattr(gmap, "is_indoor_building_segment") and gmap.is_indoor_building_segment(si))
            or info.kind in ("building", "cave")
        )
        if not is_indoor_or_cave_si:
            continue
        if hasattr(gmap, "is_completed_single_door_room") and gmap.is_completed_single_door_room(si):
            continue
        reach = gmap.reachable_cells(si)
        f_cnt = len(gmap.frontier(si, reachable=reach))
        u_doors = sum(1 for d in gmap.reachable_door_list(si, reach) if d.get("leads_to") is None)
        u_people = gmap._unexplored_indoor_people_count(si) if hasattr(gmap, "_unexplored_indoor_people_count") else 0
        if f_cnt == 0 and u_doors == 0 and u_people == 0:
            continue
        raw_names = [info.name, gmap.area_label(si), f"area #{si}"]
        for al in (info.aliases or ()):
            if al and al[0]:
                raw_names.append(al[0])
        cand_names: List[str] = []
        for rn in raw_names:
            if not rn:
                continue
            rn_s = rn.strip()
            if len(rn_s) >= 4:
                cand_names.append(rn_s)
            no_paren = re.sub(r"\s*\([^)]*\)\s*", " ", rn_s).strip()
            if len(no_paren) >= 4 and no_paren.lower() not in ("area", "building", "cave", "house", "room"):
                cand_names.append(no_paren)
                for suffix in (
                    " West Entrance",
                    " East Entrance",
                    " North Entrance",
                    " South Entrance",
                    " Entrance",
                    " 1F",
                    " 2F",
                    " 3F",
                    " B1F",
                    " B2F",
                ):
                    if no_paren.lower().endswith(suffix.lower()):
                        short_n = no_paren[: -len(suffix)].strip()
                        if len(short_n) >= 4:
                            cand_names.append(short_n)
        seen_low: set = set()
        uniq_names: List[str] = []
        for cn in cand_names:
            cl = cn.lower()
            if cl not in seen_low:
                seen_low.add(cl)
                uniq_names.append(cn)
        if not uniq_names:
            continue
        rem_parts = []
        if f_cnt > 0:
            rem_parts.append(f"{f_cnt} unexplored edge square{'s' if f_cnt != 1 else ''}")
        if u_doors > 0:
            rem_parts.append(f"{u_doors} unentered door{'s' if u_doors != 1 else ''}/stairs")
        if u_people > 0:
            rem_parts.append(f"{u_people} untalked-to {'person' if u_people == 1 else 'people'}")
        items.append({
            "si": si,
            "label": gmap.area_label(si),
            "names": uniq_names,
            "f_cnt": f_cnt,
            "u_doors": u_doors,
            "u_people": u_people,
            "summary": ", ".join(rem_parts),
        })
    return items


def _reconcile_notepad_branches_with_global_map(text: str, gmap: GlobalMap) -> str:
    if not text or not gmap.current:
        return text
    cur_seg, (px, py) = gmap.resolve(gmap.segment, gmap.pos)
    frontiers_here = (
        []
        if (hasattr(gmap, "is_completed_single_door_room") and gmap.is_completed_single_door_room(cur_seg))
        else gmap.frontier(cur_seg)
    )
    cur_label = gmap.area_label(cur_seg)
    here_loc = gmap.area_label(cur_seg, (px, py))
    multi_loc = bool(hasattr(gmap, "has_multiple_outdoor_localities") and gmap.has_multiple_outdoor_localities(cur_seg))
    doors_by_cell = {
        dc: d for d in gmap.reachable_door_list(cur_seg) for dc in (d.get("cells") or ())
    }
    is_indoor_or_cave_cur = gmap.info(cur_seg).kind != "outdoors"
    non_exhausted = _non_exhausted_segment_items(gmap)
    stale_exhaust_re = re.compile(
        r"\b(?:dead[-\s]+end(?:\s+branch|\s+entrance|\s+chamber|\s+building|\s+room|\s+passage)?|"
        r"fully\s+explored|do\s+not\s+re-enter|`?0`?\s+unexplored\s+edges?(?:\s+squares?)?|"
        r"all\s+(?:currently\s+)?reachable\s+map\s+edges\b[^\n]*\bare\s+explored)\b",
        re.IGNORECASE,
    )

    def matches_seg_item(text_str: str, it: Dict[str, Any]) -> bool:
        tl = text_str.lower()
        for nm in it["names"]:
            nml = nm.lower()
            if re.search(rf"(?<!\w){re.escape(nml)}(?!\w)", tl):
                return True
        return False

    loc_changed = False
    seg_changed = False
    stale_loc_names: List[str] = []
    for m_loc in re.finditer(
        r"^\s*-\s*(?:Player\s+position|(?:Current\s+)?Location)\s*(?:\(\s*`?([^)`,\n]+?)`?(?:\s*/\s*`?area\s+#(\d+)`?)?(?:\s+at\s+(?:area\s+)?(?:coordinate\s*)?`?\((-?\d+),\s*(-?\d+)\)`?)?\s*[,)]|:\s*`?([^`\n]+?)(?:`\s*|\s+)at\s+(?:area\s+)?(?:coordinate\s*)?`?\((-?\d+),\s*(-?\d+)\)`?)",
        text,
        re.IGNORECASE | re.MULTILINE,
    ):
        loc_name_str = (m_loc.group(1) or m_loc.group(5) or "").strip()
        seg_num_str = m_loc.group(2)
        lx_str = m_loc.group(3) if m_loc.group(3) is not None else m_loc.group(6)
        ly_str = m_loc.group(4) if m_loc.group(4) is not None else m_loc.group(7)
        matched_seg = None
        base_ln = ""
        if seg_num_str is not None:
            raw_s = int(seg_num_str)
            matched_seg = gmap.resolve(raw_s, (0, 0))[0] if 0 <= raw_s < len(gmap.segments) else raw_s
        elif loc_name_str:
            m_a = re.match(r"^area\s+#(\d+)\b", loc_name_str, re.IGNORECASE)
            if m_a:
                raw_s = int(m_a.group(1))
                matched_seg = gmap.resolve(raw_s, (0, 0))[0] if 0 <= raw_s < len(gmap.segments) else raw_s
            else:
                base_ln = re.sub(
                    r"\s+at\s+(?:area\s+)?(?:coordinate\s*)?`?\(-?\d+,\s*-?\d+\)`?.*$",
                    "",
                    loc_name_str,
                    flags=re.IGNORECASE,
                ).strip().lower()
                for si_cand in range(len(gmap.segments)):
                    if not gmap.segments[si_cand] or si_cand in gmap.merged_into:
                        continue
                    loc_names_cand = (
                        {l["name"].strip().lower() for l in gmap.outdoor_localities(si_cand) if l.get("name")}
                        if hasattr(gmap, "outdoor_localities")
                        else set()
                    )
                    if (
                        (gmap.info(si_cand).name or "").strip().lower() == base_ln
                        or gmap.area_label(si_cand).strip().lower() == base_ln
                        or base_ln in loc_names_cand
                        or (loc_names_cand and any(ln_c in base_ln for ln_c in loc_names_cand))
                    ):
                        matched_seg = si_cand
                        break
        if matched_seg is not None and matched_seg != cur_seg:
            loc_changed = True
            seg_changed = True
            if 0 <= matched_seg < len(gmap.segments) and gmap.info(matched_seg).name:
                stale_loc_names.append(gmap.info(matched_seg).name)
        elif (
            (lx_str is not None and ly_str is not None and (int(lx_str), int(ly_str)) != (px, py))
            or (base_ln and base_ln != cur_label.strip().lower())
        ):
            loc_changed = True

    for m_pcur in re.finditer(
        r"^\s*-\s*`?([^`(\n:]+?)`?\s+status\s*\([^\n]*?\bplayer\s+currently\s+at\s+(?:area\s+)?(?:coordinate\s*)?`?\((-?\d+),\s*(-?\d+)\)`?",
        text,
        re.IGNORECASE | re.MULTILINE,
    ):
        hdr_name = m_pcur.group(1).strip().lower()
        lx, ly = int(m_pcur.group(2)), int(m_pcur.group(3))
        if hdr_name != cur_label.lower() and hdr_name != (gmap.info(cur_seg).name or "").lower():
            loc_changed = True
            seg_changed = True
        elif (lx, ly) != (px, py):
            loc_changed = True

    out_lines: List[str] = []
    in_dead_end_list = False
    dead_end_indent = 0
    in_cur_loc_block = False
    cur_loc_indent = 0
    in_immediate_plan = False
    cur_loc_Had_stale_indoor_sub = False

    for line in text.splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if re.match(r"^(?:-\s*)?Immediate\s+plan\s*:", stripped, re.IGNORECASE):
            in_immediate_plan = True
            in_dead_end_list = False
            in_cur_loc_block = False
            out_lines.append(line)
            continue
        if re.match(r"^-\s*Latest\s*\(episode\s+\d+\b", stripped, re.IGNORECASE):
            in_immediate_plan = False
            in_dead_end_list = False
            in_cur_loc_block = False
        if in_dead_end_list and stripped and indent <= dead_end_indent:
            in_dead_end_list = False
        if in_cur_loc_block and stripped and indent <= cur_loc_indent:
            in_cur_loc_block = False

        if re.match(r"^\s*-\s*(?:Player\s+position|(?:Current\s+)?Location)\s*(?:\(|:)", line, re.IGNORECASE):
            in_cur_loc_block = True
            cur_loc_indent = indent
            if loc_changed:
                is_player_pos = bool(re.match(r"^\s*-\s*Player\s+position\b", line, re.IGNORECASE))
                if is_player_pos:
                    out_lines.append(f"{' ' * indent}- Player position: {cur_label} at area coordinate `({px}, {py})`.")
                else:
                    unentered_cnt = sum(1 for d in gmap.reachable_door_list(cur_seg) if d.get("leads_to") is None)
                    out_lines.append(
                        f"{' ' * indent}- Current location: {cur_label} at area coordinate ({px}, {py}) "
                        f"({len(frontiers_here)} unexplored edge square{'s' if len(frontiers_here) != 1 else ''}, "
                        f"{unentered_cnt} unentered door{'s' if unentered_cnt != 1 else ''}/stairs)."
                    )
                continue
        if in_cur_loc_block and indent > cur_loc_indent:
            if seg_changed:
                cur_loc_Had_stale_indoor_sub = True
                continue
            if not is_indoor_or_cave_cur and re.search(
                r"\b(?:Talked\s+to\s+all\b.*\binside\b|Southern\s+exit\s+mat\b|leading\s+back\s+outside\b|"
                r"route\s+blocked\s+by\s+wall\s+[—-]\s+use\s+live\s+mapped\s+routes\s+below)\b",
                line,
                re.IGNORECASE,
            ):
                cur_loc_Had_stale_indoor_sub = True
                continue
            if loc_changed and re.search(
                r"\b(?:Standing\s+at|Only\s+exit|Remaining\s+unexplored\s+edges|dead[-\s]+end)\b",
                line,
                re.IGNORECASE,
            ):
                continue

        if re.search(
            r"\bplayer\s+currently\s+at\s+(?:area\s+)?(?:coordinate\s*)?`?\(-?\d+,\s*-?\d+\)`?",
            line,
            re.IGNORECASE,
        ):
            line = re.sub(
                r"\s*\(\s*player\s+currently\s+at\s+(?:area\s+)?(?:coordinate\s*)?`?\(-?\d+,\s*-?\d+\)`?\s*\)",
                "",
                line,
                flags=re.IGNORECASE,
            )
            line = re.sub(
                r",\s*player\s+currently\s+at\s+(?:area\s+)?(?:coordinate\s*)?`?\(-?\d+,\s*-?\d+\)`?",
                "",
                line,
                flags=re.IGNORECASE,
            )

        if re.search(
            r"\b(?:fully\s+explored|dead[-\s]+end\s+(?:branches|buildings))\b.*:\s*$",
            stripped,
            re.IGNORECASE,
        ) and not any(matches_seg_item(stripped, it) for it in non_exhausted):
            in_dead_end_list = True
            dead_end_indent = indent
            out_lines.append(line)
            continue

        if in_dead_end_list and any(matches_seg_item(line, it) for it in non_exhausted):
            continue
        if re.search(r"\bpartially\s+explored\b.*\bunexplored\s+edge\s+squares\s+inside\b", line, re.IGNORECASE):
            for si_e in range(len(gmap.segments)):
                if not gmap.segments[si_e] or si_e in gmap.merged_into:
                    continue
                if hasattr(gmap, "is_entrance_ejected_segment") and gmap.is_entrance_ejected_segment(si_e):
                    e_lbl = gmap.area_label(si_e)
                    if e_lbl and re.search(rf"(?<!\w){re.escape(e_lbl.lower())}(?!\w)", line.lower()):
                        line = re.sub(
                            r"partially\s+explored[^;)]*\(\s*\d+\s+unexplored\s+edge\s+squares\s+inside\s*\)",
                            "blocked at entrance (0 reachable unexplored edges inside until prerequisite is met)",
                            line,
                            flags=re.IGNORECASE,
                        )
                        break

        skip_line = False
        for it in non_exhausted:
            if not matches_seg_item(line, it):
                continue
            if re.match(r"^\s*-\s*.*?\bstatus\b.*:\s*$", line, re.IGNORECASE) and (
                it["f_cnt"] > 0 or it["u_doors"] > 0
            ):
                line = f"{' ' * indent}- {it['label']} status (not fully explored: {it['summary']} inside):"
                break
            if stale_exhaust_re.search(line):
                m_comp = re.match(r"^(\s*-\s*[^,\n]+?),\s+and\s+([^\n]+)$", line, re.IGNORECASE)
                if m_comp and not matches_seg_item(m_comp.group(1), it) and matches_seg_item(m_comp.group(2), it):
                    line = m_comp.group(1).rstrip(".") + "."
                    break
                skip_line = True
                break
            if in_immediate_plan and it["si"] == cur_seg and (it["f_cnt"] > 0 or it["u_doors"] > 0 or it["u_people"] > 0):
                if re.search(
                    r"\b(?:clear|break)\s+the\s+(?:cracked\s+)?boulder\s+in(?:side)?\b|"
                    r"\breach\s+the\s+blocked\s+staircase\s+in(?:side)?\b|"
                    r"\bto\s+the\s+exit\s+(?:mat|door)\b",
                    line,
                    re.IGNORECASE,
                ):
                    skip_line = True
                    break
        if skip_line:
            continue

        if is_indoor_or_cave_cur and frontiers_here:
            if stale_exhaust_re.search(line):
                continue
            if in_immediate_plan and re.match(
                r"^\s*1\.\s+(?:Step|From\b.*\bwalk|Walk)\b.*\b(?:exit\s+(?:door|mat)|cave\s+exit)\b",
                line,
                re.IGNORECASE,
            ):
                continue

        if in_immediate_plan and (seg_changed or cur_loc_Had_stale_indoor_sub or not is_indoor_or_cave_cur):
            if (
                "route blocked by wall — use live mapped routes below" in line
                or (
                    not is_indoor_or_cave_cur
                    and re.search(
                        r"\b(?:step\s+(?:south|out)\s+out\s+of\b|back\s+to\s+`?"
                        + re.escape(cur_label)
                        + r"`?|exit\s+(?:mat|door)\b.*\bback\s+to\b)",
                        line,
                        re.IGNORECASE,
                    )
                )
            ):
                continue

        if (
            seg_changed
            and in_immediate_plan
            and any(re.search(rf"(?<!\w){re.escape(sn)}(?!\w)", line, re.IGNORECASE) for sn in stale_loc_names if sn)
        ):
            continue

        if (
            loc_changed
            and in_immediate_plan
            and re.match(r"^\s*1\.\s+Enter\b.*\bat\s+`?\(0,\s*0\)`?", line, re.IGNORECASE)
        ):
            has_door_at_origin = any(
                (px, py) in (d.get("cells") or ())
                for d in gmap.reachable_door_list(cur_seg)
            )
            if not has_door_at_origin:
                continue

        m_area_door = re.match(r"^\s*-\s*Area\s+`?\((-?\d+),\s*(-?\d+)\)`?", line, re.IGNORECASE)
        if m_area_door:
            dc = (int(m_area_door.group(1)), int(m_area_door.group(2)))
            if multi_loc and gmap.area_label(cur_seg, dc) != here_loc:
                continue
            d_info = doors_by_cell.get(dc)
            if d_info is not None and d_info.get("leads_to") is not None and re.search(r"\bNOT\s+entered\s+yet\b", line, re.IGNORECASE):
                continue

        out_lines.append(line)
    if any(re.match(r"^\s*(?:-\s*)?Immediate\s+plan\s*:\s*$", ln, re.IGNORECASE) for ln in out_lines):
        final_lines: List[str] = []
        idx_ln = 0
        cur_ne = next((ne_it for ne_it in non_exhausted if ne_it["si"] == cur_seg), None)
        while idx_ln < len(out_lines):
            ln = out_lines[idx_ln]
            final_lines.append(ln)
            if re.match(r"^\s*(?:-\s*)?Immediate\s+plan\s*:\s*$", ln.strip(), re.IGNORECASE):
                plan_indent = len(ln) - len(ln.lstrip())
                has_plan_step = (
                    idx_ln + 1 < len(out_lines)
                    and out_lines[idx_ln + 1].strip()
                    and (len(out_lines[idx_ln + 1]) - len(out_lines[idx_ln + 1].lstrip())) > plan_indent
                )
                if not has_plan_step:
                    if cur_ne is not None and (cur_ne["f_cnt"] > 0 or cur_ne["u_doors"] > 0):
                        if cur_ne["f_cnt"] > 0:
                            final_lines.append(
                                f"{' ' * (plan_indent + 2)}1. Follow the unexplored corridor/edge frontier in "
                                f"`{cur_label}` ({cur_ne['summary']})."
                            )
                        else:
                            final_lines.append(
                                f"{' ' * (plan_indent + 2)}1. Explore the remaining unentered doors/stairs in "
                                f"`{cur_label}` ({cur_ne['summary']})."
                            )
                    elif frontiers_here:
                        final_lines.append(
                            f"{' ' * (plan_indent + 2)}1. Explore the remaining reachable map edges and unentered "
                            f"doors in `{cur_label}`."
                        )
                    elif non_exhausted:
                        best_ne = non_exhausted[0]
                        for ne_it in non_exhausted:
                            if any(
                                re.search(rf"(?<!\w){re.escape(nm.lower())}(?!\w)", text.lower())
                                for nm in ne_it["names"]
                            ):
                                best_ne = ne_it
                                break
                        final_lines.append(
                            f"{' ' * (plan_indent + 2)}1. Head to `{best_ne['label']}` and explore its remaining "
                            f"reachable interior ({best_ne['summary']})."
                        )
            idx_ln += 1
        out_lines = final_lines
    return "\n".join(out_lines)

def sanitize_false_loss_notepad(text: str) -> str:
    if not text:
        return text
    cleaned_lines = []
    for line in text.splitlines():
        if re.search(r"\b(?:just\s+)?(?:blacked|whited)\s+out\b.*\b(?:respawned|healed)\b", line, re.IGNORECASE):
            continue
        line = re.sub(r"\s+before\s+(?:blacking|whiting)\s+out\b", "", line, flags=re.IGNORECASE)
        line = re.sub(
            r"Exit\s+the\s+[^,]*Pok[eé]mon\s+Center,\s*(?:head|walk)\s+[^,]*to\s+the\s+"
            r"([^,]*tall\s+grass),\s*and\s+fight",
            r"In the \1, fight",
            line,
            flags=re.IGNORECASE,
        )
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def sanitize_stale_notepad_bag_status(text: str, healing_bag_empty: bool) -> str:
    if not text or healing_bag_empty:
        return text
    out = re.sub(
        r",\s*no\s+(?:usable\s+)?healing\s+items\s+in\s+(?:the\s+)?(?:bag|pack)",
        ", healing items available in bag",
        text,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bno\s+(?:usable\s+)?healing\s+items\s+in\s+(?:the\s+)?(?:bag|pack)\b",
        "healing items available in bag",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\b(?:the\s+)?(?:bag|pack)\s+has\s+no\s+(?:usable\s+)?healing\s+items\b",
        "healing items available in bag",
        out,
        flags=re.IGNORECASE,
    )
    if out != text:
        out = re.sub(
            r"\bthen\s+heal\s+at\s+the\s+[^,;.\n]*?Pok[eé]mon\s+Center\s+or\s+",
            "then ",
            out,
            flags=re.IGNORECASE,
        )
    return out


def treat_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", name)


class PokemonStrategist:
    """Plays one long game: picks a task each episode, runs a supervisor on it, and updates its memory."""

    RECENT_EPISODES = 5
    MAX_DISPATCH_ATTEMPTS = 2
    MAX_EXTRACT_ATTEMPTS = 2
    MAX_NOTEPAD_ATTEMPTS = 3
    MAX_FACTS = 3
    MIN_NAMING_STEPS = 3
    RETURN_EPISODES = 3

    def __init__(
        self,
        env,
        game: str = "pokemon_red",
        name: str = "default",
        max_episodes: int = 20,
        supervisor_max_steps: int = 10,
        strategist_vlm_model: Optional[str] = None,
        strategist_vlm_kind: Optional[str] = None,
        max_new_tokens: int = 4800,
        supervisor_max_new_tokens: int = 4800,
        subgoal_every: int = 5,
        report_detail: str = "strategist",
        resume_run: Optional[str] = None,
        override_goal: Optional[str] = None,
        npc_registry: bool = True,
        parameters: Optional[dict] = None,
        resume_episode: Optional[int] = None,
        record_dir: Optional[str] = None,
        **supervisor_kwargs: Any,
    ) -> None:
        self._env = env
        self._game = game
        self._name = name
        self._max_episodes = max_episodes
        self._supervisor_max_steps = supervisor_max_steps
        self._strategist_vlm_model = strategist_vlm_model
        self._strategist_vlm_kind = strategist_vlm_kind
        self._max_new_tokens = max_new_tokens
        self._supervisor_max_new_tokens = supervisor_max_new_tokens
        self._subgoal_every = subgoal_every
        self._report_detail = report_detail
        self._parameters = load_parameters(parameters)
        if isinstance(subgoal_every, bool) or not isinstance(subgoal_every, int) or subgoal_every <= 0:
            log_error(f"subgoal_every must be a positive integer, got {subgoal_every!r}.", self._parameters)
        if report_detail not in REPORT_DETAILS:
            log_error(f"report_detail must be one of {REPORT_DETAILS}, got {report_detail!r}.",
                      self._parameters)
        # Emulator save states are named <name><episode>, so a trailing digit would make them ambiguous.
        if treat_name(name)[-1:].isdigit():
            log_error(f"Strategist name {name!r} must not end in a digit.", self._parameters)
        self._supervisor_kwargs = supervisor_kwargs
        self._vlm_instance: Optional[VLM] = None

        self._dir = playthrough_dir(self._parameters, game=game, name=name)
        self._resume_run = resume_run
        self._resume_episode = resume_episode
        self._resume_dir = self._dir
        if resume_run is not None and resume_run != name:
            if os.path.exists(self._dir):
                log_error(f"resume_run={resume_run!r} would fork that run's state into {name!r}, "
                          f"but {self._dir} already exists.", self._parameters)
            self._resume_dir = playthrough_dir(self._parameters, game=game, name=resume_run)
        if resume_episode is not None:
            if self._resume_dir == self._dir:
                log_error("resume_episode forks another run at one of its episodes, so it needs resume_run "
                          "naming that run.", self._parameters)
            if resume_episode not in episode_dirs(self._resume_dir):
                log_error(f"Run {resume_run!r} has no episode {resume_episode} under {self._resume_dir!r}.",
                          self._parameters)
        self._record = RunRecord(record_dir, name, self._parameters)

        self.tiles = self._load_or_default(
            TileRecognizer, lambda: TileRecognizer(name=name, game=game, parameters=self._parameters))
        self.goals = self._load_or_default(PokemonGoalTree, PokemonGoalTree)
        self.knowledge = self._load_or_default(PokemonKnowledgeTree, PokemonKnowledgeTree)
        self.notepad = self._load_or_default(ThoughtNotepad, ThoughtNotepad)
        self.global_map = self._load_or_default(GlobalMap, GlobalMap)
        self.global_map.refresh(self.tiles._by_hash)
        self.guide = self._load_or_default(StrategyGuide, StrategyGuide)
        self._had_saved_party_artifact = bool(
            PartyInventoryState.saved_episodes(self._resume_dir, self._resume_episode)
        )
        self.party: PartyInventoryState = self._load_or_default(PartyInventoryState, PartyInventoryState)
        self._npc_registry = npc_registry
        self.npcs = self._load_or_default(NPCRegistry, lambda: NPCRegistry(game, name)) if npc_registry else None
        if self.npcs is not None:
            self.npcs.attach_model(self._vlm_caller)
            self.global_map.attach_npcs(self.npcs)
            try:
                self.npcs._gmap = self.global_map
                self.npcs.consolidate()
            except (RecursionError, NameError, AttributeError, TypeError):
                raise
            except Exception as e:  # noqa: BLE001
                log_warn(f"NPC registry initial consolidation skipped: {type(e).__name__}: {e}", self._parameters)
        self._map_placed = True
        # How people are described in the prompt: see npc_map.WHERE_NOTES.
        self._people_where = "here"

        resumed_from = episode_dirs(self._resume_dir)
        self.start_episode = (max(resumed_from) + 1) if resumed_from else 0
        if resume_episode is not None:
            self.start_episode = resume_episode + 1
        self._override_goal = override_goal
        if override_goal is not None and self.start_episode == 0:
            self.goals.tree = GoalSubtree.create_tree(
                [GoalNode(description=override_goal, source="override")], self.goals.tree.root.description)
        if self.start_episode in episode_dirs(self._dir):
            log_error(f"episode_{self.start_episode} already exists under {self._dir!r}; "
                      "refusing to overwrite it.", self._parameters)
        if self.start_episode > 0:
            self._env.load_custom_state(
                self._emulator_state_name(self._resume_run or name, self.start_episode - 1))
        self.guide.sync_seeds(load_seeds(), self.start_episode)

        self._identified: Optional[Dict[Any, Any]] = None
        self._screen_tiles: Optional[str] = None
        # Episodes run by this process, which is what max_episodes bounds.
        self._episodes_run = 0
        self._ran = False
        self._explore_now = False
        self._blocked_moves: Dict[Tuple[int, Tuple[int, int]], Dict[str, List[str]]] = {}

        self._started_at = datetime.now()
        self._session_dir = self._resolve_session_dir()
        os.makedirs(self._dir, exist_ok=True)

        self.report = StrategistReport(
            game=game,
            strategist_name=self.__class__.__name__,
            init_kwargs=self._run_config(),
            episodes=self._load_prior_episodes(),
        )
        if self.notepad.text.strip() and self.global_map.current:
            init_notes = sanitize_stale_notepad_routes(
                self.notepad.text,
                self.global_map,
                self._current_segment_blocked_moves(),
            )
            init_notes = sanitize_stale_notepad_bag_status(
                init_notes,
                self._healing_bag_empty,
            )
            if init_notes != self.notepad.text:
                self.notepad.update(init_notes, episode_number=self.start_episode)
        self._write_provenance()
        self.save_all(self.start_episode)

    def _run_config(self) -> dict:
        return {
            "name": self._name,
            "max_episodes": self._max_episodes,
            "supervisor_max_steps": self._supervisor_max_steps,
            "strategist_vlm_model": self._strategist_vlm_model,
            "strategist_vlm_kind": self._strategist_vlm_kind,
            "max_new_tokens": self._max_new_tokens,
            "supervisor_max_new_tokens": self._supervisor_max_new_tokens,
            "subgoal_every": self._subgoal_every,
            "report_detail": self._report_detail,
            "storage": self._dir,
            "resume_run": self._resume_run,
            "resume_episode": self._resume_episode,
            "resume_dir": self._resume_dir,
            "supervisor_kwargs": dict(self._supervisor_kwargs),
            "override_goal": self._override_goal,
            "npc_registry": self._npc_registry,
        }

    def _resolve_session_dir(self) -> Optional[str]:
        # Read off the emulator: its timestamp is minted before this object's and can differ by a second.
        emulator = getattr(self._env, "_emulator", None)
        session_path = getattr(emulator, "session_path", None) if emulator is not None else None
        if not session_path:
            log_warn("The environment exposed no session_path, so this run's provenance "
                     "cannot record where its video was written.", self._parameters)
            return None
        return playthrough_session_rel(session_path, game=self._game, parameters=self._parameters)

    def _write_provenance(self) -> str:
        payload = {
            "started_at": self._started_at.isoformat(timespec="seconds"),
            "game": self._game,
            "strategist": self.__class__.__name__,
            "session_dir": self._session_dir,
            "init_kwargs": self._run_config(),
        }
        stamp = self._started_at.strftime("%Y%m%d_%H%M%S")
        path = self._path(f"{PROVENANCE_PREFIX}_{stamp}.json")
        with open(path, "w") as handle:
            json.dump(payload, handle, indent=2, default=str)
        log_info(f"Strategist provenance written to {path}", self._parameters)
        return path

    def _path(self, filename: str) -> str:
        return os.path.join(self._dir, filename)

    def _load_or_default(self, cls, factory: Callable[[], Any]) -> Any:
        saved = cls.saved_episodes(self._resume_dir, self._resume_episode)
        if saved:
            artifact = cls.load(self._resume_dir, saved[-1], parameters=self._parameters)
            if self._resume_dir != self._dir:
                artifact.last_written = None
            return artifact
        return factory()

    @property
    def _fought_since_heal(self) -> int:
        return self.party.fought_since_heal

    @_fought_since_heal.setter
    def _fought_since_heal(self, value: int) -> None:
        self.party.fought_since_heal = int(value)

    @property
    def _fled_since_heal(self) -> int:
        return self.party.fled_since_heal

    @_fled_since_heal.setter
    def _fled_since_heal(self, value: int) -> None:
        self.party.fled_since_heal = int(value)

    @property
    def _last_heal_episode(self) -> Optional[int]:
        return self.party.last_heal_episode

    @_last_heal_episode.setter
    def _last_heal_episode(self, value: Optional[int]) -> None:
        self.party.last_heal_episode = value

    @property
    def _last_battle_hp(self) -> Optional[Tuple[int, int]]:
        return self.party.last_battle_hp

    @_last_battle_hp.setter
    def _last_battle_hp(self, value: Optional[Tuple[int, int]]) -> None:
        self.party.last_battle_hp = value

    @property
    def _last_battle_hp_episode(self) -> Optional[int]:
        return self.party.last_battle_hp_episode

    @_last_battle_hp_episode.setter
    def _last_battle_hp_episode(self, value: Optional[int]) -> None:
        self.party.last_battle_hp_episode = value

    @property
    def _fought_since_last_hp(self) -> int:
        return self.party.fought_since_last_hp

    @_fought_since_last_hp.setter
    def _fought_since_last_hp(self, value: int) -> None:
        self.party.fought_since_last_hp = int(value)

    @property
    def _healing_bag_empty(self) -> bool:
        return self.party.healing_bag_empty

    @_healing_bag_empty.setter
    def _healing_bag_empty(self, value: bool) -> None:
        self.party.healing_bag_empty = bool(value)

    @property
    def _active_pokemon_status(self) -> Optional[str]:
        return self.party.active_pokemon_status

    @_active_pokemon_status.setter
    def _active_pokemon_status(self, value: Optional[str]) -> None:
        self.party.active_pokemon_status = value or None

    @property
    def _status_heal_bag_empty(self) -> bool:
        return self.party.status_heal_bag_empty

    @_status_heal_bag_empty.setter
    def _status_heal_bag_empty(self, value: bool) -> None:
        self.party.status_heal_bag_empty = bool(value)

    @property
    def _zero_pp_moves(self) -> List[str]:
        return self.party.zero_pp_moves

    @_zero_pp_moves.setter
    def _zero_pp_moves(self, value: List[str]) -> None:
        self.party.zero_pp_moves = list(value or [])

    @property
    def _known_bag_items(self) -> List[str]:
        return self.party.items

    @_known_bag_items.setter
    def _known_bag_items(self, value: List[str]) -> None:
        self.party.items = [
            PartyInventoryState.normalize_item_name(x) for x in (value or [])
            if PartyInventoryState.normalize_item_name(x)
        ]

    @property
    def _known_bag_complete(self) -> bool:
        return self.party.bag_complete

    @_known_bag_complete.setter
    def _known_bag_complete(self, value: bool) -> None:
        self.party.bag_complete = bool(value)

    def _record_party_episode(self, record: EpisodeRecord,
                              strategist_calls: Optional[List[StrategistVLMCallRecord]] = None) -> None:
        self.party.reconstruct_from_episode(record, strategist_calls)

    def _bag_inventory_suffix(self) -> str:
        parts: List[str] = []
        if self._known_bag_items:
            complete_note = (
                " (all bag slots checked — do NOT open the Start menu just to search for an item not listed here)"
                if self._known_bag_complete
                else ""
            )
            parts.append(f"\nBag items currently known: {', '.join(self._known_bag_items)}{complete_note}.")
        active_moves_str = self.party.format_active_moves()
        if active_moves_str:
            parts.append(f"\nActive Pokemon current battle moves: {active_moves_str}.")
        if getattr(self.party, "learned_moves", None):
            formatted_moves = self.party.format_learned_moves()
            parts.append(
                f"\nParty moves learned / confirmed known: {', '.join(formatted_moves)} "
                f"(already learned — do NOT instruct the player to open the Pack or ITEM menu to teach {', '.join(self.party.learned_moves)} again)."
            )
        return "".join(parts)

    def _party_status_block(self) -> str:
        fought = self._fought_since_heal
        fled = self._fled_since_heal
        last_heal_ep = self._last_heal_episode
        last_hp = self._last_battle_hp
        last_hp_ep = self._last_battle_hp_episode
        fought_after_hp = self._fought_since_last_hp
        bag_suffix = self._bag_inventory_suffix()
        if (
            fought <= 0
            and (last_hp is None or last_hp[0] >= last_hp[1])
            and not self._active_pokemon_status
            and not self._zero_pp_moves
        ):
            if last_heal_ep is not None:
                return f"\nParty health status: Fully healed (0 battles fought since last heal in episode {last_heal_ep}).{bag_suffix}\n"
            return f"\nParty health status: Fully healed (0 battles fought since last heal).{bag_suffix}\n"
        heal_ref = f" in episode {last_heal_ep}" if last_heal_ep is not None else ""
        parts = [
            f"{fought} battle(s) fought"
            + (f" and {fled} fled" if fled else "")
            + f" without healing since last heal{heal_ref}"
        ]
        if last_hp is not None:
            cur_hp, max_hp = last_hp
            hp_note = f"last battle HP recorded: {cur_hp}/{max_hp} HP in episode {last_hp_ep}"
            if fought_after_hp > 0:
                hp_note += f", followed by {fought_after_hp} more battle(s) without healing"
            parts.append(hp_note)
        can_cure_status = bool(self._active_pokemon_status and not self._status_heal_bag_empty)
        if self._active_pokemon_status:
            if self._status_heal_bag_empty:
                parts.append(
                    f"active Pokemon status: {self._active_pokemon_status} "
                    f"(bag has NO status-curing item for {self._active_pokemon_status} — do NOT ask to use a status-healing item)"
                )
            else:
                parts.append(f"active Pokemon status: {self._active_pokemon_status}")
        if self._zero_pp_moves:
            parts.append(
                f"moves at 0 PP (cannot be used until healed at a Pokemon Center): {', '.join(self._zero_pp_moves)}"
            )
        if self._healing_bag_empty:
            parts.append("bag was already checked and has no usable healing items")
        status = "; ".join(parts)
        low_hp = self._is_party_hp_low()
        if low_hp:
            if self._healing_bag_empty and not can_cure_status:
                warning = (
                    " — party HP is low/weakened and the bag has no healing items; "
                    "enter a Pokemon Center to heal (or buy Potions) before continuing onto a route or trainer battles."
                )
            elif can_cure_status and not self._healing_bag_empty:
                warning = (
                    f" — party HP is low/weakened and active Pokemon is afflicted with {self._active_pokemon_status}; "
                    f"open the Start menu to heal your active Pokemon with a Potion and cure its {self._active_pokemon_status} "
                    f"with a status-healing item from the ITEM/PACK menu (or enter a nearby Pokemon Center to heal) "
                    f"before walking further along a route/cave or engaging trainer battles."
                )
            elif can_cure_status:
                warning = (
                    f" — active Pokemon is afflicted with {self._active_pokemon_status}; "
                    f"open the Start menu to cure its {self._active_pokemon_status} with a status-healing item from the ITEM/PACK menu "
                    f"(or enter a nearby Pokemon Center to heal) before engaging trainer battles."
                )
            else:
                warning = (
                    " — party HP is low/weakened; open the Start menu to heal your active Pokemon with a Potion "
                    "from the ITEM menu (or enter a nearby Pokemon Center to heal) before walking further along a "
                    "route/cave or engaging trainer battles."
                )
        elif can_cure_status:
            warning = (
                f" — active Pokemon is afflicted with {self._active_pokemon_status}; "
                f"open the Start menu to cure its {self._active_pokemon_status} with a status-healing item from the ITEM/PACK menu "
                f"(or enter a nearby Pokemon Center to heal) before engaging trainer or Gym Leader battles."
            )
        elif last_hp is not None and fought_after_hp <= 0 and last_hp[0] >= last_hp[1]:
            warning = " — active Pokemon is at full HP, though the party has fought battles since the last Pokemon Center visit."
        else:
            warning = " — party has taken battle attrition and has not healed at a Pokemon Center yet."
        return f"\nParty health status: {status}{warning}{bag_suffix}\n"

    def _ingest_narrative_blocked_moves(
        self,
        narrative: Optional[List[str]],
        segment: Optional[int] = None,
        end_pos: Optional[Tuple[int, int]] = None,
    ) -> None:
        if not narrative or not self.global_map.current:
            return
        from execution.strategist.pokemon.global_map.model import DIRECTIONS

        seg_id = self.global_map.segment if segment is None else segment
        extracted = extract_blocked_moves_from_narrative(narrative, end_pos=end_pos)
        if not extracted:
            return
        for b_pos, b_dirs in extracted.items():
            for b_dir in b_dirs:
                if b_dir not in DIRECTIONS:
                    continue
                accepted = True
                if seg_id == self.global_map.segment:
                    dx, dy = DIRECTIONS[b_dir]
                    recorded = self.global_map.record_blocked_step(
                        direction=b_dir,
                        cell=(b_pos[0] + dx, b_pos[1] + dy),
                        source_cell=b_pos,
                    )
                    if recorded is None:
                        accepted = False
                if accepted:
                    detail = f"blocked moving {b_dir}"
                    dir_list = self._blocked_moves.setdefault((seg_id, b_pos), {}).setdefault(b_dir, [])
                    if detail not in dir_list:
                        dir_list.append(detail)

    def _current_segment_blocked_moves(self) -> Dict[Tuple[int, int], set]:
        if not self.global_map.current:
            return {}
        cur_seg, _ = self.global_map.resolve(self.global_map.segment, self.global_map.pos)
        extra: Dict[Tuple[int, int], set] = {}
        for (b_seg, b_pos), by_dir in self._blocked_moves.items():
            try:
                r_seg, r_pos = self.global_map.resolve(b_seg, b_pos)
            except Exception:  # noqa: BLE001
                continue
            if r_seg == cur_seg and by_dir:
                extra.setdefault(r_pos, set()).update(by_dir.keys())
        if hasattr(self.global_map, "segment_blocked_moves"):
            return self.global_map.segment_blocked_moves(cur_seg, extra)
        return extra

    def _local_blocked_cells(self) -> set:
        from execution.perception.pokemon.navigation import in_bounds
        from execution.strategist.pokemon.global_map.routes import blocked_target_cells

        local_blocked = set(self.global_map.local_blocked_cells())
        if not self.global_map.current:
            return local_blocked
        seg_blocked_moves = self._current_segment_blocked_moves()
        if not seg_blocked_moves:
            return local_blocked
        px, py = self.global_map.pos
        for target in blocked_target_cells(self.global_map, self.global_map.segment, seg_blocked_moves):
            rel = (target[0] - px, target[1] - py)
            if rel != (0, 0) and in_bounds(rel):
                local_blocked.add(rel)
        return local_blocked

    def _local_cell_kinds(self) -> Optional[Any]:
        if not self._identified:
            return None
        gmap = self.global_map
        return cell_kinds(
            self._identified,
            gmap.ledge_patterns,
            gmap.walk_patterns,
            self._screen_people(),
            gmap.left_ledge_patterns,
            self._local_blocked_cells(),
            global_map=gmap,
        )

    def _route_to_cell(
        self,
        cur_seg: int,
        start: Tuple[int, int],
        goal_cell: Tuple[int, int],
        walked: Any,
        seg_blocked: Any,
        local: Any,
    ) -> Tuple[Optional[str], Optional[int], Optional[Any]]:
        from execution.strategist.pokemon.global_map.routes import _snap, compress_moves, path_in_segment
        from execution.strategist.pokemon.global_map.text import project_route_next_leg

        gmap = self.global_map
        snapped = _snap(gmap, cur_seg, goal_cell, walked)
        found = (
            path_in_segment(gmap, cur_seg, start, snapped, walked, blocked_moves=seg_blocked)
            if snapped is not None
            else None
        )
        path_moves = compress_moves(found[1]) if (found is not None and found[1]) else None
        path_steps = len(found[1]) if found is not None else None
        next_leg = (
            project_route_next_leg(
                gmap,
                found[1],
                local_kinds=local,
                goal_rel=(goal_cell[0] - start[0], goal_cell[1] - start[1]),
            )
            if (found is not None and found[1])
            else None
        )
        return path_moves, path_steps, next_leg

    def _load_prior_episodes(self) -> List[EpisodeRecord]:
        if self.start_episode <= 0:
            return []
        prior_nums = sorted(n for n in saved_episode_reports(self._resume_dir) if n < self.start_episode)
        keep_from = set(prior_nums[-max(self.RECENT_EPISODES, self.MIN_NAMING_STEPS + 2):])
        episodes: List[EpisodeRecord] = []
        false_loss_episodes: set = set()
        for n in prior_nums:
            try:
                archive = load_episode_report(self._resume_dir, n)
                ep = archive.episode
                if ep.status == "lost_battle" and not is_real_battle_loss(ep):
                    false_loss_episodes.add(n)
                    ep.status = "completed"
                    ep.summary = sanitize_false_loss_summary(ep.summary)
                if not self._had_saved_party_artifact:
                    self._record_party_episode(ep, archive.strategist_calls)
                else:
                    digest = ep.supervisor_report.digest if getattr(ep, "supervisor_report", None) else ""
                    lvl = self.party.extract_player_level_from_text(digest)
                    if lvl is None and archive.strategist_calls:
                        for c in archive.strategist_calls:
                            if c.stage == "defeat_reflection":
                                idx = c.prompt.find("The battle, as the player fought it:")
                                end = c.prompt.find("The first image is the battle screen")
                                if idx != -1:
                                    lvl = self.party.extract_player_level_from_text(
                                        c.prompt[idx:end if end != -1 else len(c.prompt)]
                                    )
                    for m_tm_d in re.finditer(
                        r"\b(TM\s*\d{1,2}|HM\s*0?\d)[.!]?\s+(?:It's|It\s+is|contains|contained)\s+([A-Z][A-Z0-9 -]{2,14})[!.]?",
                        digest,
                        re.IGNORECASE,
                    ):
                        self.party.record_tm_move_name(m_tm_d.group(1), m_tm_d.group(2))
                    if lvl is not None:
                        self.party.record_active_level(lvl, episode_number=ep.n)
                    if self.party.is_real_battle_loss(ep):
                        self.party.record_defeat(episode_number=ep.n)
                    self.party.repair_corrupted_active_moves_from_episode(ep, archive.strategist_calls)
                    self.party.update_learned_moves_from_text(digest, episode_number=ep.n)
                if n in keep_from:
                    episodes.append(ep)
            except Exception as e:  # noqa: BLE001
                log_warn(f"Strategist: could not load episode {n} report from {self._resume_dir!r}: {e}",
                         self._parameters)
        if episodes and self.global_map.current:
            if getattr(self.global_map, "healed_shifts", None):
                for ep in episodes:
                    if ep.summary:
                        ep.summary = rewrite_healed_shifts_in_text(ep.summary, self.global_map)
                    if ep.supervisor_report is not None:
                        if ep.supervisor_report.narrative:
                            ep.supervisor_report.narrative = [
                                rewrite_healed_shifts_in_text(ln, self.global_map)
                                for ln in ep.supervisor_report.narrative
                            ]
                        if ep.supervisor_report.digest:
                            ep.supervisor_report.digest = rewrite_healed_shifts_in_text(
                                ep.supervisor_report.digest, self.global_map
                            )
            last_ep = episodes[-1]
            if last_ep.status == "lost_battle":
                record_events(
                    self.guide,
                    self.global_map,
                    (),
                    last_ep.n,
                    self._parameters,
                    episode_status="lost_battle",
                )
            if last_ep.supervisor_report is not None and last_ep.supervisor_report.narrative:
                self._ingest_narrative_blocked_moves(
                    last_ep.supervisor_report.narrative,
                    segment=self.global_map.segment,
                    end_pos=self.global_map.pos,
                )
            self.global_map.refresh(self.tiles._by_hash)
            if self.notepad.text.strip():
                sanitized = sanitize_stale_notepad_routes(
                    self.notepad.text,
                    self.global_map,
                    self._current_segment_blocked_moves(),
                )
                sanitized = sanitize_stale_notepad_bag_status(
                    sanitized,
                    self._healing_bag_empty,
                )
                if sanitized != self.notepad.text:
                    self.notepad.update(sanitized, episode_number=self.start_episode)
            for _k_path, k_node in tree_entries(self.knowledge):
                if k_node.description:
                    k_clean = sanitize_unentered_indoor_door_coords_in_text(k_node.description, self.global_map)
                    if k_clean != k_node.description:
                        k_node.description = k_clean
            g_front = self.goals.frontier()
            if g_front is not None and g_front.root.details:
                g_clean = sanitize_unentered_indoor_door_coords_in_text(g_front.root.details, self.global_map)
                if g_clean != g_front.root.details:
                    g_path = self.goals.path_to(g_front)
                    if g_path is not None:
                        self.goals.edit(g_path, details=g_clean, episode_number=self.start_episode)
        if false_loss_episodes:
            if (self.start_episode - 1) in false_loss_episodes and self.notepad.text.strip():
                cleaned_notes = sanitize_false_loss_notepad(self.notepad.text)
                if cleaned_notes != self.notepad.text:
                    self.notepad.update(cleaned_notes, episode_number=self.start_episode)
            if self.global_map.defeat_return is not None:
                if self.global_map.defeat_return.get("episode") in false_loss_episodes:
                    self.global_map.defeat_return = None
        return episodes

    @property
    def _vlm(self) -> VLM:
        if self._vlm_instance is None:
            if not self._strategist_vlm_model:
                log_error(f"{self.__class__.__name__} tried to make a VLM call but no "
                          f"strategist_vlm_model was given.", self._parameters)
            self._vlm_instance = VLM(self._strategist_vlm_model, self._strategist_vlm_kind)
        return self._vlm_instance

    def _vlm_call(self, stage: str, **kwargs: Any) -> Any:
        result, records = self._vlm_infer(stage, **kwargs)
        self.report.event_log.extend(records)
        return result

    def _vlm_infer(self, stage: str, **kwargs: Any) -> tuple:
        kwargs.setdefault("max_new_tokens", self._max_new_tokens)
        inferred = self._vlm.infer(**kwargs)
        result, meta = inferred["output"], inferred["meta"]
        texts = kwargs.get("texts")
        images = kwargs.get("images") or []
        records: List[StrategistVLMCallRecord] = []
        if isinstance(texts, list):
            responses = result if isinstance(result, list) else [result] * len(texts)
            token_counts = per_prompt_token_counts(meta, len(texts))
            for index, (prompt, response) in enumerate(zip(texts, responses)):
                call_images = images[index] if index < len(images) and isinstance(images[index], list) else images
                records.append(StrategistVLMCallRecord(
                    stage=stage, images=call_images, prompt=prompt, response=response,
                    input_tokens=token_counts[index][0], output_tokens=token_counts[index][1]))
        else:
            records.append(StrategistVLMCallRecord(
                stage=stage, images=images, prompt=texts, response=result,
                input_tokens=meta["input_tokens"], output_tokens=meta["output_tokens"]))
        return result, records

    def _vlm_caller(self, stage: str):
        def call(**kwargs: Any) -> Any:
            return self._vlm_call(stage, **kwargs)
        return call

    def _current_place(self) -> str:
        return self.global_map.place_label() if self.global_map.current else "unknown"

    def _current_frame(self) -> np.ndarray:
        return self._env.get_info()["core"]["current_frame"]

    def _env_done(self) -> bool:
        return bool(self._env._emulator.check_if_done())

    def _agent_state(self):
        return self._env.get_info()["pokemon_core"]["agent_state"]

    def _perceive(self, frame: np.ndarray, episode_number: int) -> str:
        state = self._agent_state()
        if state != AgentState.FREE_ROAM:
            self._identified = {}
            self._screen_tiles = describe_state_screen(state)
            return self._screen_tiles
        if has_bottom_dialogue_box(frame) or has_modal_preview_box(frame):
            self._identified = {}
            self._screen_tiles = describe_state_screen(AgentState.IN_DIALOGUE)
            return self._screen_tiles
        self.tiles.set_vlm_call(self._vlm_caller("perception"))
        self.tiles.record_tiles(frame, episode_number)
        self.global_map.refresh(self.tiles._by_hash)
        self._identified = self.tiles.identify_tiles(frame, global_map=self.global_map)
        if (
            self.global_map.current
            and self.global_map.pos is not None
            and getattr(self.global_map, "residual", (0, 0)) == (0, 0)
            and not getattr(self.global_map, "faded", False)
            and getattr(self.global_map, "pending", None) is None
            and int(getattr(self.global_map, "lost", 0) or 0) == 0
            and (not getattr(self.global_map, "trail", None) or self.global_map.trail[-1][0] == getattr(self.global_map, "step", None))
            and not self.global_map._blacks_out(frame, self.global_map.segment, self.global_map.pos, (0, 0))
        ):
            try:
                self.global_map.observe(frame, self._identified, record_visit=False)
            except (RecursionError, NameError, AttributeError, TypeError):
                raise
            except Exception as e:  # noqa: BLE001
                log_warn(f"GlobalMap.observe in _perceive skipped: {type(e).__name__}: {e}", self._parameters)
        if self.npcs is not None and self.global_map.current and self.global_map.pos is not None:
            try:
                self.npcs.refresh_screen(frame, self._identified, free=True)
            except (RecursionError, NameError, AttributeError, TypeError):
                raise
            except Exception as e:  # noqa: BLE001
                log_warn(f"NPCRegistry.refresh_screen in _perceive skipped: {type(e).__name__}: {e}", self._parameters)
        self._screen_tiles = verbalize_tiles(self._identified)
        return self._screen_tiles

    def _sanitize_episode_summary(self, summary: Optional[str]) -> Optional[str]:
        if not summary or not self.global_map.current:
            return summary
        low = summary.lower()
        if "cuttable tree" not in low and "small tree" not in low:
            return summary
        has_live_cuttable = any(
            "interactable object" in getattr(c, "tags", ())
            for c in self.global_map.current.values()
            if getattr(c, "kind", None) == "blocked"
        )
        if not has_live_cuttable and "cuttable tree" in low:
            return re.sub(r"\bcuttable\s+tree\b", "fruit-bearing tree", summary, flags=re.IGNORECASE)
        if has_live_cuttable and re.search(r"\b(?:arriving|reached|at|to)\b.*\b(?:small\s+(?:cuttable\s+)?tree|cuttable\s+tree)\b", summary, re.IGNORECASE):
            from execution.strategist.pokemon.global_map.text import cuttable_obstacle_info

            cut_items = cuttable_obstacle_info(self.global_map, blocked_moves=self._current_segment_blocked_moves())
            if cut_items:
                primary = cut_items[0]
                valid_coords = {primary["pos"], (primary["dx"], primary["dy"])}
                for ap in primary.get("approaches", ()):
                    if not ap.get("suspect_unwalked_hedge"):
                        valid_coords.add(ap["cell"])
                        valid_coords.add((ap["dx"], ap["dy"]))
                m_to = re.search(r"\b(?:to|at)\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", summary, re.IGNORECASE)
                if m_to:
                    c_mentioned = (int(m_to.group(1)), int(m_to.group(2)))
                    if c_mentioned not in valid_coords:
                        return re.sub(
                            r"\b(?:small\s+(?:cuttable\s+)?tree\s+and\s+sign|sign\s+and\s+small\s+(?:cuttable\s+)?tree|small\s+(?:cuttable\s+)?tree|cuttable\s+tree)\b",
                            "sign and bollards (no cuttable tree at this coordinate)",
                            summary,
                            flags=re.IGNORECASE,
                        )
        return summary

    def _recent_block(self) -> str:
        recent = self.report.episodes[-self.RECENT_EPISODES:]
        if not recent:
            return ""
        lines = [f"- episode {e.n}, task \"{e.task}\" "
                 f"[{e.status}]: {self._sanitize_episode_summary(e.summary) or 'no summary'}" for e in recent]
        return P.STRATEGIST_RECENT_BLOCK.replace("[RECENT]", "\n".join(lines))

    def _episode_lines(self) -> str:
        return "\n".join(f"- episode {e.n}: {e.task} [{e.status}]"
                         + (f": {self._sanitize_episode_summary(e.summary)}" if e.summary else "")
                         for e in self.report.episodes[-self.RECENT_EPISODES:])

    def _goal_completed_since_building_entry(self) -> bool:
        if not self.guide.events:
            return False
        event = self.guide.events[-1]
        for node in self.goals.tree.nodes():
            if node.status == "complete" and node.frontier_since is not None and node.frontier_since > event.episode:
                return True
        return False

    def _reconcile_knowledge_locations_with_global_map(self, episode_number: int) -> bool:
        from collections import Counter as _Counter
        gmap = self.global_map
        knowledge = self.knowledge
        if knowledge is None or gmap is None or not hasattr(gmap, "has_multiple_outdoor_localities"):
            return False
        building_true_loc: Dict[str, Tuple[str, Any]] = {}
        generic_bnames = {
            "house", "building", "room", "poké mart", "poke mart",
            "pokémon center", "pokemon center", "gym", "gatehouse",
        }
        name_counts: _Counter = _Counter()
        for bi in range(len(gmap.segments)):
            if not gmap.segments[bi] or bi in gmap.merged_into:
                continue
            b_info = gmap.info(bi)
            if b_info.kind == "building" and b_info.name:
                name_counts[b_info.name.strip().casefold()] += 1
        for bi in range(len(gmap.segments)):
            if not gmap.segments[bi] or bi in gmap.merged_into:
                continue
            b_info = gmap.info(bi)
            if b_info.kind != "building" or not b_info.name:
                continue
            b_clean = b_info.name.strip()
            if len(b_clean) < 4 or b_clean.casefold() in generic_bnames or name_counts[b_clean.casefold()] != 1:
                continue
            if "(" in b_clean:
                continue
            p_seg, p_pos = gmap.parent_with_pos(bi)
            if p_seg is None or p_pos is None or not gmap.has_multiple_outdoor_localities(p_seg):
                continue
            true_loc = gmap.area_label(p_seg, p_pos)
            all_locs = {l["name"] for l in gmap.outdoor_localities(p_seg) if l.get("name")}
            if true_loc in all_locs and len(all_locs) > 1:
                building_true_loc[b_clean] = (true_loc, all_locs - {true_loc})
        if not building_true_loc:
            return False
        paths_map = knowledge.tree.paths()
        loc_nodes: Dict[str, Tuple[Tuple[str, ...], Any]] = {}
        for path, node in paths_map.items():
            if len(path) == 3 and path[1] == "Locations":
                loc_nodes[path[2].strip().casefold()] = (path, node)
        changed = False
        for b_name, (true_loc, wrong_locs) in building_true_loc.items():
            b_pat = re.compile(rf"(?<!\w){re.escape(b_name)}(?!\w)", re.IGNORECASE)
            true_pat = re.compile(rf"(?<!\w){re.escape(true_loc)}(?!\w)", re.IGNORECASE)
            for w_loc in wrong_locs:
                w_entry = loc_nodes.get(w_loc.casefold())
                if w_entry is None:
                    continue
                w_path, w_node = w_entry
                desc = (w_node.description or "").strip()
                if not desc or not b_pat.search(desc):
                    continue
                sentences = re.split(r"(?<=[.!?])\s+", desc)
                kept_sents: List[str] = []
                moved_sents: List[str] = []
                for s in sentences:
                    if b_pat.search(s) and not true_pat.search(s):
                        s_fixed = re.sub(rf"(?<!\w){re.escape(w_loc)}(?!\w)", true_loc, s, flags=re.IGNORECASE)
                        moved_sents.append(s_fixed)
                    else:
                        kept_sents.append(s)
                if moved_sents and kept_sents:
                    new_w_desc = " ".join(kept_sents).strip()
                    knowledge.set_description(w_path, new_w_desc, episode_number=episode_number)
                    changed = True
                    t_entry = loc_nodes.get(true_loc.casefold())
                    if t_entry is not None:
                        t_path, t_node = t_entry
                        t_desc = (t_node.description or "").strip()
                        to_add = [ms for ms in moved_sents if ms.lower() not in t_desc.lower()]
                        if to_add:
                            new_t_desc = (t_desc + " " + " ".join(to_add)).strip()
                            knowledge.set_description(t_path, new_t_desc, episode_number=episode_number)
        return changed

    def _knowledge_context_block(self) -> str:
        if not has_recorded_knowledge(self.knowledge):
            return ""
        current_place = self._current_place() or ""
        place_words = [
            w.lower()
            for w in re.split(r"[^A-Za-z0-9]+", current_place)
            if len(w) >= 3 and w.lower() not in {"the", "and", "area", "overworld", "city", "town", "route", "floor"}
        ]
        place_phrases = [
            m.group(0).lower()
            for m in re.finditer(
                r"\b(?:route\s+\d+|[a-z]+\s+(?:city|town|forest|cave|tower|well|gym|house|lab|island|road|mountain|mt\.?\s*[a-z]+))\b",
                current_place.lower(),
            )
        ]
        lines: List[str] = []
        for path, node in tree_entries(self.knowledge):
            if len(path) < 2:
                continue
            desc = (node.description or "").strip()
            if not desc or (len(path) == 2 and desc in DEFAULT_CATEGORY_DESCRIPTIONS):
                continue
            if self.global_map.current:
                desc = sanitize_unentered_indoor_door_coords_in_text(desc, self.global_map)
            top = path[1]
            include = False
            if top in ("Active Story", "NPCs", "Game Lore", "Pokemon"):
                include = True
            elif top == "Locations" or len(path) >= 2:
                path_str = " > ".join(path).lower()
                text_str = f"{path_str} {desc.lower()}"
                if top not in ("Items", "Pokemon", "Game Control Meta") and (
                    any(ph in text_str for ph in place_phrases) or any(w in path_str for w in place_words)
                ):
                    include = True
            if include:
                rendered_desc = compact_active_story(desc) if top == "Active Story" else desc
                lines.append(f"- {' > '.join(path[1:])}: {rendered_desc}")
        if not lines:
            return ""
        return "\nWhat you know from your knowledge database:\n" + "\n".join(lines) + "\n"

    def _is_party_hp_low(self) -> bool:
        fought = self._fought_since_heal
        last_hp = self._last_battle_hp
        fought_after_hp = self._fought_since_last_hp
        if last_hp is not None and fought_after_hp <= 0:
            return last_hp[0] * 2 <= last_hp[1]
        if last_hp is not None:
            return (last_hp[0] * 2 <= last_hp[1]) or fought_after_hp >= 3
        return fought >= 3

    def _active_story_summary(self) -> str:
        if not has_recorded_knowledge(self.knowledge):
            return ""
        for path, node in tree_entries(self.knowledge):
            if len(path) == 2 and path[1] == "Active Story":
                desc = (node.description or "").strip()
                if desc and desc not in DEFAULT_CATEGORY_DESCRIPTIONS:
                    return compact_active_story(desc).strip()
        return ""

    def _route_terminus_unentered_door(self) -> Optional[Dict[str, Any]]:
        from execution.strategist.pokemon.global_map.text import sector

        gmap = self.global_map
        if not gmap.current:
            return None
        cur_seg, cur_pos = gmap.resolve(gmap.segment, gmap.pos)
        if gmap.info(cur_seg).kind == "building" or (
            hasattr(gmap, "is_indoor_building_segment") and gmap.is_indoor_building_segment(cur_seg)
        ):
            return None
        doors_here = gmap.reachable_door_list(cur_seg)
        if not doors_here:
            return None
        entered_cells: List[Tuple[int, int]] = []
        entered_dists: List[int] = []
        unentered_candidates: List[Tuple[int, Tuple[int, int], Dict[str, Any]]] = []
        for d in doors_here:
            cells = d.get("cells") or []
            if not cells:
                continue
            best_cell = min(cells, key=lambda c: abs(c[0] - cur_pos[0]) + abs(c[1] - cur_pos[1]))
            dist = abs(best_cell[0] - cur_pos[0]) + abs(best_cell[1] - cur_pos[1])
            if d.get("leads_to") is not None:
                entered_cells.extend(cells)
                entered_dists.append(dist)
            else:
                unentered_candidates.append((dist, best_cell, d))
        if not unentered_candidates:
            return None
        min_entered_dist = min(entered_dists) if entered_dists else None
        if min_entered_dist is not None and min_entered_dist < 35:
            return None
        if min_entered_dist is None:
            if len(unentered_candidates) > 1 or self._unvisited_pokemon_center_door_in_area() is not None:
                return None
            has_known_gym = any(
                "gym" in (gmap.info(s).name or "").lower()
                for s in range(len(gmap.segments))
                if gmap.segments[s]
            )
            if not has_known_gym:
                return None
        nearby_unentered = [item for item in unentered_candidates if item[0] <= 25]
        if len(nearby_unentered) > 1 or self._unvisited_pokemon_center_door_in_area() is not None:
            return None
        unentered_candidates.sort(key=lambda item: item[0])
        nearest_dist, nearest_cell, _ = unentered_candidates[0]
        if nearest_dist > 15 or nearest_dist == 0:
            return None
        if entered_cells:
            dist_from_entered = min(
                abs(nearest_cell[0] - ec[0]) + abs(nearest_cell[1] - ec[1])
                for ec in entered_cells
            )
            if dist_from_entered < 35:
                return None
        dx, dy = nearest_cell[0] - cur_pos[0], nearest_cell[1] - cur_pos[1]
        return {
            "dx": dx,
            "dy": dy,
            "steps": nearest_dist,
            "sector": sector(dx, dy),
            "cell": nearest_cell,
            "min_entered_dist": min_entered_dist if min_entered_dist is not None else 40,
        }

    def _unvisited_pokemon_center_door_in_area(self) -> Optional[Dict[str, Any]]:
        from execution.strategist.pokemon.global_map.routes import walked_squares
        from execution.strategist.pokemon.global_map.text import _obstacle_detour_info, sector

        gmap = self.global_map
        if not gmap.current:
            return None
        cur_seg, (px, py) = gmap.resolve(gmap.segment, gmap.pos)
        if gmap.info(cur_seg).kind == "building":
            return None
        if self._fought_since_heal <= 0 and self._fled_since_heal <= 0 and not self._is_party_hp_low():
            return None
        seg = gmap.segments[cur_seg]
        if not seg:
            return None
        for d in gmap.reachable_door_list(cur_seg):
            leads_to = d.get("leads_to")
            if leads_to is not None:
                lname = (gmap.info(gmap.resolve(leads_to, (0, 0))[0]).name or "").lower()
                if "center" in lname and "mart" not in lname:
                    return None
        walked = walked_squares(gmap, cur_seg)
        seg_blocked = self._current_segment_blocked_moves()
        local = self._local_cell_kinds()
        candidates: List[Dict[str, Any]] = []
        for d in gmap.reachable_door_list(cur_seg):
            if d.get("leads_to") is not None:
                continue
            cells = d.get("cells") or []
            if not cells:
                continue
            is_pc = False
            sign_rel = None
            for dc in cells:
                for ox in range(-3, 4):
                    for oy in range(-1, 2):
                        if (ox, oy) == (0, 0):
                            continue
                        nb = (dc[0] + ox, dc[1] + oy)
                        c = seg.get(nb)
                        if c is not None and "sign" in c.tags:
                            label = (
                                gmap.cell_facility_sign_label(cur_seg, nb)
                                if hasattr(gmap, "cell_facility_sign_label")
                                else None
                            )
                            if label == "Pokémon Center sign":
                                is_pc = True
                                sign_rel = (nb[0] - px, nb[1] - py)
                                break
                    if is_pc:
                        break
                if is_pc:
                    break
            if not is_pc:
                continue
            goal_cell = min(cells, key=lambda g: abs(g[0] - px) + abs(g[1] - py))
            dx, dy = goal_cell[0] - px, goal_cell[1] - py
            path_moves, path_steps, next_leg = self._route_to_cell(
                cur_seg, (px, py), goal_cell, walked, seg_blocked, local
            )
            detour_info = (
                _obstacle_detour_info(gmap, goal_cell, local, blocked_moves=seg_blocked)
                if path_moves is None
                else None
            )
            candidates.append({
                "dx": dx,
                "dy": dy,
                "steps": abs(dx) + abs(dy),
                "sector": sector(dx, dy) if (dx or dy) else "here",
                "cell": goal_cell,
                "sign_rel": sign_rel,
                "path_steps": path_steps,
                "path_moves": path_moves,
                "next_leg": next_leg,
                "detour_info": detour_info,
            })
        if not candidates:
            return None
        candidates.sort(key=lambda c: (c["path_steps"] is None, c["path_steps"] or c["steps"], c["steps"]))
        return candidates[0]

    def _needs_post_gym_defeat_preparation(self) -> bool:
        gmap = self.global_map
        if not gmap.current:
            return False
        if not self.party.needs_post_defeat_preparation():
            return False
        has_gym_defeat = any(
            "gym" in (
                (gmap.area_label(gmap.resolve(d["segment"], d["pos"])[0]) or "")
                + " "
                + (gmap.info(gmap.resolve(d["segment"], d["pos"])[0]).name or "")
            ).lower()
            for d in getattr(gmap, "defeats", ())
        )
        if not has_gym_defeat and getattr(gmap, "defeats", ()):
            sub = self.goals.frontier()
            if sub is not None:
                path_text = " ".join(self.goals.path_to(sub) or ()).lower()
                if any(kw in path_text for kw in ("gym", "leader")):
                    has_gym_defeat = True
        return has_gym_defeat

    def _sync_party_tms_from_knowledge(self) -> None:
        for path, node in tree_entries(self.knowledge):
            desc = node.description or ""
            if not desc:
                continue
            for m_tm in re.finditer(
                r"\b(TM\s*(\d{1,2})|HM\s*0?(\d))\s*\(\s*([A-Za-z][A-Za-z0-9 -]{2,14})\s*\)",
                desc,
            ):
                raw_code = m_tm.group(1)
                tm_num = m_tm.group(2)
                move_str = m_tm.group(4).strip().upper()
                self.party.record_tm_move_name(raw_code, move_str)
                if (
                    tm_num
                    and len(path) >= 2
                    and path[1] == "Items"
                    and not getattr(self.party, "tm_pocket_checked", False)
                ):
                    code = f"TM{int(tm_num):02d}"
                    if (
                        move_str not in (self.party.learned_moves or ())
                        and not self.party.is_tm_tried_or_incompatible(code)
                    ):
                        self.party.acquire_item(f"{int(tm_num):02d} {move_str}")
            if len(path) >= 2 and path[1] == "Pokemon":
                for m_fg in re.finditer(
                    r"\bin\s+place\s+of\s+([A-Za-z][A-Za-z0-9 -]{2,14}?)(?:\s+(?:at\s+level|to\s+cut|in\s+the)\b|[.,;)]|$)",
                    desc,
                    re.IGNORECASE,
                ):
                    self.party.record_forgotten_move(m_fg.group(1))

    def _unused_bag_tms_for_post_defeat_prep(self) -> List[str]:
        if not self._needs_post_gym_defeat_preparation():
            return []
        if getattr(self.party, "learned_move_since_defeat", False):
            return []
        self._sync_party_tms_from_knowledge()
        return self.party.unused_bag_tms(combat_only=True)

    def _is_defeat_subgoal_already_completed_in_knowledge(self, subgoal_desc: str) -> bool:
        desc_low = (subgoal_desc or "").lower()
        if not desc_low or any(
            kw in desc_low
            for kw in ("teach", "tm", "item menu", "pack", "buy", "restock", "potion", "poké mart", "poke mart", "department")
        ):
            return False
        route_nums = re.findall(r"\broute\s+(\d+)\b", desc_low)
        if not route_nums:
            return False
        completed_routes: set = set()
        for path, node in tree_entries(self.knowledge):
            if len(path) >= 2 and path[1] == "Locations":
                entry_text = (" ".join(path) + " " + (node.description or "")).lower()
                if "have all been defeated" in entry_text or "have been defeated" in entry_text:
                    for rn in re.findall(r"\broute\s+(\d+)\b", entry_text):
                        completed_routes.add(rn)
        return bool(completed_routes) and all(rn in completed_routes for rn in route_nums)

    def _post_gym_defeat_unvisited_door_in_area(self) -> Optional[Dict[str, Any]]:
        from execution.strategist.pokemon.global_map.routes import walked_squares
        from execution.strategist.pokemon.global_map.text import frontier_targets, sector

        gmap = self.global_map
        if not self._needs_post_gym_defeat_preparation():
            return None
        cur_seg, (px, py) = gmap.resolve(gmap.segment, gmap.pos)
        if gmap.info(cur_seg).kind == "building":
            return None
        subtree = self.goals.frontier()
        if subtree is None:
            return None
        path = self.goals.path_to(subtree) or ()
        path_text = " ".join(path).lower()
        if not any(kw in path_text for kw in ("gym", "leader")):
            return None
        seg = gmap.segments[cur_seg]
        if not seg:
            return None
        needs_shop_restock = bool(self._healing_bag_empty)
        doors_here = gmap.reachable_door_list(cur_seg)
        pc_cells: List[Tuple[int, int]] = []
        gym_cells: List[Tuple[int, int]] = []
        for d in doors_here:
            leads_to = d.get("leads_to")
            if leads_to is not None:
                lname = (gmap.info(gmap.resolve(leads_to, (0, 0))[0]).name or "").lower()
                if "center" in lname and "mart" not in lname:
                    pc_cells.extend(d.get("cells") or [])
                elif "gym" in lname:
                    gym_cells.extend(d.get("cells") or [])
        walked = walked_squares(gmap, cur_seg)
        seg_blocked = self._current_segment_blocked_moves()
        local = self._local_cell_kinds()
        candidates: List[Dict[str, Any]] = []
        for d in doors_here:
            leads_to = d.get("leads_to")
            shop_name: Optional[str] = None
            landmark_name: Optional[str] = None
            landmark_rem: str = ""
            if leads_to is not None:
                dest_seg = gmap.resolve(leads_to, (0, 0))[0]
                if dest_seg == cur_seg:
                    continue
                dest_label = (gmap.area_label(dest_seg) or gmap.info(dest_seg).name or "").strip()
                is_shop_dest = bool(
                    re.search(r"\b(?:mart|shop|department\s+store|bazaar|pharmacy)\b", dest_label, re.IGNORECASE)
                )
                is_gym_or_pc = bool(
                    re.search(r"\b(?:gym|pok[eé]mon\s+center)\b", dest_label, re.IGNORECASE)
                )
                if is_shop_dest:
                    if needs_shop_restock:
                        shop_name = dest_label
                    else:
                        continue
                elif not is_gym_or_pc:
                    br = gmap.branch_exploration(cur_seg, dest_seg)
                    if not br.get("exhausted", False) and not br.get("connector", False):
                        u_d = int(br.get("unentered_doors", 0) or 0)
                        u_f = int(br.get("frontiers", 0) or 0)
                        u_p = int(br.get("untalked_people", 0) or 0)
                        u_i = int(br.get("uncollected_items", 0) or 0)
                        if u_d > 0 or u_f >= 4 or u_p > 0 or u_i > 0:
                            landmark_name = dest_label or f"area #{dest_seg}"
                            rem_parts: List[str] = []
                            if u_d > 0:
                                rem_parts.append(f"{u_d} unentered interior door{'s' if u_d != 1 else ''}/stairs")
                            if u_f > 0:
                                rem_parts.append(f"{u_f} unexplored edge square{'s' if u_f != 1 else ''}")
                            if u_p > 0:
                                rem_parts.append(f"{u_p} untalked-to {'person' if u_p == 1 else 'people'}")
                            if u_i > 0:
                                rem_parts.append(f"{u_i} uncollected item{'s' if u_i != 1 else ''}")
                            landmark_rem = ", ".join(rem_parts)
                        else:
                            continue
                    else:
                        continue
                else:
                    continue
            cells = d.get("cells") or []
            if not cells:
                continue
            goal_cell = min(cells, key=lambda g: abs(g[0] - px) + abs(g[1] - py))
            dx, dy = goal_cell[0] - px, goal_cell[1] - py
            is_mart = shop_name is not None
            for dc in cells:
                for ox in range(-3, 4):
                    for oy in range(-1, 2):
                        if (ox, oy) == (0, 0):
                            continue
                        nb = (dc[0] + ox, dc[1] + oy)
                        c = seg.get(nb)
                        if c is not None and "sign" in c.tags:
                            label = (
                                gmap.cell_facility_sign_label(cur_seg, nb)
                                if hasattr(gmap, "cell_facility_sign_label")
                                else None
                            )
                            if label == "Poké Mart sign" and needs_shop_restock:
                                is_mart = True
                                break
                    if is_mart:
                        break
                if is_mart:
                    break
            in_town_hub = True
            if pc_cells or gym_cells:
                hub_dists = [
                    abs(goal_cell[0] - hc[0]) + abs(goal_cell[1] - hc[1])
                    for hc in (pc_cells + gym_cells)
                ]
                in_town_hub = min(hub_dists) <= 32
                if gym_cells and pc_cells:
                    min_pc_y = min(c[1] for c in pc_cells)
                    min_gym_y = min(c[1] for c in gym_cells)
                    if min_gym_y >= min_pc_y and goal_cell[1] < min_pc_y - 8:
                        in_town_hub = False
            if leads_to is None and not in_town_hub and not is_mart:
                continue
            path_moves, path_steps, next_leg = self._route_to_cell(
                cur_seg, (px, py), goal_cell, walked, seg_blocked, local
            )
            if shop_name is not None:
                c_kind = "known_shop"
            elif landmark_name is not None:
                c_kind = "partial_landmark"
            else:
                c_kind = "door"
            candidates.append({
                "kind": c_kind,
                "shop_name": shop_name,
                "landmark_name": landmark_name,
                "landmark_rem": landmark_rem,
                "is_mart": is_mart,
                "in_town_hub": in_town_hub,
                "dx": dx,
                "dy": dy,
                "steps": abs(dx) + abs(dy),
                "sector": sector(dx, dy) if (dx or dy) else "here",
                "cell": goal_cell,
                "path_steps": path_steps,
                "path_moves": path_moves,
                "next_leg": next_leg,
            })
        if candidates:
            candidates.sort(
                key=lambda c: (
                    c["kind"] != "known_shop",
                    not c["is_mart"],
                    c["kind"] != "partial_landmark",
                    not c["in_town_hub"],
                    c["path_steps"] is None,
                    c["path_steps"] or c["steps"],
                    c["steps"],
                )
            )
            best = candidates[0]
            if best["in_town_hub"] or best["is_mart"] or best["kind"] == "partial_landmark":
                return best
        if not needs_shop_restock:
            return None
        targets, _ = frontier_targets(gmap, local, blocked_moves=seg_blocked)
        if targets:
            t0 = targets[0]
            return {
                "kind": "frontier",
                "is_mart": False,
                "in_town_hub": True,
                "dx": t0["dx"],
                "dy": t0["dy"],
                "steps": t0["steps"],
                "sector": t0["sector"],
                "cell": (px + t0["dx"], py + t0["dy"]),
                "path_steps": t0.get("path_steps"),
                "path_moves": t0.get("path_moves"),
                "next_leg": t0.get("next_leg"),
            }
        return candidates[0] if candidates else None

    def _prioritized_town_progression_targets(self) -> List[Dict[str, Any]]:
        from execution.strategist.pokemon.global_map.routes import walked_squares
        from execution.strategist.pokemon.global_map.text import (
            _door_priority_tier,
            _mapped_paths_from_start,
            _obstacle_detour_info,
            _outdoor_town_door_context,
            _unentered_door_cues,
            sector,
        )

        gmap = self.global_map
        if not gmap.current:
            return []
        cur_seg, (px, py) = gmap.resolve(gmap.segment, gmap.pos)
        if gmap.info(cur_seg).kind != "outdoors":
            return []
        raw_doors = gmap.reachable_door_list(cur_seg)
        if not raw_doors:
            return []
        ctx = _outdoor_town_door_context(gmap, cur_seg, doors=raw_doors)
        walked = walked_squares(gmap, cur_seg)
        seg_blocked = self._current_segment_blocked_moves()
        local = self._local_cell_kinds()
        reached = _mapped_paths_from_start(gmap, blocked_moves=seg_blocked, local_kinds=local)
        targets: List[Dict[str, Any]] = []
        for d in raw_doors:
            lt = d.get("leads_to")
            if lt is not None and gmap.resolve(lt, (0, 0))[0] == cur_seg:
                continue
            cells = d.get("cells") or []
            if not cells:
                continue
            goal_cell = min(cells, key=lambda g: abs(g[0] - px) + abs(g[1] - py))
            dx, dy = goal_cell[0] - px, goal_cell[1] - py
            steps = abs(dx) + abs(dy)
            cues = _unentered_door_cues(gmap, cells, ctx=ctx) if lt is None else ""
            tier = _door_priority_tier(gmap, lt, cells, cues, ctx, cur_seg)
            if tier >= 4:
                continue
            p_moves, p_steps, next_leg = self._route_to_cell(
                cur_seg, (px, py), goal_cell, walked, seg_blocked, local
            )
            detour = (
                _obstacle_detour_info(gmap, goal_cell, local, reached=reached, blocked_moves=seg_blocked)
                if p_moves is None
                else None
            )
            sec = sector(dx, dy) if steps else "here"
            if lt is None:
                if "perimeter road exit/gatehouse candidate" in cues:
                    kind = "perimeter_exit"
                    label = f"unentered perimeter road-exit/gatehouse doorway at ({dx}, {dy}) ({steps} steps {sec}; `NOT entered yet`{cues})"
                elif any(s in cues for s in ("Poké Mart sign", "Pokémon Center sign", "Gym sign")):
                    kind = "facility_door"
                    label = f"unentered facility doorway at ({dx}, {dy}) ({steps} steps {sec}; `NOT entered yet`{cues})"
                elif "sign" in cues:
                    kind = "signed_door"
                    label = f"unentered sign-marked building doorway at ({dx}, {dy}) ({steps} steps {sec}; `NOT entered yet`{cues})"
                else:
                    kind = "unentered_door"
                    label = f"unentered building doorway at ({dx}, {dy}) ({steps} steps {sec}; `NOT entered yet`{cues})"
            else:
                br = gmap.branch_exploration(cur_seg, lt)
                area_name = gmap.area_label(lt)
                u_d = int(br.get("unentered_doors", 0) or 0)
                u_f = int(br.get("frontiers", 0) or 0)
                u_p = int(br.get("untalked_people", 0) or 0)
                rem: List[str] = []
                if u_d > 0:
                    rem.append(f"{u_d} unentered interior door{'s' if u_d != 1 else ''}/stairs")
                if u_f > 0:
                    rem.append(f"{u_f} unexplored edge square{'s' if u_f != 1 else ''}")
                if u_p > 0:
                    rem.append(f"{u_p} untalked-to {'person' if u_p == 1 else 'people'}")
                kind = "multi_floor_facility" if u_d > 0 else "partial_building"
                label = f"{area_name} doorway at ({dx}, {dy}) ({steps} steps {sec}; not fully explored: {', '.join(rem)} inside)"
            targets.append({
                "tier": tier,
                "kind": kind,
                "steps": steps,
                "dx": dx,
                "dy": dy,
                "sector": sec,
                "cell": goal_cell,
                "leads_to": lt,
                "label": label,
                "path_steps": p_steps,
                "path_moves": p_moves,
                "next_leg": next_leg,
                "detour": detour,
            })
        here_loc = gmap.area_label(cur_seg, (px, py))
        multi_loc = bool(hasattr(gmap, "has_multiple_outdoor_localities") and gmap.has_multiple_outdoor_localities(cur_seg))
        if multi_loc:
            targets = [t for t in targets if gmap.area_label(cur_seg, t["cell"]) == here_loc]
        targets.sort(
            key=lambda t: (
                t["tier"],
                t["path_steps"] is None,
                t["path_steps"] if t["path_steps"] is not None else t["steps"],
                t["steps"],
            )
        )
        return targets

    def _active_goal_unexhausted_door_in_area(self) -> Optional[Dict[str, Any]]:
        from execution.strategist.pokemon.global_map.routes import walked_squares
        from execution.strategist.pokemon.global_map.text import (
            _mapped_paths_from_start,
            _obstacle_detour_info,
            sector,
        )

        gmap = self.global_map
        if not gmap.current:
            return None
        cur_seg, (px, py) = gmap.resolve(gmap.segment, gmap.pos)
        if gmap.info(cur_seg).kind != "outdoors":
            return None
        sub = self.goals.frontier()
        if sub is None or not sub.root.description:
            return None
        goal_desc_low = sub.root.description.lower()
        walked = walked_squares(gmap, cur_seg)
        seg_blocked = self._current_segment_blocked_moves()
        local = self._local_cell_kinds()
        reached = _mapped_paths_from_start(gmap, blocked_moves=seg_blocked, local_kinds=local)
        for d in gmap.reachable_door_list(cur_seg):
            lt = d.get("leads_to")
            if lt is None:
                continue
            t_seg = gmap.resolve(lt, (0, 0))[0]
            if t_seg == cur_seg:
                continue
            br = gmap.branch_exploration(cur_seg, t_seg)
            if br.get("exhausted") or br.get("connector"):
                continue
            u_f = int(br.get("frontiers", 0) or 0)
            u_d = int(br.get("unentered_doors", 0) or 0)
            u_p = int(br.get("untalked_people", 0) or 0)
            if u_f == 0 and u_d == 0 and u_p == 0:
                continue
            t_info = gmap.info(t_seg)
            cand_names: List[str] = []
            for rn in (t_info.name, gmap.area_label(t_seg)):
                if not rn:
                    continue
                no_p = re.sub(r"\s*\([^)]*\)\s*", " ", rn).strip()
                if len(no_p) >= 4:
                    cand_names.append(no_p)
            if not any(re.search(rf"(?<!\w){re.escape(cn.lower())}(?!\w)", goal_desc_low) for cn in cand_names):
                continue
            cells = d.get("cells") or []
            if not cells:
                continue
            goal_cell = min(cells, key=lambda g: abs(g[0] - px) + abs(g[1] - py))
            dx, dy = goal_cell[0] - px, goal_cell[1] - py
            steps = abs(dx) + abs(dy)
            p_moves, p_steps, next_leg = self._route_to_cell(
                cur_seg, (px, py), goal_cell, walked, seg_blocked, local
            )
            detour = (
                _obstacle_detour_info(gmap, goal_cell, local, reached=reached, blocked_moves=seg_blocked)
                if p_moves is None
                else None
            )
            rem = []
            if u_f > 0:
                rem.append(f"{u_f} unexplored edge square{'s' if u_f != 1 else ''}")
            if u_d > 0:
                rem.append(f"{u_d} unentered interior door{'s' if u_d != 1 else ''}/stairs")
            if u_p > 0:
                rem.append(f"{u_p} untalked-to {'person' if u_p == 1 else 'people'}")
            return {
                "area_name": gmap.area_label(t_seg),
                "dx": dx,
                "dy": dy,
                "steps": steps,
                "sector": sector(dx, dy) if steps else "here",
                "rem_str": ", ".join(rem),
                "path_steps": p_steps,
                "path_moves": p_moves,
                "next_leg": next_leg,
                "detour": detour,
            }
        return None

    @staticmethod
    def _format_progression_target_route(target: Dict[str, Any]) -> str:
        leg_note = f" [next on-screen leg: {target['next_leg']}]" if target.get("next_leg") else ""
        if target.get("path_moves"):
            return f" (mapped route, {target['path_steps']} moves: {target['path_moves']}{leg_note})"
        detour = target.get("detour")
        if detour is not None and detour.get("frontier_rel") is not None and detour.get("frontier_moves"):
            f_leg = detour.get("frontier_next_leg")
            f_leg_note = f" [next on-screen leg: {f_leg}]" if f_leg else ""
            return (
                f" (nearest reachable unexplored edge toward this door is {detour['frontier_rel']}, "
                f"{detour.get('frontier_door_dist')} step(s) from door; mapped route, {detour['frontier_steps']} moves: "
                f"{detour['frontier_moves']}{f_leg_note})"
            )
        return ""

    def _cross_area_backtrack_target(self) -> Optional[Dict[str, Any]]:
        from execution.strategist.pokemon.global_map.routes import compress_moves, plan_route
        from execution.strategist.pokemon.global_map.text import project_route_next_leg, sector

        gmap = self.global_map
        if not gmap.current:
            return None
        cur_seg, _ = gmap.resolve(gmap.segment, gmap.pos)
        live = [
            si for si, seg in enumerate(gmap.segments)
            if seg and si not in gmap.merged_into and si != cur_seg
        ]
        if not live:
            return None
        notepad_text = self.notepad.text or ""
        active_story = self._active_story_summary() or ""
        subtree = self.goals.frontier()
        goal_desc = (subtree.root.description or "") if subtree is not None else ""
        imm_plan = ""
        m_imm = re.search(r"Immediate\s+plan\s*:\s*\n(.*)", notepad_text, re.IGNORECASE | re.DOTALL)
        if m_imm:
            imm_plan = m_imm.group(1).strip()
        imm_lines = [
            ln.strip()
            for ln in imm_plan.splitlines()
            if ln.strip()
            and not re.match(
                r"^-\s*(?:Latest|Town\s+progression|Route\s+terminus|Mandatory|Post-defeat|Cross-area)\b",
                ln.strip(),
                re.IGNORECASE,
            )
        ]
        first_step = imm_lines[0] if imm_lines else ""
        backtrack_text = f"{first_step}\n{active_story}\n{goal_desc}"
        if not re.search(
            r"\b(?:travel\s+back|return\s+to|go\s+back\s+to|head\s+back\s+to|backtrack\s+to|"
            r"returned\s+to\s+.*\s+at\s+the\s+|borrow\s+.*\s+from\s+the\s+|"
            r"obtain\s+.*\s+from\s+the\s+|deliver\s+.*\s+to\s+)",
            backtrack_text,
            re.IGNORECASE,
        ):
            return None
        town_words = ("city", "town", "village", "island", "lab", "house")
        best_cand = None
        for si in live:
            info = gmap.info(si)
            if info.kind != "outdoors":
                continue
            raw_names = [info.name] + [a[0] for a in (info.aliases or ())]
            for raw_name in raw_names:
                if not raw_name:
                    continue
                parts = [
                    p.strip()
                    for chunk in re.sub(r"\([^)]*\)", " ", raw_name).split(",")
                    for p in chunk.split("&")
                    if p.strip()
                ]
                for part in parts:
                    part_low = part.lower()
                    if len(part_low) < 4:
                        continue
                    is_town = any(w in part_low for w in town_words)
                    in_first = bool(re.search(rf"\b{re.escape(part_low)}\b", first_step.lower()))
                    in_story = bool(re.search(rf"\b{re.escape(part_low)}\b", active_story.lower()))
                    in_goal = bool(re.search(rf"\b{re.escape(part_low)}\b", goal_desc.lower()))
                    if (
                        (in_first and in_story)
                        or (in_goal and (in_story or in_first))
                        or (in_first and is_town and re.search(rf"\b(?:to|in|at)\s+{re.escape(part_low)}\b", first_step.lower()))
                    ):
                        plan = plan_route(gmap, [si])
                        if plan is not None and plan.get("hops"):
                            score = (int(in_first and in_story), int(in_goal), int(is_town), -plan["cost"])
                            if best_cand is None or score > best_cand[0]:
                                best_cand = (score, si, part, plan)
        if best_cand is None:
            return None
        _, target_seg, target_name, plan = best_cand
        hops = plan["hops"]
        first = hops[0]
        dx = first["depart"][0] - first["start"][0]
        dy = first["depart"][1] - first["start"][1]
        steps = abs(dx) + abs(dy)
        sec = sector(dx, dy) if steps else "here"
        next_area = gmap.area_label(first["to"])
        chain = " -> ".join([gmap.area_label(hops[0]["from"])] + [gmap.area_label(h["to"]) for h in hops])
        local = self._local_cell_kinds()
        p_moves = compress_moves(first["moves"]) if first.get("moves") else None
        p_steps = len(first["moves"]) if first.get("moves") is not None else None
        next_leg = (
            project_route_next_leg(gmap, first["moves"], local_kinds=local, goal_rel=(dx, dy))
            if first.get("moves")
            else None
        )
        leg_note = f" [next on-screen leg: {next_leg}]" if next_leg else ""
        if p_moves:
            route_note = f" (mapped route, {p_steps} moves: {p_moves}{leg_note})"
        elif p_steps == 0:
            route_note = f" (standing at the doorway; walk {first.get('direction') or 'through'} into {next_area})"
        else:
            route_note = ""
        return {
            "target_seg": target_seg,
            "target_name": target_name,
            "target_label": gmap.area_label(target_seg),
            "plan": plan,
            "chain": chain,
            "n_doors": len(hops),
            "next_seg": first["to"],
            "next_area": next_area,
            "dx": dx,
            "dy": dy,
            "steps": steps,
            "sector": sec,
            "path_steps": p_steps,
            "path_moves": p_moves,
            "next_leg": next_leg,
            "route_note": route_note,
            "first_step": first_step,
            "active_story": active_story,
        }

    def _advance_frontier(self, n: int) -> None:
        frontier = self.goals.frontier()
        if frontier is not None:
            frontier_path = self.goals.path_to(frontier)
            if frontier_path is not None:
                self.goals.set_frontier(frontier_path, n, episode_number=n)

    def _complete_goal_and_advance(self, path: Any, note: str, n: int) -> Optional[Tuple[Any, Any]]:
        self.goals.set_status(path, "complete", note, episode_number=n)
        self._advance_frontier(n)
        subtree = self.goals.frontier()
        if subtree is None:
            return None
        new_path = self.goals.path_to(subtree)
        if new_path is None:
            return None
        return subtree, new_path

    def _add_excursion_goal(self, path: Any, description: str, details: str, source_description: str, n: int) -> None:
        self.goals.add_under(
            path,
            GoalNode(
                description=description,
                details=details,
                source="excursion",
                source_description=source_description,
                achievable_without_subgoals=n,
                frontier_since=n,
            ),
            episode_number=n,
        )
        self.goals.edit(path, achievable_without_subgoals=None, episode_number=n)
        self._advance_frontier(n)

    def _sync_excursion_goal(self, n: int) -> None:
        from execution.strategist.pokemon.global_map.text import frontier_targets

        gmap = self.global_map
        if not gmap.current:
            return
        subtree = self.goals.frontier()
        if subtree is None:
            return
        path = self.goals.path_to(subtree)
        if path is None:
            return
        cur_seg, cur_pos = gmap.resolve(gmap.segment, gmap.pos)
        seg_kind = gmap.info(cur_seg).kind

        m_area_goal = re.search(r"\bExplore\b.*\bin\s+area\s+#(\d+)\b", subtree.root.description or "", re.IGNORECASE)
        goal_seg_id = (
            gmap.resolve(int(m_area_goal.group(1)), (0, 0))[0]
            if (m_area_goal and 0 <= int(m_area_goal.group(1)) < len(gmap.segments))
            else None
        )
        backtrack = self._cross_area_backtrack_target()
        if backtrack is not None and (
            is_broad_area_exploration_goal(subtree.root.description, subtree.root.details)
            or (goal_seg_id is not None and goal_seg_id != cur_seg)
            or "travel back to" in (subtree.root.description or "").lower()
            or "return to" in (subtree.root.description or "").lower()
        ):
            t_name = backtrack["target_name"]
            new_desc = (
                f"Travel back to {t_name} ({backtrack['target_label']}) to complete the story objective there"
                if "travel back to" not in (subtree.root.description or "").lower()
                else subtree.root.description
            )
            story_note = f" Story context: {backtrack['active_story']}" if backtrack.get("active_story") else ""
            new_details = (
                f"Shortest route to {t_name}: {backtrack['chain']} ({backtrack['n_doors']} door(s)). "
                f"From {gmap.area_label(cur_seg)} at {cur_pos}, head to the doorway leading to "
                f"{backtrack['next_area']} at ({backtrack['dx']}, {backtrack['dy']}) "
                f"({backtrack['steps']} steps {backtrack['sector']}){backtrack['route_note']}."
                f"{story_note}"
            )
            parent = self.goals.tree.at(path[:-1]) if len(path) > 1 else None
            taken = {c.root.description.strip().lower() for c in (parent.subtrees if parent else ()) if c is not subtree}
            if new_desc.strip().lower() in taken:
                new_desc = f"{new_desc} (from {gmap.area_label(cur_seg)})"
            if subtree.root.description != new_desc or subtree.root.details != new_details:
                self.goals.edit(
                    path,
                    description=new_desc,
                    details=new_details,
                    achievable_without_subgoals=n,
                    episode_number=n,
                )
            return

        if seg_kind == "building":
            parent_seg = gmap.parent(cur_seg)
            if (
                parent_seg is not None
                and gmap.info(parent_seg).kind == "outdoors"
                and gmap.branch_exploration(parent_seg, cur_seg)["exhausted"]
                and (
                    is_broad_area_exploration_goal(subtree.root.description, subtree.root.details)
                    or "visit the city with the" in (subtree.root.description or "").lower()
                )
            ):
                doors_here = gmap.reachable_door_list(cur_seg)
                exit_doors = [
                    d for d in doors_here
                    if d.get("leads_to") is not None and gmap.resolve(d["leads_to"], (0, 0))[0] == parent_seg
                ]
                if exit_doors and exit_doors[0].get("cells"):
                    from execution.strategist.pokemon.global_map.routes import _snap, compress_moves, path_in_segment, walked_squares

                    ec = min(exit_doors[0]["cells"], key=lambda c: abs(c[0] - cur_pos[0]) + abs(c[1] - cur_pos[1]))
                    edx, edy = ec[0] - cur_pos[0], ec[1] - cur_pos[1]
                    walked_c = walked_squares(gmap, cur_seg)
                    snapped_c = _snap(gmap, cur_seg, ec, walked_c)
                    found_c = (
                        path_in_segment(gmap, cur_seg, cur_pos, snapped_c, walked_c, blocked_moves=self._current_segment_blocked_moves())
                        if snapped_c is not None
                        else None
                    )
                    r_note = (
                        f" ({len(found_c[1])} moves: {compress_moves(found_c[1])})"
                        if (found_c is not None and found_c[1])
                        else ""
                    )
                    parent_label = gmap.area_label(parent_seg)
                    cur_label = gmap.area_label(cur_seg)
                    new_details = (
                        f"{cur_label} has already been visited and has 0 unexplored edges or unentered interior doors. "
                        f"Exit {cur_label} immediately via the exit door at ({edx}, {edy}){r_note} back into "
                        f"{parent_label} to resume exploring the remaining unentered doorways and unexplored perimeter edges."
                    )
                    if subtree.root.details != new_details:
                        self.goals.edit(
                            path,
                            details=new_details,
                            achievable_without_subgoals=n,
                            episode_number=n,
                        )
            return

        doors_here = gmap.reachable_door_list(cur_seg)
        entered_dists = [
            min(abs(c[0] - cur_pos[0]) + abs(c[1] - cur_pos[1]) for c in (d.get("cells") or []))
            for d in doors_here
            if d.get("leads_to") is not None and (d.get("cells") or [])
        ]
        min_entered_dist = min(entered_dists) if entered_dists else None

        unvisited_pc = self._unvisited_pokemon_center_door_in_area()
        if unvisited_pc is not None:
            pc_dx, pc_dy = unvisited_pc["dx"], unvisited_pc["dy"]
            pc_steps, pc_sec = unvisited_pc["steps"], unvisited_pc["sector"]
            if unvisited_pc.get("path_moves"):
                pc_route = f" (mapped route, {unvisited_pc['path_steps']} moves: {unvisited_pc['path_moves']})"
            elif unvisited_pc.get("detour_info") and unvisited_pc["detour_info"].get("frontier_moves"):
                di = unvisited_pc["detour_info"]
                pc_route = (
                    f" (nearest reachable unexplored edge toward this door is {di['frontier_rel']}, "
                    f"mapped route, {di['frontier_steps']} moves: {di['frontier_moves']})"
                )
            else:
                pc_route = ""
            pc_desc = (
                "Enter the unentered Pokémon Center doorway in this town, heal your party at the counter "
                "to set the local respawn checkpoint, and exit back outside"
            )
            pc_details = (
                f"The Pokémon Center doorway in this town is at relative ({pc_dx}, {pc_dy}) ({pc_steps} steps "
                f"{pc_sec} from current position {cur_pos}, `NOT entered yet`){pc_route}. Walk to ({pc_dx}, {pc_dy}), "
                f"enter the Pokémon Center, talk to the nurse at the counter to restore full HP/PP and register "
                f"this town as your respawn checkpoint, and exit back outside before entering a Gym."
            )
            if subtree.root.source == "excursion" and "respawn checkpoint" in (subtree.root.description or ""):
                if subtree.root.description != pc_desc or subtree.root.details != pc_details:
                    self.goals.edit(
                        path,
                        description=pc_desc,
                        details=pc_details,
                        achievable_without_subgoals=n,
                        episode_number=n,
                    )
                return
            if "respawn checkpoint" not in (subtree.root.description or ""):
                self._add_excursion_goal(
                    path,
                    pc_desc,
                    pc_details,
                    "Unentered Pokémon Center discovered in town after battles without healing",
                    n,
                )
                return

        if subtree.root.source == "excursion" and "respawn checkpoint" in (subtree.root.description or ""):
            if self._fought_since_heal == 0 or unvisited_pc is None:
                advanced = self._complete_goal_and_advance(
                    path,
                    "Healed at the town Pokémon Center and registered the local respawn checkpoint.",
                    n,
                )
                if advanced is None:
                    return
                subtree, path = advanced

        if subtree.root.source == "defeat" and self._is_defeat_subgoal_already_completed_in_knowledge(
            subtree.root.description or ""
        ):
            advanced = self._complete_goal_and_advance(
                path,
                "Route trainers and landmarks in this preparation subgoal were already completed earlier according to the knowledge database.",
                n,
            )
            if advanced is None:
                return
            subtree, path = advanced

        if subtree.root.source in ("excursion", "defeat") and "teach a compatible TM" in (
            subtree.root.description or ""
        ):
            if not self._needs_post_gym_defeat_preparation() or not self._unused_bag_tms_for_post_defeat_prep():
                advanced = self._complete_goal_and_advance(
                    path,
                    "Taught a TM from the bag or checked all available bag TMs after the Gym defeat.",
                    n,
                )
                if advanced is None:
                    return
                subtree, path = advanced

        unused_tms = self._unused_bag_tms_for_post_defeat_prep()
        if unused_tms and any(kw in " ".join(path).lower() for kw in ("gym", "leader")):
            tm_list_str = ", ".join(unused_tms)
            tm_desc = (
                f"Open the Start menu and teach a compatible TM from your bag ({tm_list_str}) to strengthen "
                f"your active Pokémon's moveset before re-challenging the Gym Leader"
            )
            tm_details = (
                f"Your party lost the Gym battle at Lv. {self.party.last_defeat_party_level or self.party.active_pokemon_level or '?'} "
                f"and has not yet gained a level or learned a stronger move since that defeat, while your bag "
                f"contains unused TMs ({tm_list_str}). Open the Start menu (`Menu(...)`), select ITEM/PACK, and "
                f"use {unused_tms[0]} (or {', '.join(unused_tms[1:]) if len(unused_tms) > 1 else 'an available TM'}) "
                f"to teach a stronger move to your active Pokémon (replacing a non-damaging stat move "
                f"if all 4 move slots are full), then close the menu."
            )
            if subtree.root.source in ("excursion", "defeat") and "teach a compatible TM" in (
                subtree.root.description or ""
            ):
                if subtree.root.description != tm_desc or subtree.root.details != tm_details:
                    self.goals.edit(
                        path,
                        description=tm_desc,
                        details=tm_details,
                        achievable_without_subgoals=n,
                        episode_number=n,
                    )
                return
            self._add_excursion_goal(
                path,
                tm_desc,
                tm_details,
                "Teach an unused TM from the bag after a Gym defeat with unchanged party readiness",
                n,
            )
            return

        post_defeat_door = self._post_gym_defeat_unvisited_door_in_area()
        is_post_defeat_door_excursion = bool(
            subtree.root.source == "excursion"
            and (
                "restock Potions" in (subtree.root.description or "")
                or "before re-challenging the Gym Leader" in (subtree.root.description or "")
            )
            and "teach a compatible TM" not in (subtree.root.description or "")
        )
        if is_post_defeat_door_excursion:
            if not self._needs_post_gym_defeat_preparation() or post_defeat_door is None:
                advanced = self._complete_goal_and_advance(
                    path,
                    "Restocked healing items or completed town facility preparation after the Gym defeat.",
                    n,
                )
                if advanced is None:
                    return
                subtree, path = advanced
                is_post_defeat_door_excursion = False

        if post_defeat_door is not None:
            sdx, sdy = post_defeat_door["dx"], post_defeat_door["dy"]
            ssteps, ssec = post_defeat_door["steps"], post_defeat_door["sector"]
            sroute = (
                f" (mapped route, {post_defeat_door['path_steps']} moves: {post_defeat_door['path_moves']})"
                if post_defeat_door.get("path_moves")
                else ""
            )
            if post_defeat_door.get("kind") == "known_shop":
                sname = post_defeat_door.get("shop_name") or "Poké Mart"
                shop_desc = (
                    f"Walk to {sname} at ({sdx}, {sdy}), enter the doorway, and buy Potions or healing supplies "
                    f"from the shop clerk before re-challenging the Gym Leader"
                )
                shop_details = (
                    f"Your bag has 0 healing items (`healing_bag_empty`) after losing a battle, and {sname} is in this "
                    f"town at relative ({sdx}, {sdy}) ({ssteps} steps {ssec} from current position {cur_pos}){sroute}. "
                    f"Walk to ({sdx}, {sdy}), enter {sname}, buy as many Potions or Super Potions as you can afford "
                    f"from the clerk behind the counter, and exit back outside before returning to the battle."
                )
            elif post_defeat_door.get("kind") == "partial_landmark":
                lname = post_defeat_door.get("landmark_name") or "the town facility"
                lrem = post_defeat_door.get("landmark_rem") or "unexplored interior squares"
                shop_desc = (
                    f"Walk to {lname} at ({sdx}, {sdy}), enter the doorway, and explore its remaining interior "
                    f"to battle trainers or obtain rewards before re-challenging the Gym Leader"
                )
                shop_details = (
                    f"Your party lost the Gym battle at Lv. {self.party.last_defeat_party_level or self.party.active_pokemon_level or '?'} "
                    f"and has not yet gained a level or learned a new move since that defeat, while {lname} in this town "
                    f"at relative ({sdx}, {sdy}) ({ssteps} steps {ssec} from current position {cur_pos}){sroute} is "
                    f"not fully explored ({lrem} inside). Walk to ({sdx}, {sdy}), enter {lname}, reveal the remaining "
                    f"interior squares, and talk to or battle the people inside to gain experience and rewards before "
                    f"returning to the Gym."
                )
            elif post_defeat_door.get("kind") == "frontier":
                shop_desc = (
                    f"Explore the unmapped town street at ({sdx}, {sdy}) to uncover town shop or facility "
                    f"doorways and restock Potions or supplies before re-challenging the Gym Leader"
                )
                shop_details = (
                    f"Your bag has 0 healing items (`healing_bag_empty`) and your party has not gained levels or "
                    f"supplies since losing the Gym battle. Walk {ssteps} steps {ssec} to ({sdx}, {sdy}){sroute} "
                    f"to uncover unmapped town building doorways (such as a Poké Mart or Department Store) and "
                    f"restock Potions before returning to the Gym."
                )
            else:
                shop_desc = (
                    f"Enter the unentered town building doorway at ({sdx}, {sdy}) to explore the facility "
                    f"and restock Potions or supplies before re-challenging the Gym Leader"
                )
                shop_details = (
                    f"Your party lost the Gym battle without gaining a level since that defeat, and there is an "
                    f"unentered building doorway in this town at relative ({sdx}, {sdy}) ({ssteps} steps {ssec} from "
                    f"current position {cur_pos}, `NOT entered yet`){sroute}. Walk to and enter ({sdx}, {sdy}) to "
                    f"explore the building, talk to the people inside, and buy Potions or obtain supplies/experience "
                    f"before returning to the Gym."
                )
            if is_post_defeat_door_excursion:
                if subtree.root.description != shop_desc or subtree.root.details != shop_details:
                    self.goals.edit(
                        path,
                        description=shop_desc,
                        details=shop_details,
                        achievable_without_subgoals=n,
                        episode_number=n,
                    )
                return
            if not is_post_defeat_door_excursion:
                self._add_excursion_goal(
                    path,
                    shop_desc,
                    shop_details,
                    "Restock healing items or explore unexhausted town buildings after Gym defeat",
                    n,
                )
                return

        terminus = self._route_terminus_unentered_door()
        is_indoor_here = (
            gmap.info(cur_seg).kind == "building"
            or (hasattr(gmap, "is_indoor_building_segment") and gmap.is_indoor_building_segment(cur_seg))
        )
        if subtree.root.source == "excursion" and terminus is None:
            unentered_here = [d for d in doors_here if d.get("leads_to") is None and d.get("cells")]
            if (
                (is_indoor_here and "at the end of the route" in (subtree.root.description or "").lower())
                or (min_entered_dist is not None and min_entered_dist <= 25)
                or len(unentered_here) >= 2
            ):
                advanced = self._complete_goal_and_advance(
                    path,
                    "Completed the route excursion and arrived at the next destination.",
                    n,
                )
                if advanced is None:
                    return
                subtree, path = advanced

        if self._is_party_hp_low():
            return

        story = self._active_story_summary()
        story_suffix = f" Active story context: {story}" if story else ""

        if terminus is not None:
            dx, dy = terminus["dx"], terminus["dy"]
            steps, sec = terminus["steps"], terminus["sector"]
            min_ent = terminus["min_entered_dist"]
            landmark_desc = (
                f"Enter the unentered building doorway at ({dx}, {dy}) at the end of the route, "
                f"talk to the person inside, and take any outgoing staircase/doorway or exit back outside"
            )
            landmark_details = (
                f"You have reached an unentered building doorway at ({dx}, {dy}) ({steps} steps {sec} "
                f"from current position {cur_pos}, while previously visited town buildings are {min_ent}+ "
                f"steps away). Enter ({dx}, {dy}), talk to the person or complete the event inside, and "
                f"then take the outgoing staircase/doorway inside (if it is a connector/gatehouse building) "
                f"or exit back out the front entrance mat (if it is a small 1-door single-room house) in the "
                f"same episode.{story_suffix}"
            )
            if subtree.root.source == "excursion":
                if subtree.root.description != landmark_desc or subtree.root.details != landmark_details:
                    self.goals.edit(
                        path,
                        description=landmark_desc,
                        details=landmark_details,
                        achievable_without_subgoals=n,
                        episode_number=n,
                    )
                return
            if f"({dx}, {dy})" not in (subtree.root.description or ""):
                self._add_excursion_goal(
                    path,
                    landmark_desc,
                    landmark_details,
                    "Unentered building doorway reached at the terminus of a distant route excursion",
                    n,
                )
            return

        if is_broad_area_exploration_goal(subtree.root.description, subtree.root.details):
            prog_targets = self._prioritized_town_progression_targets()
            if prog_targets:
                top_t = prog_targets[0]
                top_route = self._format_progression_target_route(top_t)
                checklist_items = [
                    f"({i}) {t['label']}{self._format_progression_target_route(t)}"
                    for i, t in enumerate(prog_targets[:4], 1)
                ]
                new_details = (
                    f"Prioritize checking major progression portals and unexhausted town facilities ahead of minor "
                    f"street-edge squares: {'; '.join(checklist_items)}. Highest priority right now: walk to and enter "
                    f"the {top_t['label']}{top_route}."
                )
                new_desc = subtree.root.description
                if (
                    top_t.get("leads_to") is None
                    and new_desc
                    and re.search(r"\bExplore\s+the\s+remaining\s+unexplored\s+edge\s+and\s+enter\b", new_desc, re.IGNORECASE)
                ):
                    new_desc = re.sub(
                        r"\bExplore\s+the\s+remaining\s+unexplored\s+edge\s+and\s+enter\b",
                        "Enter",
                        new_desc,
                        flags=re.IGNORECASE,
                    )
                if subtree.root.details != new_details or subtree.root.description != new_desc:
                    self.goals.edit(
                        path,
                        description=new_desc,
                        details=new_details,
                        achievable_without_subgoals=n,
                        episode_number=n,
                    )
            elif (
                subtree.root.details
                and subtree.root.details.startswith("Prioritize checking major progression portals")
                and gmap.info(cur_seg).kind == "outdoors"
            ):
                doors_cur = [
                    d for d in gmap.reachable_door_list(cur_seg)
                    if d.get("leads_to") is not None and gmap.resolve(d["leads_to"], (0, 0))[0] != cur_seg
                ]
                if len(doors_cur) == 1 and doors_cur[0].get("cells"):
                    from execution.strategist.pokemon.global_map.routes import _snap, compress_moves, path_in_segment, walked_squares
                    from execution.strategist.pokemon.global_map.text import project_route_next_leg, sector

                    dc = min(doors_cur[0]["cells"], key=lambda c: abs(c[0] - cur_pos[0]) + abs(c[1] - cur_pos[1]))
                    ddx, ddy = dc[0] - cur_pos[0], dc[1] - cur_pos[1]
                    dsteps = abs(ddx) + abs(ddy)
                    dsec = sector(ddx, ddy) if dsteps else "here"
                    walked_c = walked_squares(gmap, cur_seg)
                    snapped_c = _snap(gmap, cur_seg, dc, walked_c)
                    found_c = (
                        path_in_segment(gmap, cur_seg, cur_pos, snapped_c, walked_c, blocked_moves=self._current_segment_blocked_moves())
                        if snapped_c is not None
                        else None
                    )
                    leg_c = (
                        project_route_next_leg(gmap, found_c[1], goal_rel=(ddx, ddy))
                        if (found_c is not None and found_c[1])
                        else None
                    )
                    leg_note = f" [next on-screen leg: {leg_c}]" if leg_c else ""
                    r_note = (
                        f" (mapped route, {len(found_c[1])} moves: {compress_moves(found_c[1])}{leg_note})"
                        if (found_c is not None and found_c[1])
                        else ""
                    )
                    d_name = gmap.area_label(doors_cur[0]["leads_to"])
                    new_details = (
                        f"Walk directly to and enter the {d_name} doorway at ({ddx}, {ddy}) ({dsteps} steps {dsec}){r_note} "
                        f"without detouring to peripheral outdoor unexplored edge squares."
                    )
                    if subtree.root.details != new_details:
                        self.goals.edit(
                            path,
                            details=new_details,
                            achievable_without_subgoals=n,
                            episode_number=n,
                        )
                else:
                    self.goals.edit(path, details=None, achievable_without_subgoals=n, episode_number=n)
            return
        elif (
            subtree.root.details
            and gmap.info(cur_seg).kind == "outdoors"
            and (
                subtree.root.details.startswith("Prioritize checking major progression portals")
                or " has already been visited and has 0 unexplored edges or unentered interior doors. Exit " in subtree.root.details
            )
        ):
            self.goals.edit(path, details=None, achievable_without_subgoals=n, episode_number=n)

        goal_door = self._active_goal_unexhausted_door_in_area()
        if goal_door is not None:
            g_route = self._format_progression_target_route(goal_door)
            new_details = (
                f"{goal_door['area_name']} is NOT fully explored ({goal_door['rem_str']} remain reachable inside). "
                f"Walk to and enter the {goal_door['area_name']} doorway at ({goal_door['dx']}, {goal_door['dy']}) "
                f"({goal_door['steps']} steps {goal_door['sector']}){g_route} to explore its remaining reachable "
                f"interior edges and talk to the remaining people inside."
            )
            if subtree.root.details != new_details:
                self.goals.edit(
                    path,
                    details=new_details,
                    achievable_without_subgoals=n,
                    episode_number=n,
                )
            return

        if subtree.root.source == "excursion":
            return

        desc_lower = (subtree.root.description or "").lower()
        is_gym_goal = any(kw in desc_lower for kw in ("gym", "leader"))
        if not is_gym_goal:
            return
        if any(c.root.source == "excursion" and c.root.status == "complete" for c in subtree.subtrees):
            return
        if min_entered_dist is None or min_entered_dist < 35:
            return
        local = self._local_cell_kinds()
        targets, _ = frontier_targets(gmap, local, blocked_moves=self._current_segment_blocked_moves())
        if not targets or targets[0]["steps"] > 15:
            return
        notepad_text = self.notepad.text or ""
        if re.search(
            r"Immediate plan:\s*\n\s*1\.\s*(?:Walk|Return|Head|Go)\s+(?:back\s+)?(?:west|south|to\s+.*\b(?:Pok[eé]mon\s+Center|Gym|City|Town))",
            notepad_text,
            re.IGNORECASE,
        ):
            return
        nearest = targets[0]
        excursion_desc = (
            "Traverse the current outdoor route to battle trainers, explore the route frontier, "
            "and visit any landmark at the end of the route"
        )
        excursion_details = (
            f"Advance along the unexplored route frontier (nearest unexplored edge at "
            f"({nearest['dx']}, {nearest['dy']}), {nearest['steps']} steps {nearest['sector']}), "
            f"battle trainers along the path for experience, and enter any unentered building doorway "
            f"at the end of the route before returning to challenge the Gym Leader.{story_suffix}"
        )
        self._add_excursion_goal(
            path,
            excursion_desc,
            excursion_details,
            "Active outdoor route excursion far from the Gym",
            n,
        )

    def _fill(self, prompt: str) -> str:
        notepad_text = self.notepad.text.strip()
        if notepad_text and self.global_map.current:
            notepad_text = sanitize_stale_notepad_routes(
                notepad_text,
                self.global_map,
                self._current_segment_blocked_moves(),
            )
        unvisited_pc = self._unvisited_pokemon_center_door_in_area()
        if unvisited_pc is not None:
            pdx, pdy = unvisited_pc["dx"], unvisited_pc["dy"]
            if unvisited_pc.get("path_moves"):
                p_route = f" (mapped route, {unvisited_pc['path_steps']} moves: {unvisited_pc['path_moves']})"
            elif unvisited_pc.get("detour_info") and unvisited_pc["detour_info"].get("frontier_moves"):
                di = unvisited_pc["detour_info"]
                p_route = (
                    f" (nearest reachable unexplored edge toward this door is {di['frontier_rel']}, "
                    f"mapped route, {di['frontier_steps']} moves: {di['frontier_moves']})"
                )
            else:
                p_route = ""
            pc_note = (
                f"- Mandatory Pokémon Center checkpoint priority: The Pokémon Center doorway in this town at "
                f"({pdx}, {pdy}) ({unvisited_pc['steps']} steps {unvisited_pc['sector']}){p_route} is `NOT entered yet`, "
                f"and you have fought {self._fought_since_heal} battle(s) and fled {self._fled_since_heal} since your "
                f"last heal. Walk to ({pdx}, {pdy}), enter the Pokémon Center, heal with the nurse to restore full "
                f"HP/PP and register this town as your respawn checkpoint, and exit back outside BEFORE entering "
                f"any Gym."
            )
            notepad_text = f"{notepad_text}\n{pc_note}".strip() if notepad_text else pc_note
        else:
            unused_tms = self._unused_bag_tms_for_post_defeat_prep()
            if unused_tms:
                tm_list_str = ", ".join(unused_tms)
                tm_note = (
                    f"- Post-defeat preparation priority: Your party lost in the Gym at Lv. "
                    f"{self.party.last_defeat_party_level or self.party.active_pokemon_level or '?'} and has NOT "
                    f"gained a level or learned a new move since that defeat, while your bag holds unused TMs "
                    f"({tm_list_str}). Do NOT walk straight back into the Gym yet (even if an older Immediate plan "
                    f"above says to enter the Gym): first task the player to open the Start menu, select ITEM/PACK, "
                    f"and use {unused_tms[0]} (or {', '.join(unused_tms[1:]) if len(unused_tms) > 1 else 'an unused TM'}) "
                    f"to teach a stronger move to your active Pokémon (replacing a non-damaging stat move "
                    f"if all 4 move slots are full), then close the menu."
                )
                notepad_text = f"{notepad_text}\n{tm_note}".strip() if notepad_text else tm_note
            else:
                post_defeat_door = self._post_gym_defeat_unvisited_door_in_area()
                if post_defeat_door is not None:
                    sdx, sdy = post_defeat_door["dx"], post_defeat_door["dy"]
                    s_route = (
                        f" (mapped route, {post_defeat_door['path_steps']} moves: {post_defeat_door['path_moves']})"
                        if post_defeat_door.get("path_moves")
                        else ""
                    )
                    if post_defeat_door.get("kind") == "known_shop":
                        sname = post_defeat_door.get("shop_name") or "Poké Mart"
                        shop_note = (
                            f"- Post-defeat preparation priority: Your bag has 0 healing items (`healing_bag_empty`) after "
                            f"losing the battle, and {sname} is at ({sdx}, {sdy}) ({post_defeat_door['steps']} steps "
                            f"{post_defeat_door['sector']}){s_route}. Walk to and enter {sname} at ({sdx}, {sdy}), buy as "
                            f"many Potions or Super Potions as you can afford from the clerk behind the counter, and exit "
                            f"back outside BEFORE returning to the battle."
                        )
                    elif post_defeat_door.get("kind") == "partial_landmark":
                        lname = post_defeat_door.get("landmark_name") or "the town facility"
                        lrem = post_defeat_door.get("landmark_rem") or "unexplored interior squares"
                        shop_note = (
                            f"- Post-defeat preparation priority: Your party lost in the Gym at Lv. "
                            f"{self.party.last_defeat_party_level or self.party.active_pokemon_level or '?'} and has NOT "
                            f"gained a level since that defeat, while {lname} at ({sdx}, {sdy}) ({post_defeat_door['steps']} "
                            f"steps {post_defeat_door['sector']}){s_route} is not fully explored ({lrem} inside). Do NOT "
                            f"walk straight back into the Gym yet (even if an older Immediate plan above says to enter the "
                            f"Gym): walk to and enter {lname} at ({sdx}, {sdy}) to explore its remaining interior, battle "
                            f"any trainers inside for experience, and obtain rewards BEFORE returning to the Gym."
                        )
                    elif post_defeat_door.get("kind") == "frontier":
                        shop_note = (
                            f"- Post-defeat preparation priority: Your bag has 0 healing items (`healing_bag_empty`) and "
                            f"your party has not gained levels or supplies since losing in the Gym. Walk to the unmapped "
                            f"town street frontier at ({sdx}, {sdy}) ({post_defeat_door['steps']} steps "
                            f"{post_defeat_door['sector']}){s_route} to uncover town shop/facility doorways and buy "
                            f"Potions BEFORE returning to the Gym."
                        )
                    else:
                        shop_note = (
                            f"- Post-defeat preparation priority: Your bag has 0 healing items (`healing_bag_empty`) after "
                            f"losing in the Gym, and the building doorway at ({sdx}, {sdy}) ({post_defeat_door['steps']} steps "
                            f"{post_defeat_door['sector']}){s_route} is `NOT entered yet`. Walk to and enter ({sdx}, {sdy}) "
                            f"to explore the building and buy Potions or obtain supplies BEFORE returning to the Gym."
                        )
                    notepad_text = f"{notepad_text}\n{shop_note}".strip() if notepad_text else shop_note
        terminus = self._route_terminus_unentered_door()
        if unvisited_pc is None and terminus is not None and not self._is_party_hp_low():
            tdx, tdy = terminus["dx"], terminus["dy"]
            t_note = (
                f"- Route terminus priority: You are currently {terminus['steps']} steps {terminus['sector']} "
                f"from the unentered building doorway at ({tdx}, {tdy}) (`NOT entered yet`). Enter ({tdx}, {tdy}), "
                f"talk to the person inside, and take the outgoing staircase/doorway inside (or exit back outside "
                f"if it is a 1-door room) in the same episode before backtracking across the route toward town."
            )
            if f"({tdx}, {tdy})" not in notepad_text or re.search(
                r"Immediate plan:\s*\n\s*1\.\s*(?:Walk|Return|Head|Go)\s+(?:west|south|back)",
                notepad_text,
                re.IGNORECASE,
            ):
                notepad_text = f"{notepad_text}\n{t_note}".strip() if notepad_text else t_note
        subtree = self.goals.frontier()
        backtrack = self._cross_area_backtrack_target()
        if unvisited_pc is None and terminus is None and backtrack is not None:
            b_note = (
                f"- Cross-area shortest route to {backtrack['target_name']}: "
                f"{backtrack['chain']} ({backtrack['n_doors']} door(s)). "
                f"Next doorway in this area: {backtrack['next_area']} at ({backtrack['dx']}, {backtrack['dy']}) "
                f"({backtrack['steps']} steps {backtrack['sector']}){backtrack['route_note']}."
            )
            notepad_text = f"{notepad_text}\n{b_note}".strip() if notepad_text else b_note
        elif (
            unvisited_pc is None
            and terminus is None
            and not self._is_party_hp_low()
            and subtree is not None
            and (
                is_broad_area_exploration_goal(subtree.root.description, subtree.root.details)
                or "visit the city with the" in " ".join(self.goals.path_to(subtree) or ()).lower()
            )
        ):
            prog_targets = self._prioritized_town_progression_targets()
            if prog_targets:
                top_t = prog_targets[0]
                top_route = self._format_progression_target_route(top_t)
                other_str = "; ".join(
                    f"{t['label']}{self._format_progression_target_route(t)}"
                    for t in prog_targets[1:3]
                )
                p_note = (
                    f"- Town progression portal priority: Prioritize major outgoing route/gatehouse exits and "
                    f"unexhausted multi-floor or sign-marked town facilities ahead of minor back-alley street-edge "
                    f"`?` squares. Highest priority portal in this area: {top_t['label']}{top_route}"
                    + (f" (next priorities: {other_str})." if other_str else ".")
                )
                notepad_text = f"{notepad_text}\n{p_note}".strip() if notepad_text else p_note
        elif unvisited_pc is None and terminus is None and not self._is_party_hp_low():
            goal_door = self._active_goal_unexhausted_door_in_area()
            if goal_door is not None:
                g_route = self._format_progression_target_route(goal_door)
                g_note = (
                    f"- Active goal landmark priority: Your current goal targets {goal_door['area_name']}, which is "
                    f"NOT fully explored ({goal_door['rem_str']} remain reachable inside). Walk to and enter the "
                    f"{goal_door['area_name']} doorway at ({goal_door['dx']}, {goal_door['dy']}) ({goal_door['steps']} "
                    f"steps {goal_door['sector']}){g_route} to explore its remaining reachable interior edges and talk "
                    f"to the remaining people inside."
                )
                notepad_text = f"{notepad_text}\n{g_note}".strip() if notepad_text else g_note
        if self.global_map.current and subtree is not None:
            g_desc_full = f"{subtree.root.description or ''} {subtree.root.details or ''} {notepad_text}".lower()
            if any(k in g_desc_full for k in ("cuttable", "small tree", "small bush", "use cut", "hm01")):
                from execution.strategist.pokemon.global_map.text import cuttable_obstacle_info

                cut_items = cuttable_obstacle_info(self.global_map, blocked_moves=self._current_segment_blocked_moves())
                if cut_items:
                    cit = cut_items[0]
                    ba = cit["best_approach"]
                    leg_note = f" [next on-screen leg: {ba['next_leg']}]" if ba.get("next_leg") else ""
                    r_note = (
                        f" (mapped route, {ba['path_steps']} moves: {ba['path_moves']}{leg_note})"
                        if ba.get("path_moves")
                        else " (you are currently standing on this approach tile)"
                        if ba.get("steps") == 0
                        else ""
                    )
                    d_note = ""
                    if cit.get("unlocked_doors"):
                        ud = cit["unlocked_doors"][0]
                        d_note = f" (blocking unentered door at ({ud['dx']}, {ud['dy']}) [area {ud['goal_cell']}]{ud.get('cues') or ''})"
                    c_note = (
                        f"- Verified cuttable tree/bush target in this area: The cuttable tree/bush is at relative "
                        f"({cit['dx']}, {cit['dy']}) [area {cit['pos']}]{d_note}. To clear it, walk to the walkable "
                        f"approach tile at ({ba['dx']}, {ba['dy']}) [area {ba['cell']}]{r_note}, face {ba['face_dir']}, "
                        f"and open Start -> POKéMON to use CUT."
                    )
                    notepad_text = f"{notepad_text}\n{c_note}".strip() if notepad_text else c_note
        goal_text = frontier_text(self.goals)
        if self.global_map.current:
            goal_text = sanitize_unentered_indoor_door_coords_in_text(goal_text, self.global_map)
        return (prompt.replace("[GAME]", self._game)
                .replace("[RECENT_BLOCK]", self._recent_block())
                .replace("[MAX_STEPS]", str(self._supervisor_max_steps))
                .replace("[GOAL]", goal_text)
                .replace("[CURRENT]", self._current_place())
                .replace("[PARTY_BLOCK]", self._party_status_block())
                .replace("[NOTEPAD]", notepad_text or "(empty)")
                .replace("[KNOWLEDGE_BLOCK]", self._knowledge_context_block())
                .replace("[GUIDE]", guide_block(
                    self.guide,
                    self.global_map,
                    self.start_episode + self._episodes_run,
                    goal_completed_since_entry=self._goal_completed_since_building_entry(),
                    party_needs_town_heal=(
                        self._fought_since_heal > 0
                        or self._fled_since_heal > 0
                        or self._is_party_hp_low()
                        or self._unvisited_pokemon_center_door_in_area() is not None
                    ),
                )))

    def _map_opening_screen(self, frame: np.ndarray) -> None:
        free = self._env.get_info()["pokemon_core"]["agent_state"] == AgentState.FREE_ROAM
        status = self.global_map.on_step(frame, self._identified if free else {}, free)
        self._consolidate()
        if self.npcs is not None:
            try:
                self.npcs._gmap = self.global_map
                self.npcs.consolidate()
            except (RecursionError, NameError, AttributeError, TypeError):
                raise
            except Exception as e:  # noqa: BLE001
                log_warn(f"NPC registry consolidation skipped: {type(e).__name__}: {e}", self._parameters)
        self.global_map.mark_explored(self.start_episode + self._episodes_run)
        self._map_placed = status in PLACED_STATUS
        self._people_where = ("here" if self._map_placed
                              else "held" if not free and not self.global_map.faded else "away")
        if free and self._map_placed and self._identified:
            self._identified = self.tiles.backfill_masked_tiles(self._identified, frame, self.global_map)
        if self.npcs is not None:
            try:
                self.npcs.on_opening_screen(frame, self._identified if free else {}, free and self._map_placed)
            except (RecursionError, NameError, AttributeError, TypeError):
                raise
            except Exception as e:  # noqa: BLE001
                log_warn(f"NPC registry skipped the opening screen: {type(e).__name__}: {e}", self._parameters)

    def _people_on_map(self, segment: int) -> list:
        if self.npcs is None:
            return []
        try:
            return self.npcs.map_people(self.global_map, segment)
        except (RecursionError, NameError, AttributeError, TypeError):
            raise
        except Exception as e:  # noqa: BLE001
            log_warn(f"NPC registry: the people on the map were skipped: {type(e).__name__}: {e}", self._parameters)
            return []

    def _people_in(self):
        """The people marks of any area, for the building survey; None when the registry is off."""
        return self._people_on_map if self.npcs is not None else None

    def _people_here(self) -> Optional[list]:
        if self.npcs is None:
            return None
        gmap = self.global_map
        here = gmap.resolve(gmap.segment, gmap.pos)[0]
        return [m for m in self._people_on_map(here) if self.npcs._episode - m.last_seen[0] <= STALE_EPISODES]

    def _building_summary(self) -> str:
        try:
            return buildings.summary(self.global_map, self._people_in()) or ""
        except Exception as e:  # noqa: BLE001
            log_warn(f"Building survey: the summary was skipped: {type(e).__name__}: {e}", self._parameters)
            return ""

    def _maybe_on_map(self, segment: int) -> list:
        if self.npcs is None:
            return []
        try:
            return self.npcs.unconfirmed(self.global_map, segment)
        except (RecursionError, NameError, AttributeError, TypeError):
            raise
        except Exception as e:  # noqa: BLE001
            log_warn(f"NPC registry: the unconfirmed people were skipped: {type(e).__name__}: {e}", self._parameters)
            return []

    def _screen_people(self) -> Optional[Dict[Tuple[int, int], str]]:
        if self.npcs is None or not self.global_map.current:
            return None
        return self.npcs.screen_labels(self.global_map)

    def _name_people_on_screen(self) -> None:
        try:
            people = self._screen_people()
            if self._identified:
                kinds = cell_kinds(self._identified, self.global_map.ledge_patterns, self.global_map.walk_patterns,
                                   people, self.global_map.left_ledge_patterns,
                                   self._local_blocked_cells(), global_map=self.global_map)
                self._screen_tiles = (verbalize_tiles(self._identified, people, kinds)
                                      + "\nWalkable cells on each edge of the screen:\n"
                                      + verbalize_edges(kinds, identified=self._identified, people=people, global_map=self.global_map))
        except (RecursionError, NameError, AttributeError, TypeError):
            raise
        except Exception as e:
            log_warn(f"NPC registry: naming the people on screen was skipped: {type(e).__name__}: {e}",
                     self._parameters)

    def _failure_streak(self) -> Tuple[int, List[str]]:
        streak, failed = 0, []
        for e in reversed(self.report.episodes):
            if e.status == "completed":
                break
            if e.status == "out_of_calls" and self.global_map.new_places_by_episode.get(e.n, 1) > 0:
                break
            streak += 1
            failed.append(e.task)
        return streak, failed

    def _abandon_failing_plan(self, n: int) -> None:
        """When exploration takes over from a failing plan, abandon the generated goals that led there,
        or the planner walks straight back to them."""
        if not self._explore_now or exploring(self.global_map, n):
            return
        streak, failed = self._failure_streak()
        if streak < FAILURE_EPISODES:
            return
        frontier = self.goals.frontier()
        if frontier is None:
            return
        path = self.goals.path_to(frontier)
        generated = next((path[:i] for i in range(1, len(path) + 1)
                          if self.goals.tree.at(path[:i]).root.source not in FIXED_GOAL_SOURCES),
                         None)
        if generated is None:
            return
        top, leaf = self.goals.tree.at(generated).root.description, frontier.root.description
        tasks = "; ".join(f'"{t}"' for t in list(dict.fromkeys(t for t in failed if t))[:3])
        self.goals.set_status(generated, "abandoned",
                              f"abandoned after {streak} failed episodes in a row ({tasks}); this approach "
                              f"does not work from here", episode_number=n)
        self._remember_all([f"The plan '{top}' (which came down to '{leaf}') failed {streak} episodes in a row "
                            f"and was abandoned: that approach does not work from here, so do not plan it again."], n)
        self.global_map.count("plans_abandoned")
        log_info(f"Global map: the plan {top!r} kept failing; abandoned it and re-planning.", self._parameters)

    def _supervisor_steps(self, report: SupervisorReport, marker: Optional[Tuple[int, int]],
                          left: bool = True) -> str:
        n_notes, n_events = marker if marker is not None else (0, 0)
        lines = []
        if n_notes < self.MIN_NAMING_STEPS and len(self.report.episodes) > 1:
            earlier = self.report.episodes[-2].supervisor_report
            if earlier is not None:
                lines += [f"- (previous episode) {note}" for note in earlier.narrative[-self.MIN_NAMING_STEPS:]]
        lines += [f"- {note}" for note in report.narrative[:n_notes]]
        decisions = [e for e in report.event_log[:n_events]
                     if isinstance(e, SupervisorVLMCallRecord) and e.stage == "decision"]
        if decisions and left:
            action = clean_value(parse_key_value(str(decisions[-1].response), "Action"))
            if action:
                lines.append(f"- (under way when the screen went black) {action}")
        return "\n".join(lines)

    def _judge_merge(self, source: int, target: int, overlap: Dict[str, Any]) -> Optional[bool]:
        gmap = self.global_map
        names = (gmap.info(source).name, gmap.info(target).name)
        same = judge_merge(gmap, source, target, overlap, self._vlm_caller("merge_judge"), self._game,
                           self._parameters)
        verdict = "unanswered" if same is None else "the same place" if same else "different places"
        log_info(f"Global map: judged segments {source} '{names[0]}' and {target} '{names[1]}' {verdict}.",
                 self._parameters)
        return same

    def _consolidate(self) -> None:
        for m in self.global_map.consolidate(judge=self._judge_merge):
            log_info(f"Global map: merged segment {m['source']} into {m['target']} at {m['offset']} "
                     f"({m['matches']} of {m['shared']} squares match).", self._parameters)

    def _name_segments(self, report: SupervisorReport, n: int, step_from: Optional[int] = None) -> bool:
        gmap = self.global_map
        self._consolidate()
        visited_segs = None
        if step_from is not None:
            visited_segs = {
                gmap.resolve(s, (0, 0))[0]
                for t, s, _ in getattr(gmap, "trail", ())
                if t >= step_from
            }
            if gmap.current:
                visited_segs.add(gmap.resolve(gmap.segment, (0, 0))[0])
        gmap.queue_grown(visited_segments=visited_segs)
        queue = gmap.take_naming_queue()
        if not queue:
            return False
        cur_seg = gmap.resolve(gmap.segment, (0, 0))[0] if gmap.current else None

        def _entry_priority(entry: Dict[str, Any]) -> Tuple[int, int]:
            seg_i = gmap.resolve(entry["segment"], (0, 0))[0]
            unnamed = gmap.info(seg_i).name is None
            is_cur = seg_i == cur_seg
            if is_cur and unnamed:
                return (0, -int(entry.get("step", 0) or 0))
            if unnamed:
                return (1, int(entry.get("step", 0) or 0))
            if is_cur:
                return (2, -int(entry.get("step", 0) or 0))
            return (3, int(entry.get("step", 0) or 0))

        queue = sorted(queue, key=_entry_priority)
        tasks = self._episode_lines()
        done = set()
        named_changed = False
        calls_made = 0
        deferred: List[Dict[str, Any]] = []
        for entry in queue:
            left = entry.get("reason", "door") == "door"
            if left:
                segment, mark = gmap.resolve(entry["segment"], entry["exit"])
            else:
                segment = gmap.resolve(entry["segment"], (0, 0))[0]
                mark = gmap.pos if gmap.segment == segment else None
            if segment in done or not gmap.segments[segment] or (left and gmap.info(segment).name is not None):
                continue
            if not left and gmap.info(segment).name is not None and visited_segs is not None and segment not in visited_segs:
                continue
            if calls_made >= 1:
                done.add(segment)
                deferred.append(entry)
                continue
            done.add(segment)
            calls_made += 1
            marker = entry["marker"] if left else (len(report.narrative), len(report.event_log))
            before = gmap.info(segment).name
            answer = name_segment(gmap, segment, mark, left, tasks, self._supervisor_steps(report, marker, left),
                                  self._vlm_caller("segment_name"), self._game, n, self._parameters)
            if answer is None:
                continue
            changed, name, description = answer
            if before is None:
                named_changed = True
                log_info(f"Global map: named segment {segment} '{name}': {description}", self._parameters)
            elif name != before:
                named_changed = True
                log_info(f"Global map: renamed segment {segment} '{before}' -> '{name}': {description}",
                         self._parameters)
            elif changed:
                log_info(f"Global map: updated description of segment {segment} '{name}': {description}",
                         self._parameters)
            else:
                log_info(f"Global map: kept the name of segment {segment} '{name}'.", self._parameters)
        if deferred:
            existing_segs = {gmap.resolve(e["segment"], (0, 0))[0] for e in gmap.naming_queue}
            for entry in deferred:
                seg_i = gmap.resolve(entry["segment"], (0, 0))[0]
                if seg_i not in existing_segs:
                    gmap.naming_queue.append(entry)
                    existing_segs.add(seg_i)
        return named_changed

    def _global_map_block(self) -> str:
        if not self.global_map.current:
            return ""
        local = self._local_cell_kinds()
        self.global_map.prune_routes()
        _, failed = self._failure_streak()
        gmap = self.global_map
        marks, maybe = None, []
        if self.npcs is not None:
            here = gmap.resolve(gmap.segment, gmap.pos)[0]
            marks = self._people_here()
            maybe = self._maybe_on_map(here)
        block, override = prompt_block(self.global_map, list(self.global_map.new_cells_by_episode), local,
                                       explore=self._explore_now,
                                       episode=self.start_episode + self._episodes_run,
                                       failed_tasks=failed,
                                       blocked_moves=self._current_segment_blocked_moves())
        if override is not None:
            keep_exploring(self.global_map, override["until"])
        if marks is not None:
            block = with_people(block, gmap, marks, self._people_where, maybe)
        buildings_now = self._building_summary()
        if buildings_now:
            block += "\n" + buildings_now
        if override is not None and override["kind"] == "edge":
            log_info(f"Global map: exploration overrides the task: head to ({override['dx']}, {override['dy']}) "
                     f"{override['sector']} in {self.global_map.area_label(override['area'])}.", self._parameters)
        elif override is not None:
            names = ", ".join(self.global_map.area_label(si) for si in override["areas"])
            log_info(f"Global map: exploration overrides the task: nothing left here, head for one of: {names}.",
                     self._parameters)
        back = self.global_map.defeat_return
        if back is not None and self.start_episode + self._episodes_run - back["episode"] <= self.RETURN_EPISODES:
            block += "\n" + (P.DEFEAT_RETURN_LINE.replace("[EPISODE]", str(back["episode"]))
                             .replace("[WHERE]", self.global_map.defeat_route(back["defeat"])))
        return "\n\n" + block

    def _check_stuck(self, frame: np.ndarray, n: int) -> bool:
        gmap = self.global_map
        if exploring(gmap, n):
            return False
        streak, _ = self._failure_streak()
        signs = stuck_signs(gmap, list(gmap.new_cells_by_episode), streak)
        if signs is None:
            return False
        stuck = judge_stuck(gmap, signs, self._episode_lines(), frame, self._vlm_caller("stuck_check"), self._game,
                            self._parameters)
        gmap.count("stuck_checks")
        gmap.count("stuck_yes", bool(stuck))
        verdict = "unanswered" if stuck is None else "stuck: exploring" if stuck else "not stuck"
        log_info(f"Global map: {signs}; the strategist judged itself {verdict}.", self._parameters)
        return bool(stuck)

    def _people_block(self) -> str:
        if self.npcs is None or not self.global_map.current:
            return ""
        try:
            return self.npcs.people_block(self.global_map, where=self._people_where)
        except (RecursionError, NameError, AttributeError, TypeError):
            raise
        except Exception as e:
            log_warn(f"NPC registry: the people block was skipped: {type(e).__name__}: {e}", self._parameters)
            return ""

    def _dispatch(self, frame: np.ndarray) -> Tuple[Optional[str], Optional[str]]:
        prompt = (self._fill(P.DISPATCH_PROMPT)
                  .replace("[SCREEN_TILES]", self._screen_tiles or "(nothing was recognised)")
                  .replace("[GLOBAL_MAP]", self._global_map_block())
                  .replace("[PEOPLE]", self._people_block()))
        dispatched = ask(self._vlm_caller("dispatch"), prompt, _parse_dispatch, "Dispatch",
                         self.MAX_DISPATCH_ATTEMPTS, self._parameters, images=[frame])
        return dispatched if dispatched is not None else (None, None)

    def _review(self, digest: str, fallback_summary: Optional[str] = None) -> Tuple[str, Optional[str]]:
        new_doors = self.global_map.new_entrances(self.guide.towns)
        cleaned_fallback = (fallback_summary or "").strip()
        if not cleaned_fallback and digest:
            for line in digest.splitlines():
                if line.startswith("Final check:"):
                    cleaned_fallback = line[len("Final check:"):].strip()
                    break
        if not new_doors and cleaned_fallback:
            self.global_map.mark_entrances_seen()
            return cleaned_fallback, None
        question, answer = town_question(self.guide) if new_doors else ("", "")
        prompt = (self._fill(P.REVIEW_PROMPT).replace("[DIGEST]", digest)
                  .replace("[TOWN_QUESTION]", question).replace("[TOWN_FORMAT]", answer))
        output = self._vlm_call("review", texts=prompt)
        self.global_map.mark_entrances_seen()
        summary = clean_value(parse_key_value(output, "Summary")) or cleaned_fallback
        town = clean_value(parse_key_value(output, "Town")) if new_doors else None
        if new_doors:
            log_info(f"Strategy guide: {new_doors} new door square(s) on the map; asked about a new town, "
                     f"answer: {town}.", self._parameters)
        return summary, None if town is None or town.strip().rstrip(".").lower() == "none" else town

    def _should_extract_knowledge(self, report: SupervisorReport, conversation_digest: str,
                                  closed: List[Tuple[Tuple[str, ...], str]], town_event: Any,
                                  episode_status: Optional[str] = None,
                                  episode_number: Optional[int] = None) -> bool:
        from execution.strategist.pokemon import npc_model

        if episode_status == "lost_battle":
            return False
        if not (report.narrative or any(r.notes and r.notes.strip() for r in report.executor_reports)):
            return False
        if conversation_digest.strip():
            if self.npcs is None or episode_number is None or self.npcs.has_noteworthy_conversation(episode_number):
                return True
        for r in (getattr(report, "executor_reports", None) or ()):
            notes = (getattr(r, "notes", None) or "").strip()
            if notes and not npc_model.is_routine_service_text(notes) and npc_model.GIFT_OR_QUEST_PATTERN.search(notes):
                return True
        if report.digest and npc_model.GIFT_OR_QUEST_PATTERN.search(report.digest):
            for line in report.digest.splitlines():
                if not npc_model.is_routine_service_text(line) and npc_model.GIFT_OR_QUEST_PATTERN.search(line):
                    return True
        if town_event is not None:
            return True
        return False

    @staticmethod
    def _should_update_guide(events: List[Any], episode_status: str) -> bool:
        if any(getattr(e, "trigger", None) == NEW_TOWN for e in events):
            return True
        return episode_status != "completed"

    def _extract_knowledge(self, digest: str, before: np.ndarray, after: np.ndarray, n: int) -> None:
        prompt = (self._fill(P.KNOWLEDGE_EXTRACT_PROMPT)
                  .replace("[DIGEST]", digest)
                  .replace("[MAX_FACTS]", str(self.MAX_FACTS)))
        facts = ask(self._vlm_caller("extract"), prompt, _parse_facts, "Knowledge extraction",
                    self.MAX_EXTRACT_ATTEMPTS, self._parameters, images=[before, after])
        self._remember_all(facts or [], n)

    @staticmethod
    def _battle_log(report: SupervisorReport) -> Tuple[str, List[np.ndarray]]:
        lines, frames = [], []
        for executor in report.executor_reports:
            if executor.executor_name != CombatExecutor.__name__:
                continue
            lines.append(f"Orders for the fight: {executor.task}")
            for call in executor.vlm_call_log:
                if not isinstance(call, ExecutorVLMCallRecord) or call.tag not in ("action", CombatExecutor.STEP_TAG):
                    continue
                response = str(call.response)
                action = clean_value(parse_key_value(response, "Action")) or "?"
                move = clean_value(parse_key_value(response, "Move"))
                reason = " ".join((clean_value(parse_key_value(response, "Reasoning")) or "").split())
                lines.append(f"- {action}" + (f" move {move}" if move and move.lower() != "none" else "")
                             + (f": {reason[:MAX_BATTLE_REASON]}" if reason else ""))
            if executor.notes and executor.notes.strip():
                lines.append(f"Battle text seen: {executor.notes.strip()}")
            steps = [s for s in executor.steps if isinstance(s, EnvironmentStepRecord)]
            if steps:
                frames = [steps[0].frame_before, steps[-1].frame_before]
        return ("\n".join(lines) or "(no battle was recorded)"), frames

    def _reflect_on_defeat(self, report: SupervisorReport, task: str, n: int) -> None:
        gmap = self.global_map
        defeat = gmap.defeats[-1] if gmap.defeats else None
        where = gmap.defeat_route(defeat) if defeat is not None else "not known"
        battle, images = self._battle_log(report)
        lvl = self.party.extract_player_level_from_text(battle)
        if lvl is not None:
            self.party.record_active_level(lvl, episode_number=n)
        self.party.record_defeat(episode_number=n)
        answer = reflect_on_defeat(
            self.guide,
            task,
            frontier_text(self.goals),
            where,
            report.digest,
            battle,
            images,
            self._vlm_caller("defeat_reflection"),
            self._game,
            n,
            self._parameters,
            party_block=self._party_status_block(),
            knowledge_block=self._knowledge_context_block(),
        )
        if answer is None:
            log_warn("Defeat reflection gave no usable reply; nothing was changed.", self._parameters)
            return
        place = f" ({gmap.area_label(gmap.resolve(defeat['segment'], defeat['pos'])[0])})" if defeat else ""
        self._remember_all([f"The player lost a battle in episode {n}{place}: {answer['wrong']}"], n)
        raw_prepares = list(answer.get("prepares") or ([answer["prepare"]] if answer.get("prepare") else []))
        prepares = [p for p in raw_prepares if not self._is_defeat_subgoal_already_completed_in_knowledge(p)]
        is_gym_defeat = (
            "gym" in (where or "").lower()
            or "gym" in (frontier_text(self.goals) or "").lower()
            or "leader" in (frontier_text(self.goals) or "").lower()
        )
        self._sync_party_tms_from_knowledge()
        unused_tms = self.party.unused_bag_tms(combat_only=True)
        if is_gym_defeat and unused_tms:
            has_tm_prep = any(
                any(kw in p.lower() for kw in ("tm", "teach"))
                for p in prepares
            )
            if not has_tm_prep:
                tm_list_str = ", ".join(unused_tms)
                prepares.insert(
                    0,
                    f"Open the Start menu and teach a compatible TM from your bag ({tm_list_str}) to strengthen your active Pokémon's moveset before re-challenging the Gym Leader.",
                )
        if is_gym_defeat and (self._healing_bag_empty or self._post_gym_defeat_unvisited_door_in_area() is not None):
            has_restock_or_train = any(
                any(
                    kw in p.lower()
                    for kw in ("potion", "restock", "shop", "mart", "department", "train", "level", "explore", "theater", "tower", "facility")
                )
                for p in prepares
            )
            if not has_restock_or_train:
                prepares.append(
                    "Explore unentered or partially explored town buildings and shops to restock Potions, battle trainers for experience, or obtain rewards before re-challenging the Gym Leader."
                )
        if prepares:
            frontier = self.goals.frontier()
            if frontier is not None:
                path = self.goals.path_to(frontier)
                details = f"Added after losing a battle in episode {n}: {answer['wrong']}"
                for prep in prepares:
                    self.goals.add_under(path, GoalNode(description=prep, details=details, source="defeat"),
                                         episode_number=n)
                self.goals.edit(path, achievable_without_subgoals=None, episode_number=n)
                new_frontier_path = self.goals.path_to(self.goals.frontier())
                self.goals.set_frontier(new_frontier_path, n, episode_number=n)
                if new_frontier_path is not None:
                    self.goals.edit(new_frontier_path, achievable_without_subgoals=n, episode_number=n)
        if answer["return"] and defeat is not None:
            gmap.return_to_defeat(defeat, n)
        log_info(f"Defeat reflection: {answer['wrong']} Plan: "
                 f"{'PREPARE ' + answer['prepare'] if answer['prepare'] else 'CONTINUE'}; "
                 f"return: {'yes' if answer['return'] else 'no'}; {len(answer['changes'])} tip change(s).",
                 self._parameters)

    def _remember_all(self, facts: List[str], n: int) -> None:
        remember_all(self.knowledge, facts, self._vlm_caller("knowledge"), self._game, n, self._parameters)

    def _explore_context_block(self) -> str:
        from execution.strategist.pokemon.global_map.text import door_lines

        if not self.global_map.current:
            return "(none)"
        self.global_map.mark_explored(self.start_episode + self._episodes_run)
        local = self._local_cell_kinds()
        seg_blocked_moves = self._current_segment_blocked_moves()
        lines = list(door_lines(self.global_map, local, blocked_moves=seg_blocked_moves))
        exp = explore_text(self.global_map, local, blocked_moves=seg_blocked_moves)
        if exp and exp != "(none)":
            lines.append(exp)
        return "\n".join(lines) or "(none)"

    def _update_notepad_deterministically(self, summary: str, n: int) -> None:
        notes = self.notepad.text.strip()
        if self.global_map.current and notes:
            notes = sanitize_stale_notepad_routes(
                notes,
                self.global_map,
                self._current_segment_blocked_moves(),
            )
            notes = sanitize_stale_notepad_bag_status(notes, self._healing_bag_empty)
        frontier = self.goals.frontier()
        goal_line = goal_path_text(self.goals.path_to(frontier)) if frontier is not None else "(every goal is finished)"
        place = self._current_place()
        clean_summary = " ".join((summary or "").split()) or "completed routine step."
        latest_line = f"- Latest (episode {n} at {place}): {clean_summary}"
        lines = [
            ln for ln in (notes.splitlines() if notes else [])
            if not re.match(r"^\s*-\s*Latest\s*\(episode\s+\d+\b", ln, re.IGNORECASE)
        ]
        replaced_goal = False
        for idx, ln in enumerate(lines):
            if re.match(r"^\s*(?:-\s*Current\s+Goal|Goal)\s*:", ln, re.IGNORECASE):
                prefix = "- Current Goal" if ln.lstrip().startswith("-") else "Goal"
                lines[idx] = f"{prefix}: {goal_line}."
                replaced_goal = True
            elif re.match(r"^\s*-\s*(?:Player\s+position|(?:Current\s+)?Location)\s*:", ln, re.IGNORECASE):
                if re.match(r"^\s*-\s*Player\s+position\b", ln, re.IGNORECASE):
                    lines[idx] = f"- Player position: {place} at area coordinate `{self.global_map.pos}`."
                else:
                    prefix_loc = "- Current location" if "current" in ln.lower() else "- Location"
                    lines[idx] = f"{prefix_loc}: {place} at area coordinate {self.global_map.pos}."
        if not replaced_goal and not lines:
            lines.append(f"- Current Goal: {goal_line}.")
        lines.append(latest_line)
        self.notepad.update("\n".join(lines), episode_number=n)

    def _should_skip_goal_check_vlm(
        self,
        record: EpisodeRecord,
        report: SupervisorReport,
        conversation_digest: str,
        new_warps: List[Any],
    ) -> bool:
        gmap = self.global_map
        if not gmap.current:
            return False
        subtree = self.goals.frontier()
        if subtree is None:
            return True
        cur_seg, _ = gmap.resolve(gmap.segment, gmap.pos)
        seg_kind = gmap.info(cur_seg).kind
        desc_low = (subtree.root.description or "").lower()
        if is_broad_area_exploration_goal(subtree.root.description, subtree.root.details):
            if conversation_digest.strip() or self._cross_area_backtrack_target() is not None:
                return False
            m_area = re.search(r"\bin\s+area\s+#(\d+)\b", desc_low)
            if m_area and 0 <= int(m_area.group(1)) < len(gmap.segments):
                if gmap.resolve(int(m_area.group(1)), (0, 0))[0] != cur_seg:
                    return False
            if seg_kind == "building":
                return True
            if self._prioritized_town_progression_targets() and not gmap.new_entrances(self.guide.towns):
                return True
        has_combat = any(
            getattr(r, "executor_name", None) == CombatExecutor.__name__
            for r in (getattr(report, "executor_reports", None) or ())
        )
        if record.status == "completed" and not conversation_digest.strip() and not has_combat:
            is_indoor_cur = (
                gmap.is_indoor_building_segment(cur_seg)
                if hasattr(gmap, "is_indoor_building_segment")
                else (seg_kind == "building")
            )
            if is_indoor_cur and subtree.root.source not in ("excursion", "defeat"):
                if "rooms and floors" in f"{desc_low} {(subtree.root.details or '').lower()}":
                    if gmap.frontier(cur_seg) or any(d.get("leads_to") is None for d in gmap.reachable_door_list(cur_seg)):
                        return True
                    doors_cur = gmap.reachable_door_list(cur_seg)
                    if len(doors_cur) == 1 and doors_cur[0].get("leads_to") is not None:
                        p_seg = gmap.resolve(doors_cur[0]["leads_to"], (0, 0))[0]
                        if gmap.frontier(p_seg) or any(d.get("leads_to") is None for d in gmap.reachable_door_list(p_seg)):
                            return True
            if len(new_warps) == 1 and not any(k in desc_low for k in ("exit", "leave", "return to")):
                raw_from = new_warps[0][1]
                from_seg = gmap.resolve(raw_from[0] if isinstance(raw_from, (tuple, list)) else int(raw_from), (0, 0))[0]
                is_indoor_from = (
                    gmap.is_indoor_building_segment(from_seg)
                    if hasattr(gmap, "is_indoor_building_segment")
                    else (gmap.info(from_seg).kind == "building")
                )
                if (
                    is_indoor_from
                    and len(gmap.reachable_door_list(from_seg)) <= 1
                    and gmap.branch_exploration(cur_seg, from_seg)["exhausted"]
                ):
                    return True
            if seg_kind == "building" and new_warps:
                parent_seg = gmap.parent(cur_seg)
                if (
                    parent_seg is not None
                    and not gmap.branch_exploration(parent_seg, cur_seg)["exhausted"]
                    and not any(k in desc_low for k in ("enter the", "step inside"))
                ):
                    return True
            elif seg_kind == "outdoors" and len(new_warps) == 1:
                raw_from = new_warps[0][1]
                from_seg = gmap.resolve(raw_from[0] if isinstance(raw_from, (tuple, list)) else int(raw_from), (0, 0))[0]
                if (
                    gmap.info(from_seg).kind == "building"
                    and gmap.branch_exploration(cur_seg, from_seg)["exhausted"]
                    and any(k in desc_low for k in ("visit the city", "obtain badge", "defeat the gym", "reach"))
                ):
                    return True
        return False
    def _update_notepad(self, digest: str, summary: str, n: int) -> None:
        prompt = (self._fill(P.NOTEPAD_UPDATE_PROMPT)
                  .replace("[DIGEST]", digest)
                  .replace("[SUMMARY]", summary or "(none)")
                  .replace("[EXPLORE]", self._explore_context_block()))
        update = ask(self._vlm_caller("notepad_update"), prompt, _parse_notepad_update, "Notepad update",
                     self.MAX_NOTEPAD_ATTEMPTS, self._parameters)
        if update is None:
            log_warn("No usable notepad update; leaving the notepad as it was.", self._parameters)
            return
        action, notes = update
        if self.global_map.current:
            notes = sanitize_stale_notepad_routes(
                notes,
                self.global_map,
                self._current_segment_blocked_moves(),
            )
        notes = sanitize_stale_notepad_bag_status(notes, self._healing_bag_empty)
        if action == "APPEND":
            self.notepad.add(notes, episode_number=n)
        else:
            self.notepad.update(notes, episode_number=n)

    def save_all(self, episode_number: int) -> None:
        self.party.touch(episode_number)
        artifacts = [self.tiles, self.goals, self.knowledge, self.notepad, self.guide, self.global_map, self.party]
        if self.npcs is not None:
            artifacts.append(self.npcs)
        for artifact in artifacts:
            artifact.save(self._dir, episode_number, parameters=self._parameters)
        state_name = self._emulator_state_name(self._name, episode_number)
        self._env.save_custom_state(state_name)
        memory = [type(artifact).latest_path(self._dir, episode_number) for artifact in artifacts]
        self._record.checkpoint(checkpoint_id=episode_number, episode=episode_number, steps=self._env_steps(),
                                server_save=state_name, memory=[path for path in memory if path])

    def _env_steps(self) -> Optional[int]:
        return getattr(getattr(self._env, "_emulator", None), "step_count", None)

    def _record_supervisor(self, events: List[Any], n: int) -> None:
        for event in events:
            if isinstance(event, SupervisorVLMCallRecord):
                if event.stage == "perception":
                    continue
                self._record.event(episode=n, layer="supervisor", kind="plan", steps=self._env_steps(),
                                   text=f"[{event.stage}] {event.response}")
                continue
            actions = ", ".join(action_name(step) if isinstance(step, EnvironmentStepRecord) else "invalid reply"
                                for step in event.steps)
            hint = (event.init_kwargs or {}).get("hint")
            self._record.event(episode=n, layer="executor", kind="attempt", steps=self._env_steps(),
                               text=f"Leg: {event.task}" + (f"\nHint: {hint}" if hint else "")
                               + f"\nActions: {actions or 'none'}\nEnded: {event.termination_reason}")

    @staticmethod
    def _emulator_state_name(run_name: str, episode_number: int) -> str:
        # Alphanumeric only (save_custom_state rejects anything else); sync_data matches the prefix.
        return f"strategist{treat_name(run_name)}{episode_number}"

    def _stop_reason(self) -> Optional[str]:
        if self._episodes_run >= self._max_episodes:
            return "max_episodes"
        if self.goals.tree.root.status == "complete":
            return "goals_complete"
        if self._env_done():
            return "env_done"
        return None

    def run(self) -> StrategistReport:
        if self._ran:
            log_error(f"{self.__class__.__name__}.run() called twice on one instance. The "
                      "report accumulates, so this would merge two runs into one record.",
                      self._parameters)
        self._ran = True
        progress = tqdm(total=self._max_episodes, desc="episodes", unit="ep")
        while True:
            stop = self._stop_reason()
            if stop is not None:
                self.report.stop_reason = stop
                progress.set_postfix_str(f"stopped: {stop}")
                break
            record = self._run_episode(self.start_episode + self._episodes_run)
            self._episodes_run += 1
            progress.update(1)
            progress.set_postfix_str(record.status)
        progress.close()
        return self.report

    def _plan_goals(self, n: int) -> None:
        self._sync_excursion_goal(n)
        subtree = self.goals.frontier()
        if subtree is None:
            return
        path = self.goals.path_to(subtree)
        since = subtree.root.frontier_since
        if path != self.goals.frontier_path or since is None:
            self.goals.set_frontier(path, n, episode_number=n)
            if subtree.root.source in ("subgoal_creation", "defeat", "excursion"):
                self.goals.edit(path, achievable_without_subgoals=n, episode_number=n)
                return
            unsuccessful_for = 0
        else:
            if (subtree.root.achievable_without_subgoals is not None
                    or subtree.root.source in ("subgoal_creation", "defeat", "excursion")) and not self._explore_now:
                if subtree.root.achievable_without_subgoals is None:
                    self.goals.edit(path, achievable_without_subgoals=n, episode_number=n)
                return
            unsuccessful_for = n - since
            if unsuccessful_for <= 0 or unsuccessful_for % self._subgoal_every:
                return
        self.global_map.clear_routes()
        local = self._local_cell_kinds()
        explore = explore_text(self.global_map, local, blocked_moves=self._current_segment_blocked_moves())
        buildings_now = self._building_summary()
        if buildings_now:
            explore = buildings_now if explore == "(none)" else f"{explore}\n{buildings_now}"
        create_subgoals(self.goals, self.knowledge, self._current_place(), explore, self.notepad.text,
                        lambda request: navigate_map(self.global_map, request, self._vlm_caller, self._game,
                                                     self._parameters),
                        self._vlm_caller, self._game, n, unsuccessful_for, self._parameters,
                        knowledge_block=self._knowledge_context_block())

    def _run_episode(self, n: int) -> EpisodeRecord:
        calls_from = len(self.report.event_log)
        frame = self._current_frame()
        self._perceive(frame, n)
        if self.npcs is not None:
            self.npcs.begin_episode(n, self.global_map)
        self._map_opening_screen(frame)
        self._name_people_on_screen()
        self._explore_now = self._check_stuck(frame, n)
        self._abandon_failing_plan(n)
        self._plan_goals(n)
        task, guidance = self._dispatch(frame)

        record = EpisodeRecord(n=n, task=task or "", guidance=guidance)
        self.report.episodes.append(record)

        if task is None:
            record.status = "no_task"
            record.summary = "The strategist could not write a task from this screen."
            self._finish_episode(record, calls_from)
            return record

        self._record.event(episode=n, layer="strategist", kind="intention", steps=self._env_steps(),
                           text=f"Task: {task}" + (f"\nGuidance: {guidance}" if guidance else ""))
        recorded = 0

        def record_so_far(_event=None) -> None:
            nonlocal recorded
            events = supervisor.report.event_log
            self._record_supervisor(events[recorded:], n)
            recorded = len(events)

        listeners = [self.npcs.on_env_step] if self.npcs is not None else []
        env = MappingEnvironment(self._env, self.global_map, self.tiles, self._parameters,
                                 listeners=listeners + [record_so_far], episode_number=n)
        step_from = self.global_map.step
        supervisor = PokemonPlayThroughSupervisor(
            task=task, env=env, game=self._game, max_steps=self._supervisor_max_steps,
            tile_recognizer=self.tiles, episode_number=n, guidance=guidance, parameters=self._parameters,
            max_new_tokens=self._supervisor_max_new_tokens, battle_tips=battle_tips(self.guide),
            screen_people=self._screen_people if self.npcs is not None else None,
            party_state=self.party,
            initial_blocked_moves=self._blocked_moves,
            **self._supervisor_kwargs,
        )
        env.marker = lambda: (len(supervisor.report.narrative), len(supervisor.report.event_log))
        supervisor._on_event_logged = record_so_far
        result = supervisor.evaluate()
        report = result["report"]
        supervisor_summary = str(result.get("summary") or "").strip()
        record.supervisor_report = report
        record.status = str(result.get("status", "unknown"))
        self.report.event_log.append(report)
        record_so_far()
        for b_place, by_dir in (getattr(supervisor, "_blocked_moves", None) or {}).items():
            dst_by_dir = self._blocked_moves.setdefault(b_place, {})
            for b_dir, notes in by_dir.items():
                dst_list = dst_by_dir.setdefault(b_dir, [])
                for note in notes:
                    if note not in dst_list:
                        dst_list.append(note)
        if report is not None and report.narrative:
            self._ingest_narrative_blocked_moves(
                report.narrative,
                segment=self.global_map.segment,
                end_pos=self.global_map.pos,
            )
        # Let a mid-door-warp black screen or active cutscene clear, so the next task starts from the new place.
        settle_screen(env)
        self._name_segments(report, n, step_from=step_from)
        self._read_conversations()
        new_warps = [w for w in self.global_map.warps if w[0] > step_from]
        events = record_events(
            self.guide,
            self.global_map,
            new_warps,
            n,
            self._parameters,
            episode_status=record.status,
            step_from=step_from,
        )

        before, frame = frame, self._current_frame()
        self._perceive(frame, n)
        self.global_map.refresh(self.tiles._by_hash)

        # The goal check sees only the report and the notepad; the map knows which buildings are done.
        buildings_now = self._building_summary()
        self._record_party_episode(record)
        conversation_digest = self._conversation_digest(n)
        if record.status == "lost_battle":
            closed = []
        else:
            self._sync_excursion_goal(n)
            if self._should_skip_goal_check_vlm(record, report, conversation_digest, new_warps):
                closed = []
            else:
                closed = check_goals(
                    self.goals,
                    report.digest + (f"\n\n{buildings_now}" if buildings_now else ""),
                    self.notepad.text,
                    self._vlm_caller,
                    self._game,
                    n,
                    current=self._current_place(),
                    parameters=self._parameters,
                    episode_status=record.status,
                    subgoal_every=self._subgoal_every,
                    explore=self._explore_context_block(),
                    knowledge_block=self._knowledge_context_block(),
                    has_unentered_terminus_door=(self._route_terminus_unentered_door() is not None),
                    has_unvisited_pokecenter_in_area=(self._unvisited_pokemon_center_door_in_area() is not None),
                    has_pending_post_defeat_prep=self._needs_post_gym_defeat_preparation(),
                )
                self._sync_excursion_goal(n)
        summary, town = self._review(report.digest, fallback_summary=supervisor_summary)
        record.summary = summary or record.summary
        prev_place = self._current_place()
        if town and hasattr(self.global_map, "record_outdoor_locality"):
            self.global_map.record_outdoor_locality(
                self.global_map.segment, self.global_map.pos, town, episode=n
            )
        town_event = record_new_town(self.guide, town, prev_place, n, self._parameters)
        if town_event is not None:
            events.append(town_event)
        extracted = False
        if self._should_extract_knowledge(report, conversation_digest, closed, town_event, record.status, n):
            self._extract_knowledge(report.digest + conversation_digest, before, frame, n)
            extracted = True
        self._reconcile_knowledge_locations_with_global_map(episode_number=n)
        if closed:
            if any(status == "complete" for _, status in closed):
                self.guide.mark_goal_completed(self.global_map, episode_number=n)
            if any(len(path) <= 3 for path, _ in closed):
                self.notepad.clear(episode_number=n)
        if record.status == "lost_battle":
            self._reflect_on_defeat(report, task, n)
            self._sync_excursion_goal(n)
        if (
            record.status == "completed"
            and not extracted
            and not closed
            and self.notepad.text.strip()
        ):
            self._update_notepad_deterministically(record.summary, n)
        else:
            self._update_notepad(report.digest, summary, n)
        self._sync_excursion_goal(n)
        if events and self._should_update_guide(events, record.status):
            update_guide(self.guide, events, report.digest, self._vlm_caller("guide_update"), self._game, n,
                         self._parameters)

        self._finish_episode(record, calls_from)
        return record

    def _read_conversations(self) -> None:
        if self.npcs is None:
            return
        try:
            self.npcs.prepare_episode_summaries(self.global_map, vlm_caller=self._vlm_caller)
        except (RecursionError, NameError, AttributeError, TypeError):
            raise
        except Exception as e:
            log_warn(f"NPC registry: reading the conversations failed and was skipped: "
                     f"{type(e).__name__}: {e}", self._parameters)

    def _conversation_digest(self, n: int) -> str:
        if self.npcs is None:
            return ""
        try:
            return self.npcs.digest_lines(n, self.global_map)
        except (RecursionError, NameError, AttributeError, TypeError):
            raise
        except Exception as e:
            log_warn(f"NPC registry: the conversation digest was skipped: {type(e).__name__}: {e}", self._parameters)
            return ""

    def _archive_episode(self, record: EpisodeRecord, calls_from: int) -> None:
        calls = [event for event in self.report.event_log[calls_from:]
                 if isinstance(event, StrategistVLMCallRecord)]
        archive = EpisodeArchive(
            game=self._game,
            strategist_name=self.__class__.__name__,
            init_kwargs=self._run_config(),
            detail=self._report_detail,
            episode=trim_episode(record, self._report_detail),
            strategist_calls=calls,
        )
        save_episode_report(self._dir, record.n, archive, self._parameters)

    def _finish_episode(self, record: EpisodeRecord, calls_from: int = 0) -> None:
        self.global_map.refresh(self.tiles._by_hash)
        added = self.global_map.end_episode(record.n, judge=self._judge_merge, episode_number=record.n)
        log_info(f"Global map: {added} new squares this episode, {self.global_map.n_cells} in all, "
                 f"{self.global_map.n_areas} area(s).", self._parameters)
        if self.npcs is not None:
            try:
                self.npcs.end_episode(self.global_map, vlm_caller=self._vlm_caller, episode_number=record.n)
            except (RecursionError, NameError, AttributeError, TypeError):
                raise
            except Exception as e:
                log_warn(f"NPC registry end-of-episode failed and was skipped: {type(e).__name__}: {e}",
                         self._parameters)
        self._record.event(episode=record.n, layer="strategist", kind="outcome", steps=self._env_steps(),
                           text=f"Status: {record.status}. {record.summary}")
        self.save_all(record.n)
        self._archive_episode(record, calls_from)


def _parse_dispatch(output: str) -> Tuple[Any, Optional[str]]:
    task = clean_value(parse_key_value(output, "Task"))
    if task is None:
        return None, "The `Task:` line was missing or empty. It must be one concrete sentence."
    return (task, clean_value(parse_key_value(output, "Guidance"))), None


def _parse_notepad_update(output: str) -> Tuple[Any, Optional[str]]:
    action, problem = single_value(output, "Action")
    action = (action or "").rstrip(".").strip().upper()
    if problem is not None or action not in ("APPEND", "REWRITE"):
        return None, "There must be exactly one `Action:` line, saying APPEND or REWRITE."
    lines = output.splitlines()
    starts = [i for i, line in enumerate(lines) if line.replace("**", "").strip().lower().startswith("notes:")]
    if len(starts) != 1:
        return None, f"There must be exactly one `Notes:` line, found {len(starts)}."
    first = lines[starts[0]].replace("**", "").strip()[len("notes:"):].strip()
    body = [first] + lines[starts[0] + 1:]
    notes = "\n".join(line for line in body if line.strip() != "[STOP]").strip()
    if not notes:
        return None, "The notes under `Notes:` were empty."
    return (action, notes), None


def _parse_facts(output: str) -> Tuple[Any, Optional[str]]:
    if "facts:" not in output.lower():
        return None, "There was no `Facts:` line. Give the facts as a list under it, or write `Facts: None`."
    facts = [fact for fact in (clean_value(item) for item in parse_list(output, "Facts")) if fact]
    if len(facts) > PokemonStrategist.MAX_FACTS:
        return None, f"{len(facts)} facts were given. Write at most {PokemonStrategist.MAX_FACTS}."
    return facts, None
