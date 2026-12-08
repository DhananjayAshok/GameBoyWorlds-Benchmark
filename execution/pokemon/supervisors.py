from collections import deque
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np

from execution.game_api import AgentState, WaitAction

from execution.executors import Executor
from execution.perception.pokemon.battle import (has_bottom_dialogue_box, has_bottom_location_banner,
                                                 has_emote_bubble,
                                                 has_menu_cursor,
                                                 has_top_dialogue_box, is_battle_screen,
                                                 healing_item_restore_amount,
                                                 is_blank_or_fade_frame,
                                                 is_healing_item_name,
                                                 is_overworld_confirmation_subbox,
                                                 is_overworld_pack_menu, is_pack_screen,
                                                 is_party_menu_screen, is_same_battle_frame,
                                                 is_unrevealed_battle_intro_frame,
                                                 read_battle_hud_hp, read_move_learning_dialogue_status,
                                                 read_pokemon_stats_screen_moves, read_tile_text)
from execution.perception.pokemon.navigation import (BLOCKED, DIRECTIONS, LEDGE, LEDGE_LEFT, WALKABLE, X_RANGE, Y_RANGE,
                                                     approach_cells, boundary_exit_direction, cell_kinds, compress_path, edge_cells,
                                                     edge_runs, filter_open_lane_edge_cells, format_path_runs,
                                                     in_bounds, is_boundary_exit_direction, is_corner_wall_closed_unmapped_cell,
                                                     is_on_edge, parse_all_cells, parse_avoided_cells, parse_cell, parse_edge_direction, shortest_path,
                                                     tall_grass_cells, warp_cells)
from execution.perception.pokemon.tiles import TileRecognizer, describe_state_screen, verbalize_tiles
from execution.pokemon.executors import (CombatExecutor, DialogueExecutor, FreeExecutor,
                                         InteractionExecutor, MenuExecutor,
                                         BATTLE_ENDED, BATTLE_LEFT_TO_DIALOGUE, BATTLE_LEFT_TO_MENU,
                                         DIALOGUE_CLEARED, DIALOGUE_LEFT_TO_BATTLE, DIALOGUE_LEFT_TO_MENU,
                                         FREE_OK, LOCATION_FAIL_CODES,
                                         MENU_LEFT_TO_BATTLE, MENU_LEFT_TO_DIALOGUE, MENU_OK,
                                         MOVE_OK, MOVE_TARGET_AMBIGUOUS,
                                         OffScreenMoveExecutor, OnScreenMoveExecutor,
                                         drop_prefix_crops, effective_agent_state,
                                         is_consequential_confirmation_prompt,
                                         extract_bottom_dialogue_crop, settle_overworld_free_roam,
                                         settle_overworld_menu_state)
from execution.pokemon.prompts import (PLAYTHROUGH_ACHIEVABLE_PROMPT, PLAYTHROUGH_AFTER_BLOCK,
                                       PLAYTHROUGH_AREA_MAP_BLOCK, PLAYTHROUGH_ATTEMPTS_BLOCK,
                                       PLAYTHROUGH_BATTLE_INSTRUCTIONS_PROMPT, PLAYTHROUGH_BATTLE_TIPS_BLOCK,
                                       PLAYTHROUGH_CLARIFY_TARGET_PROMPT, PLAYTHROUGH_DECISION_RETRY_BLOCK,
                                       PLAYTHROUGH_GUIDANCE_BLOCK,
                                       PLAYTHROUGH_JUDGE_PROMPT, PLAYTHROUGH_LOG_BLOCK,
                                       PLAYTHROUGH_MENU_OBJECTIVE_PROMPT, PLAYTHROUGH_PLAN_PROMPT,
                                       PLAYTHROUGH_REMAINING_SUBGOALS_BLOCK, PLAYTHROUGH_REMAINING_SUBGOALS_LINE,
                                       PLAYTHROUGH_SUBGOAL_DECISION_PROMPT, PLAYTHROUGH_TASK_CHECK_PROMPT,
                                       PLAYTHROUGH_TEXT_BLOCK, PRIMITIVES)
from execution.strategist.pokemon.global_map.model import UNKNOWN, is_door
from execution.strategist.pokemon.global_map.routes import blocked_target_cells
from execution.strategist.pokemon.party_state import PartyInventoryState
from execution.strategist.pokemon.global_map.text import (
    LEGEND,
    ascii_window,
    door_lines,
    frontier_targets,
    traversed_walkway_lines,
    untried_object_lines,
)
from execution.report import ExecutorReport
from execution.supervisors.base import Supervisor
from utils import log_error, log_warn, parse_int, parse_key_value, parse_list, parse_yes_no

ACTIONS: Dict[str, Tuple[str, bool, Optional[str]]] = {
    "MoveTo": ("on_screen_move", True, None),
    "MoveOff": ("off_screen_move", True, None),
    "Interact": ("interaction", True, None),
    "Battle": ("combat", False, "win the current battle"),
    "Menu": ("menu", True, None),
    "Dialogue": ("dialogue", False, "clear the dialogue on screen"),
    "Free": ("free", True, None),
}
MOVE_TAGS = ("on_screen_move", "off_screen_move")
EXECUTOR_STEPS = {
    "on_screen_move": 20,
    "off_screen_move": 20,
    "interaction": 3,
    "menu": 25,
    "combat": 60,
    "dialogue": 10,
    "free": 15,
}
ACTION_PATTERN = re.compile(r"^\s*`?(" + "|".join(ACTIONS) + r")\s*\((.*)\)\s*`?\s*\.?\s*$", re.IGNORECASE | re.DOTALL)


FREE_TERMINATION_PATTERN = re.compile(r"[;,.]?\s*stop\s+when\s*:?\s*", re.IGNORECASE)

_FREE_DIR_WORD_MAP = {
    "up": "up", "north": "up",
    "down": "down", "south": "down",
    "left": "left", "west": "left",
    "right": "right", "east": "right",
}
_FREE_NUM_WORD_MAP = {
    "once": 1, "one": 1,
    "twice": 2, "two": 2,
    "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_FREE_COUNT_TOKEN = r"(?:\d+|once|twice|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_FREE_DIR_TOKEN = r"(?:up|down|left|right|north|south|west|east)"
_FREE_COUNTED_DIR_PATTERN = re.compile(
    rf"\b(?:"
    rf"(?P<dir1>{_FREE_DIR_TOKEN})\s+(?P<cnt1>{_FREE_COUNT_TOKEN})(?:\s+(?:times?|steps?|tiles?|squares?))?\b"
    rf"|(?P<cnt2>{_FREE_COUNT_TOKEN})\s+(?:times?|steps?|tiles?|squares?)\s+(?:to\s+the\s+)?(?P<dir2>{_FREE_DIR_TOKEN})\b"
    rf")",
    re.IGNORECASE,
)
_FREE_CLAUSE_DIR_PATTERN = re.compile(
    rf"\b(?:press(?:ing)?|walk(?:ing)?|mov(?:e|ing)|go(?:ing)?|step(?:ping)?|head(?:ing)?)\s+(?P<dir>{_FREE_DIR_TOKEN})\b",
    re.IGNORECASE,
)


def _parse_count_token(token: str) -> int:
    t = token.strip().lower()
    if t.isdigit():
        return int(t)
    return _FREE_NUM_WORD_MAP.get(t, 1)


_FREE_DEST_SUMMARY_SPLIT_RE = re.compile(
    r"\b(?:to\s+(?:stand|be\s+standing|end\s+up)|so\s+that\s+the\s+player\s+is\s+(?:standing|at)|and\s+is\s+standing)\b",
    re.IGNORECASE,
)


def parse_free_directional_legs(instruction: str, *, counted_only: bool = False) -> List[Tuple[str, int]]:
    head_instruction = _FREE_DEST_SUMMARY_SPLIT_RE.split(instruction, maxsplit=1)[0]
    scan_instruction = head_instruction if _FREE_COUNTED_DIR_PATTERN.search(head_instruction) else instruction
    legs: List[Tuple[str, int]] = []
    last_end: Optional[int] = None
    last_dc: Optional[Tuple[str, int]] = None
    for m in _FREE_COUNTED_DIR_PATTERN.finditer(scan_instruction):
        d_raw = m.group("dir1") or m.group("dir2")
        c_raw = m.group("cnt1") or m.group("cnt2")
        if d_raw and c_raw:
            d = _FREE_DIR_WORD_MAP[d_raw.lower()]
            c = _parse_count_token(c_raw)
            if c > 0:
                if legs and legs[-1][0] == d:
                    between = scan_instruction[last_end:m.start()].strip().lower() if last_end is not None else ""
                    if last_dc == (d, c) and re.match(
                        r"^(?:to\s+(?:walk|move|step|go|head|reach)|in\s+order\s+to\b|\()",
                        between,
                    ):
                        last_end = m.end()
                        continue
                    legs[-1] = (d, legs[-1][1] + c)
                else:
                    legs.append((d, c))
                last_end = m.end()
                last_dc = (d, c)
    if legs or counted_only:
        return legs
    for m in _FREE_CLAUSE_DIR_PATTERN.finditer(instruction):
        prefix = instruction[max(0, m.start() - 4):m.start()].lower()
        if "to " in prefix and legs:
            continue
        d = _FREE_DIR_WORD_MAP[m.group("dir").lower()]
        if not legs or legs[-1][0] != d:
            legs.append((d, 1))
    return legs


def split_free_argument(argument: str) -> Tuple[str, Optional[str]]:
    parts = FREE_TERMINATION_PATTERN.split(argument, maxsplit=1)
    instruction = parts[0].strip().strip("\"'")
    termination = parts[1].strip().strip("\"'") if len(parts) > 1 else None
    return instruction or argument, termination


def parse_decision(output: str) -> Optional[Tuple[str, Optional[str]]]:
    line = parse_key_value(output, "Action")
    if line is None:
        return None
    match = ACTION_PATTERN.match(line)
    if match is None:
        return None
    name = next(a for a in ACTIONS if a.lower() == match.group(1).lower())
    argument = match.group(2).strip().strip("\"'") or None
    requires_argument = ACTIONS[name][1]
    if requires_argument and argument is None:
        return None
    return name, argument


class PokemonPlayThroughSupervisor(Supervisor):
    EXECUTORS: Dict[str, Type[Executor]] = {
        "interaction": InteractionExecutor,
        "on_screen_move": OnScreenMoveExecutor,
        "off_screen_move": OffScreenMoveExecutor,
        "combat": CombatExecutor,
        "menu": MenuExecutor,
        "dialogue": DialogueExecutor,
        "free": FreeExecutor,
    }
    CLEAR_EVENT_INSTRUCTION = ("Clear the event that is going on, most likely by pressing A or B until the player "
                               "has control of their character again and can walk around.")
    ANSWER_PROMPT_INSTRUCTION = ("A question with two choices is on screen and its answer has consequences. Read "
                                 "it, and answer as the current goal requires: A chooses the option the cursor is "
                                 "on, up and down move the cursor, and B declines. When in doubt, decline.")
    CLEAR_EVENT_TERMINATION = ("the player is standing on the map with no text box, menu or battle on screen, "
                               "free to walk again")
    MAX_CLARIFICATIONS = 2
    MAX_SUBGOAL_ATTEMPTS = 4
    MAX_SUBGOAL_ITERATIONS = 12
    MAX_REPLANS = 2
    MAX_CONTINUATION_REPLANS = 3
    MAX_TOTAL_EXECUTOR_CALLS = 30
    MAX_INTERRUPTION_CHAIN = 6
    MAX_WILD_MOVE_RESUMES = 3
    WILD_FLEE_INSTRUCTION = "Run away from the wild Pokemon immediately to continue your task."

    def __init__(self, task: str, env, game: str, max_steps: int,
                 tile_recognizer: TileRecognizer, episode_number: int, guidance: Optional[str] = None,
                 battle_tips: Optional[List[str]] = None,
                 screen_people: Optional[Callable[[], Dict[Tuple[int, int], str]]] = None,
                 party_state: Optional[PartyInventoryState] = None,
                 initial_battle_hp: Optional[Tuple[int, int]] = None,
                 initial_healing_bag_empty: bool = False,
                 initial_pokemon_status: Optional[str] = None,
                 initial_status_heal_bag_empty: bool = False,
                 initial_zero_pp_moves: Optional[List[str]] = None,
                 initial_known_bag_items: Optional[List[str]] = None,
                 initial_known_bag_complete: bool = False,
                 initial_blocked_moves: Optional[Dict[Tuple[int, Tuple[int, int]], Dict[str, List[str]]]] = None,
                 **kwargs: Any) -> None:
        self._screen_people = screen_people
        self._current_tag: Optional[str] = None
        self._guidance = guidance
        self._battle_tips = list(battle_tips or [])
        if party_state is None:
            party_state = PartyInventoryState(
                items=list(initial_known_bag_items or []),
                saw_top=bool(initial_known_bag_complete),
                saw_bottom=bool(initial_known_bag_complete),
                healing_exhausted=bool(initial_healing_bag_empty),
                status_heal_exhausted=bool(initial_status_heal_bag_empty),
                last_battle_hp=initial_battle_hp,
                active_pokemon_status=initial_pokemon_status or None,
                zero_pp_moves=list(initial_zero_pp_moves or []),
            )
        self.party_state: PartyInventoryState = party_state
        self._losses_at_start = env.get_info()["pokemon_core"].get("n_battles_lost", 0)
        gmap_init = getattr(env, "_map", None)
        self._defeats_at_start = len(getattr(gmap_init, "defeats", ()) or ())
        self._tile_recognizer = tile_recognizer
        self._episode_number = episode_number
        if hasattr(self._tile_recognizer, "_episode") and episode_number > 0:
            self._tile_recognizer._episode = episode_number
        try:
            env._episode = episode_number
        except Exception:  # noqa: BLE001
            pass
        self._screen_tiles: Optional[str] = None
        self._identified = None
        self._ongoing_combat_state: Optional[Dict[str, Any]] = None
        self._last_perceived_frame: Optional[np.ndarray] = None
        self._last_perceived_step: Optional[int] = None
        self._last_perceived_kinds: Optional[Dict[Tuple[int, int], str]] = None
        self._last_perceived_people: Optional[Dict[Tuple[int, int], str]] = None
        self._calls = 0
        self._total_calls = 0
        self._max_total_calls = max(self.MAX_TOTAL_EXECUTOR_CALLS, max_steps * 3)
        self._start_place: Optional[Tuple[int, Tuple[int, int]]] = None
        self._leg_stops: List[Tuple[int, Tuple[int, int]]] = []
        self._leg_departures: List[Tuple[Tuple[int, Tuple[int, int]], str, Tuple[int, Tuple[int, int]]]] = []
        self._blocked_moves: Dict[Tuple[int, Tuple[int, int]], Dict[str, List[str]]] = {
            k: {d: list(notes) for d, notes in by_dir.items()}
            for k, by_dir in (initial_blocked_moves or {}).items()
        }
        self._last_settled_step: Optional[int] = None
        self._dialogue_clear_failed: bool = False
        self._dialogue_executor_failed: bool = False
        self._free_in_dialogue_failed: bool = False
        self._dialogue_fail_count: int = 0
        self._zero_step_dialogue_failures: int = 0
        self._dialogue_failed_step: Optional[int] = None
        self._last_failed_dialogue_text: Optional[str] = None
        self.last_executor = None
        self.plan: List[str] = []
        super().__init__(task=task, executor_class=None, env=env, game=game,
                         max_steps=max_steps, **kwargs)
        self._tile_recognizer.set_vlm_call(self._vlm_caller("perception"))
        self._record_map_stop()

    def _run_config(self) -> dict:
        config = super()._run_config()
        config["guidance"] = self._guidance
        config["battle_tips"] = list(self._battle_tips)
        config["tile_recognizer"] = self._tile_recognizer.name
        config["episode_number"] = self._episode_number
        config["max_executor_calls"] = self._max_steps
        config["max_total_executor_calls"] = self._max_total_calls
        config["max_subgoal_attempts"] = self.MAX_SUBGOAL_ATTEMPTS
        config["max_subgoal_iterations"] = self.MAX_SUBGOAL_ITERATIONS
        config["max_replans"] = self.MAX_REPLANS
        return config

    def _current_frame(self):
        return self._env.get_info()["core"]["current_frame"]

    def _agent_state(self):
        return self._env.get_info()["pokemon_core"]["agent_state"]

    def _effective_state(self, frame=None, raw_state=None) -> AgentState:
        raw = self._agent_state() if raw_state is None else raw_state
        if raw in (AgentState.IN_MENU, AgentState.FREE_ROAM, AgentState.IN_DIALOGUE):
            frame = self._current_frame() if frame is None else frame
            return effective_agent_state(raw, frame)
        return raw

    def _is_in_dialogue(self, frame=None) -> bool:
        return self._effective_state(frame) == AgentState.IN_DIALOGUE

    def _is_plain_overworld_frame(self, frame) -> bool:
        return not (
            self._effective_state(frame) != AgentState.FREE_ROAM
            or self._is_in_dialogue(frame)
            or has_bottom_dialogue_box(frame)
            or has_top_dialogue_box(frame)
            or has_emote_bubble(frame)
            or is_blank_or_fade_frame(frame)
            or has_menu_cursor(frame)
            or is_battle_screen(frame)
        )

    @staticmethod
    def _walk_goals(kinds, cell: Tuple[int, int], identified, people) -> List[Tuple[int, int]]:
        if kinds.get(cell) == WALKABLE:
            return [cell]
        return list(approach_cells(kinds, cell, identified=identified, people=people))

    def _resolved_start(self, gmap) -> Tuple[Optional[int], Optional[Tuple[int, int]]]:
        if self._start_place is None:
            return None, None
        return gmap.resolve(self._start_place[0], self._start_place[1])

    @staticmethod
    def _places_in_segment(gmap, places, seg: int) -> set:
        found: set = set()
        for p_seg, p_pos in places:
            try:
                r_seg, r_pos = gmap.resolve(p_seg, p_pos)
                if r_seg == seg:
                    found.add(r_pos)
            except Exception:  # noqa: BLE001
                pass
        return found

    @staticmethod
    def _walked_clause(b_pos: Tuple[int, int], a_pos: Tuple[int, int], task: str, move_dir: Optional[str] = None) -> str:
        steps_taken = abs(a_pos[0] - b_pos[0]) + abs(a_pos[1] - b_pos[1])
        cardinal = (
            {"up": "north", "down": "south", "left": "west", "right": "east"}[move_dir] + " "
            if move_dir is not None
            else ""
        )
        return (
            f"The player walked {steps_taken} step{'s' if steps_taken != 1 else ''} {cardinal}"
            f"from {b_pos} to {a_pos} ({task})"
        )

    @staticmethod
    def _track_place(places: List[Tuple[int, Tuple[int, int]]], place: Optional[Tuple[int, Tuple[int, int]]]) -> None:
        if place is not None and (not places or places[-1] != place):
            places.append(place)

    def _leg_end_status(self, request: str, attempts: List[str]) -> Optional[str]:
        if self._battles_lost():
            note = f"{request}: the player lost a battle and blacked out"
            self._note(note)
            attempts.append(note)
            return "lost_battle"
        if self._env_done():
            note = f"{request} used up the last of the environment's steps"
            self._note(note)
            attempts.append(note)
            return "env_done"
        return None

    def _note_interrupted_leg(self, request: str, state: str, handled: Dict[str, Any], move_tag: str,
                              attempts: List[str]) -> Optional[str]:
        note = (f"{request} was interrupted while the game was in {state}; "
                f"dealt with it ({handled['reason']}){self._dialogue_snippet(handled)}")
        if move_tag:
            note = f"{move_tag} {note}"
        self._note(note)
        attempts.append(note)
        if self._battles_lost():
            self._note("the player lost a battle and blacked out")
            return "lost_battle"
        if self._env_done():
            return "env_done"
        return None

    def _note_leg_summary(self, request: str, summary: str, move_tag: str, attempts: List[str]) -> None:
        if move_tag and move_tag not in summary:
            summary = f"{move_tag} {summary}"
        self._note(summary)
        attempts.append(f"{request}: {summary}")

    def _is_in_overworld_modal(self, frame=None) -> bool:
        fr = self._current_frame() if frame is None else frame
        return self._is_in_dialogue(fr) or (
            self._agent_state() == AgentState.IN_MENU and is_overworld_confirmation_subbox(fr)
        )

    def _current_step_count(self) -> Optional[int]:
        return getattr(getattr(self._env, "_emulator", None), "step_count", None)

    def _reset_dialogue_failure_state(self) -> None:
        self._dialogue_clear_failed = False
        self._dialogue_executor_failed = False
        self._free_in_dialogue_failed = False
        self._dialogue_fail_count = 0
        self._zero_step_dialogue_failures = 0
        self._dialogue_failed_step = None
        self._last_failed_dialogue_text = None
        self._last_stalled_modal_frame = None

    def _sync_dialogue_failure_state(self) -> None:
        if not self._is_in_overworld_modal():
            self._reset_dialogue_failure_state()
            return
        stalled_frame = getattr(self, "_last_stalled_modal_frame", None)
        cur_frame = self._current_frame()
        if (
            stalled_frame is not None
            and cur_frame is not None
            and not is_same_battle_frame(stalled_frame, cur_frame)
        ):
            self._reset_dialogue_failure_state()

    @staticmethod
    def _is_dialogue_step_stalled(step_rec: Any) -> bool:
        if getattr(step_rec, "action_success", 0) == -1:
            return True
        if not getattr(step_rec, "frame_changed", False):
            return True
        fb = getattr(step_rec, "frame_before", None)
        fa = getattr(step_rec, "frame_after", None)
        if fb is not None and fa is not None and is_same_battle_frame(fb, fa):
            return True
        return False

    @classmethod
    def _trailing_dialogue_steps_stalled(cls, report: ExecutorReport, min_stalled: int = 3) -> bool:
        steps = getattr(report, "steps", None) or []
        if not steps:
            return True
        if len(steps) < min_stalled:
            return all(cls._is_dialogue_step_stalled(s) for s in steps)
        tail = steps[-min_stalled:]
        return all(cls._is_dialogue_step_stalled(s) for s in tail)

    def _record_dialogue_executor_outcome(
        self,
        tag: str,
        executor: Any,
        result: Dict[str, Any],
        was_in_dialogue: bool,
        step_before: Optional[int],
        step_after: Optional[int],
        frame_before: Optional[np.ndarray] = None,
        frame_after: Optional[np.ndarray] = None,
    ) -> None:
        cur_frame = self._current_frame() if frame_after is None else frame_after
        if not self._is_in_overworld_modal(cur_frame):
            self._reset_dialogue_failure_state()
            return
        stalled_frame = getattr(self, "_last_stalled_modal_frame", None)
        if (
            stalled_frame is not None
            and cur_frame is not None
            and not is_same_battle_frame(stalled_frame, cur_frame)
        ):
            self._reset_dialogue_failure_state()
        if result.get("succeeded"):
            return
        report = result.get("report")
        dialogue_text = " ".join(str(result.get("dialogue") or getattr(executor, "dialogue_text", "") or "").split())
        zero_steps = step_before is not None and step_after == step_before
        tail_stalled = report is not None and self._trailing_dialogue_steps_stalled(report)
        net_frame_stalled = bool(
            frame_before is not None
            and cur_frame is not None
            and is_same_battle_frame(frame_before, cur_frame)
        )
        same_as_prior_stalled_frame = bool(
            stalled_frame is not None
            and cur_frame is not None
            and is_same_battle_frame(stalled_frame, cur_frame)
        )
        same_text = bool(
            dialogue_text
            and self._last_failed_dialogue_text
            and dialogue_text == self._last_failed_dialogue_text
        )
        no_visual_progress = zero_steps or tail_stalled or net_frame_stalled or same_as_prior_stalled_frame
        if tag == "dialogue":
            self._dialogue_clear_failed = True
            self._dialogue_fail_count += 1
            self._dialogue_failed_step = step_after
            if (
                no_visual_progress
                or same_text
                or result.get("reason") == "dialogue_stuck"
                or self._dialogue_fail_count >= 2
            ):
                self._dialogue_executor_failed = True
            if no_visual_progress:
                self._zero_step_dialogue_failures += 1
                if cur_frame is not None:
                    self._last_stalled_modal_frame = cur_frame
            else:
                self._zero_step_dialogue_failures = 0
            if dialogue_text:
                self._last_failed_dialogue_text = dialogue_text
        elif tag == "free" and result.get("reason") != "move_interrupted":
            presses = [str(p).lower() for p in (getattr(executor, "presses", None) or ())]
            press_outcomes = [str(o).lower() for o in (getattr(executor, "press_outcomes", None) or ())]
            a_tail = len(presses) >= 3 and all(p == "a" for p in presses[-3:])
            ab_tail = len(presses) >= 3 and all(p in ("a", "b") for p in presses[-3:])
            dialogue_tail = len(press_outcomes) >= 3 and all(
                ("advanced dialogue" in o or "answered confirmation prompt" in o)
                for o in press_outcomes[-3:]
            )
            in_dialogue_tail = was_in_dialogue or dialogue_tail or ab_tail
            if not (in_dialogue_tail or no_visual_progress):
                return
            self._dialogue_clear_failed = True
            self._dialogue_failed_step = step_after
            if (no_visual_progress or same_text) and (in_dialogue_tail or a_tail):
                if a_tail and "b" not in presses[-5:]:
                    self._dialogue_executor_failed = True
                if in_dialogue_tail:
                    self._free_in_dialogue_failed = True
            if no_visual_progress:
                self._zero_step_dialogue_failures += 1
                if cur_frame is not None:
                    self._last_stalled_modal_frame = cur_frame
            else:
                self._zero_step_dialogue_failures = 0
            if dialogue_text:
                self._last_failed_dialogue_text = dialogue_text
        elif tag == "interaction":
            if not (was_in_dialogue or no_visual_progress):
                return
            self._dialogue_clear_failed = True
            self._dialogue_failed_step = step_after
            if no_visual_progress or same_text:
                self._dialogue_executor_failed = True
            if no_visual_progress:
                self._zero_step_dialogue_failures += 1
                if cur_frame is not None:
                    self._last_stalled_modal_frame = cur_frame
            else:
                self._zero_step_dialogue_failures = 0
            if dialogue_text:
                self._last_failed_dialogue_text = dialogue_text

    def _is_dialogue_unrecoverable(self) -> bool:
        return (
            self._is_in_overworld_modal()
            and self._dialogue_executor_failed
            and self._free_in_dialogue_failed
            and self._zero_step_dialogue_failures >= 2
        )

    @staticmethod
    def _is_dialogue_closing_subgoal(text: str) -> bool:
        if not text:
            return False
        has_dialogue_term = bool(
            re.search(
                r"\b(?:dialogue|text\s*box|conversation|cutscene|call|message|banner)\b",
                text,
                re.IGNORECASE,
            )
        )
        has_close_term = bool(
            re.search(
                r"\b(?:close[ds]?|clear(?:ed)?|dismiss(?:ed)?|finish(?:ed)?|end(?:ed)?|complete[ds]?|back\s+in\s+free\s+roam|return(?:ed)?\s+to\s+free\s+roam)\b",
                text,
                re.IGNORECASE,
            )
        )
        return has_dialogue_term and has_close_term

    def _global_map(self):
        return getattr(self._env, "_map", None)

    def _current_map_place(self) -> Optional[Tuple[int, Tuple[int, int]]]:
        gmap = self._global_map()
        if gmap is None or not getattr(gmap, "current", None) or getattr(gmap, "pos", None) is None:
            return None
        try:
            return gmap.resolve(gmap.segment, gmap.pos)
        except Exception:  # noqa: BLE001
            return None

    @property
    def _last_seen_battle_hp(self) -> Optional[Tuple[int, int]]:
        return self.party_state.last_battle_hp

    @_last_seen_battle_hp.setter
    def _last_seen_battle_hp(self, value: Optional[Tuple[int, int]]) -> None:
        self.party_state.last_battle_hp = value

    @property
    def _healing_bag_empty(self) -> bool:
        return self.party_state.healing_bag_empty

    @_healing_bag_empty.setter
    def _healing_bag_empty(self, value: bool) -> None:
        self.party_state.healing_bag_empty = bool(value)

    @property
    def _active_pokemon_status(self) -> Optional[str]:
        return self.party_state.active_pokemon_status

    @_active_pokemon_status.setter
    def _active_pokemon_status(self, value: Optional[str]) -> None:
        self.party_state.active_pokemon_status = value or None

    @property
    def _status_heal_bag_empty(self) -> bool:
        return self.party_state.status_heal_bag_empty

    @_status_heal_bag_empty.setter
    def _status_heal_bag_empty(self, value: bool) -> None:
        self.party_state.status_heal_bag_empty = bool(value)

    @property
    def _zero_pp_moves(self) -> List[str]:
        return self.party_state.zero_pp_moves

    @_zero_pp_moves.setter
    def _zero_pp_moves(self, value: List[str]) -> None:
        self.party_state.zero_pp_moves = list(value or [])

    @property
    def _learned_moves(self) -> List[str]:
        return getattr(self.party_state, "learned_moves", [])

    def _scan_frame_for_party_move_status(self, frame) -> None:
        stats_moves = read_pokemon_stats_screen_moves(frame)
        if stats_moves is not None:
            st_poke, st_move_list = stats_moves
            self.party_state.record_stats_screen_moves(st_poke, st_move_list, episode_number=self._episode_number)
        st = read_move_learning_dialogue_status(frame)
        if st is None:
            return
        kind, pokemon, move = st
        if kind in ("learned", "knows"):
            self.party_state.record_learned_move(move, pokemon, episode_number=self._episode_number)
        elif kind == "forgot":
            self.party_state.record_forgotten_move(move, pokemon, episode_number=self._episode_number)

    @property
    def _known_bag_items(self) -> List[str]:
        return self.party_state.items

    @_known_bag_items.setter
    def _known_bag_items(self, value: List[str]) -> None:
        self.party_state.items = [
            PartyInventoryState.normalize_item_name(x) for x in (value or [])
            if PartyInventoryState.normalize_item_name(x)
        ]

    @property
    def _known_bag_complete(self) -> bool:
        return self.party_state.bag_complete

    @_known_bag_complete.setter
    def _known_bag_complete(self, value: bool) -> None:
        self.party_state.bag_complete = bool(value)

    @property
    def _poison_step_remainder(self) -> int:
        return self.party_state.poison_step_remainder

    @_poison_step_remainder.setter
    def _poison_step_remainder(self, value: int) -> None:
        self.party_state.poison_step_remainder = int(value)

    def _apply_overworld_poison_step_decay(
        self,
        prev_place: Tuple[int, Tuple[int, int]],
        next_place: Tuple[int, Tuple[int, int]],
    ) -> None:
        if self._active_pokemon_status != "PSN" or self._last_seen_battle_hp is None:
            return
        gmap = self._global_map()
        if gmap is None:
            return
        try:
            p_seg, p_pos = gmap.resolve(prev_place[0], prev_place[1])
            n_seg, n_pos = gmap.resolve(next_place[0], next_place[1])
        except Exception:  # noqa: BLE001
            return
        steps_walked = (
            abs(n_pos[0] - p_pos[0]) + abs(n_pos[1] - p_pos[1])
            if p_seg == n_seg
            else 1
        )
        self.party_state.record_overworld_steps(steps_walked)

    def _record_map_stop(self) -> Optional[Tuple[int, Tuple[int, int]]]:
        place = self._current_map_place()
        if place is None:
            return None
        if self._start_place is None:
            self._start_place = place
        if not self._leg_stops or self._leg_stops[-1] != place:
            if self._leg_stops:
                self._apply_overworld_poison_step_decay(self._leg_stops[-1], place)
            self._leg_stops.append(place)
        return place

    def _current_segment_blocked_moves(self) -> Dict[Tuple[int, int], set]:
        gmap = self._global_map()
        place = self._current_map_place()
        if gmap is None or place is None:
            return {}
        cur_seg, _ = place
        extra: Dict[Tuple[int, int], set] = {}
        for (b_seg, b_pos), by_dir in self._blocked_moves.items():
            try:
                r_seg, r_pos = gmap.resolve(b_seg, b_pos)
            except Exception:  # noqa: BLE001
                continue
            if r_seg == cur_seg and by_dir:
                extra.setdefault(r_pos, set()).update(by_dir.keys())
        if hasattr(gmap, "segment_blocked_moves"):
            return gmap.segment_blocked_moves(cur_seg, extra)
        return extra

    def _local_blocked_cells(self) -> set:
        local_blocked = set(getattr(self._env, "blocked_cells", None) or ())
        gmap = self._global_map()
        place = self._current_map_place()
        if gmap is None or place is None:
            return local_blocked
        cur_seg, (px, py) = place
        seg_blocked_moves = self._current_segment_blocked_moves()
        if not seg_blocked_moves:
            return local_blocked
        for target in blocked_target_cells(gmap, cur_seg, seg_blocked_moves):
            rel = (target[0] - px, target[1] - py)
            if rel != (0, 0) and in_bounds(rel):
                local_blocked.add(rel)
        return local_blocked

    def _run_pocket_bounds(
        self,
        direction: str,
        run_cells: List[Tuple[int, int]],
    ) -> Optional[Tuple[set, set]]:
        gmap = self._global_map()
        place = self._current_map_place()
        if gmap is None or place is None or not run_cells:
            return None
        seg = gmap.current
        cur_seg, (px, py) = place
        seg_blocked_moves = self._current_segment_blocked_moves()
        blocked_targets = blocked_target_cells(gmap, cur_seg, seg_blocked_moves)
        gx_min, gx_max = px + min(X_RANGE), px + max(X_RANGE)
        gy_min, gy_max = py + min(Y_RANGE), py + max(Y_RANGE)

        def in_screen(g: Tuple[int, int]) -> bool:
            return gx_min <= g[0] <= gx_max and gy_min <= g[1] <= gy_max

        def in_half_plane(g: Tuple[int, int]) -> bool:
            if direction == "up":
                return g[1] >= gy_max
            if direction == "down":
                return g[1] <= gy_min
            if direction == "left":
                return g[0] <= gx_min
            return g[0] >= gx_max

        def strictly_beyond(g: Tuple[int, int]) -> bool:
            if direction == "up":
                return g[1] > gy_max
            if direction == "down":
                return g[1] < gy_min
            if direction == "left":
                return g[0] < gx_min
            return g[0] > gx_max

        door_leads: Dict[Tuple[int, int], Optional[int]] = {}
        if hasattr(gmap, "reachable_door_list"):
            try:
                for d in gmap.reachable_door_list(cur_seg):
                    for cell in d.get("cells", ()):
                        door_leads[cell] = d.get("leads_to")
            except Exception:  # noqa: BLE001
                door_leads = {}

        episode_visited_here = self._places_in_segment(gmap, getattr(self, "_leg_stops", ()), cur_seg)

        offscreen_entity_cells: set = set()
        if re.search(
            r"\b(?:leader|trainer|gym|person|people|npc|nurse|clerk|talk|speak|challenge|battle|defeat|interact|item|ball)\b",
            self._task or "",
            re.IGNORECASE,
        ):
            npc_reg = getattr(gmap, "_npcs", None) or getattr(self._env, "_npcs", None)
            if npc_reg is not None and hasattr(npc_reg, "people_here"):
                try:
                    for _, sq in npc_reg.people_here(gmap):
                        if strictly_beyond(sq):
                            offscreen_entity_cells.add(sq)
                except Exception:  # noqa: BLE001
                    pass
            for g_cell, mc in seg.items():
                if strictly_beyond(g_cell) and (
                    getattr(mc, "kind", None) in ("occupied", "item")
                    or bool(set(getattr(mc, "tags", ())) & {"npc", "item", "interactable object"})
                ):
                    offscreen_entity_cells.add(g_cell)

        def _has_unvisited_offscreen_entity(g: Tuple[int, int]) -> bool:
            if not offscreen_entity_cells or g not in offscreen_entity_cells:
                return False
            return not any(
                (g[0] + dx, g[1] + dy) in episode_visited_here
                for dx, dy in DIRECTIONS.values()
            )

        start_seg, start_pos = self._resolved_start(gmap)
        plan_text_here = " ".join(self.plan) if self.plan else ""
        raw_context_here = f"{self._task or ''} {self._guidance or ''} {getattr(self, '_active_subgoal', '') or ''} {plan_text_here}"
        norm_context_here = self._normalize_ascii_text(raw_context_here)
        mentioned_here = set(parse_all_cells(raw_context_here))
        stop_words_here = {"area", "the", "and", "overworld", "interior", "floor"}

        def _is_targeted_by_task(g: Tuple[int, int], leads: Optional[int] = None) -> bool:
            rel_cur = (g[0] - px, g[1] - py)
            rel_start = (
                (g[0] - start_pos[0], g[1] - start_pos[1])
                if (start_seg == cur_seg and start_pos is not None)
                else None
            )
            if rel_cur in mentioned_here or g in mentioned_here or (rel_start is not None and rel_start in mentioned_here):
                return True
            if leads is not None:
                try:
                    dest_pos = gmap.door_destination_pos(cur_seg, [g], leads) if hasattr(gmap, "door_destination_pos") else None
                    label = self._normalize_ascii_text(gmap.area_label(leads, dest_pos))
                    primary_label = label.split("(")[0].strip()
                    primary_words = [
                        w for w in re.findall(r"[a-z0-9]+", primary_label)
                        if len(w) >= 3 and w not in stop_words_here
                    ]
                    if primary_words and all(w in norm_context_here for w in primary_words):
                        return True
                except Exception:  # noqa: BLE001
                    pass
            return False

        def _is_open_door_cell(g: Tuple[int, int], c: Any) -> bool:
            if _is_targeted_by_task(g, door_leads.get(g)):
                return True
            if c is None or not is_door(c):
                return False
            if g not in door_leads:
                return True
            leads = door_leads[g]
            if leads is None:
                return True
            try:
                if getattr(gmap.info(leads), "explored", None) is not None and not gmap.frontier(leads):
                    return False
                if hasattr(gmap, "branch_exploration") and gmap.branch_exploration(cur_seg, leads).get("exhausted"):
                    return False
            except Exception:  # noqa: BLE001
                return True
            return True

        seeds = []
        for lx, ly in run_cells:
            eg = (px + lx, py + ly)
            if eg in blocked_targets:
                continue
            c = seg.get(eg)
            if c is None or c.kind == UNKNOWN or _is_open_door_cell(eg, c):
                return None
            if c.kind == WALKABLE:
                seeds.append(eg)
        if not seeds:
            return None

        def _step_neighbors(cur: Tuple[int, int]):
            cur_blocked_dirs = seg_blocked_moves.get(cur, set())
            for d_name, (nx_d, ny_d) in DIRECTIONS.items():
                if d_name in cur_blocked_dirs:
                    continue
                nxt = (cur[0] + nx_d, cur[1] + ny_d)
                nc = seg.get(nxt)
                if nc is not None and (
                    (nc.kind == LEDGE and d_name == "down")
                    or (nc.kind == LEDGE_LEFT and d_name == "left")
                ):
                    nxt = (nxt[0] + nx_d, nxt[1] + ny_d)
                    nc = seg.get(nxt)
                yield nxt, nc

        visited = set(seeds)
        queue = deque(seeds)
        beyond_cells = set()
        half_plane_open = False

        while queue:
            cur = queue.popleft()
            if strictly_beyond(cur):
                beyond_cells.add(cur)
            c = seg.get(cur)
            if _is_open_door_cell(cur, c):
                half_plane_open = True
                break
            for nxt, nc in _step_neighbors(cur):
                if nxt in blocked_targets:
                    continue
                if in_screen(nxt):
                    if nxt not in seeds:
                        continue
                if not in_half_plane(nxt):
                    if (
                        (nc is None and not is_corner_wall_closed_unmapped_cell(seg, nxt, direction))
                        or (nc is not None and nc.kind in (WALKABLE, UNKNOWN))
                        or _is_open_door_cell(nxt, nc)
                    ):
                        half_plane_open = True
                        break
                    continue
                if nc is None and is_corner_wall_closed_unmapped_cell(seg, nxt, direction):
                    continue
                if nc is None or nc.kind == UNKNOWN or _is_open_door_cell(nxt, nc) or _has_unvisited_offscreen_entity(nxt):
                    half_plane_open = True
                    break
                if nc.kind == WALKABLE and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
                    if len(visited) > 80:
                        half_plane_open = True
                        break
            if half_plane_open:
                break
        if not half_plane_open:
            return visited, beyond_cells

        for min_offset in (1, 2):
            def in_forward_offset(g: Tuple[int, int], off: int = min_offset) -> bool:
                if direction == "up":
                    return g[1] >= py + off
                if direction == "down":
                    return g[1] <= py - off
                if direction == "left":
                    return g[0] <= px - off
                return g[0] >= px + off

            visited2 = set(seeds)
            queue2 = deque(seeds)
            beyond2 = set()
            open2 = False
            while queue2:
                cur = queue2.popleft()
                if strictly_beyond(cur):
                    beyond2.add(cur)
                c = seg.get(cur)
                if _is_open_door_cell(cur, c):
                    open2 = True
                    break
                for nxt, nc in _step_neighbors(cur):
                    if nxt in blocked_targets or not in_forward_offset(nxt):
                        continue
                    if nc is None and is_corner_wall_closed_unmapped_cell(seg, nxt, direction):
                        continue
                    if nc is None or nc.kind == UNKNOWN or _is_open_door_cell(nxt, nc) or _has_unvisited_offscreen_entity(nxt):
                        open2 = True
                        break
                    if nc.kind == WALKABLE and nxt not in visited2:
                        visited2.add(nxt)
                        queue2.append(nxt)
                        if len(visited2) > 25:
                            open2 = True
                            break
                if open2:
                    break
            if not open2:
                return visited2, beyond2
        return None

    def _edge_pocket_note(self, direction: str, local_edge_cells: List[Tuple[int, int]]) -> Optional[str]:
        place = self._current_map_place()
        if place is None or not local_edge_cells:
            return None
        px, py = place[1]
        runs = edge_runs(local_edge_cells, direction)
        closed_runs = []
        open_runs = []
        visited_all: set = set()
        beyond_all: set = set()
        for r in runs:
            bounds = self._run_pocket_bounds(direction, r)
            if bounds is not None:
                closed_runs.append(r)
                visited_all |= bounds[0]
                beyond_all |= bounds[1]
            else:
                open_runs.append(r)
        if not closed_runs:
            return None
        xs = [c[0] - px for c in visited_all]
        ys = [c[1] - py for c in visited_all]
        if not open_runs:
            return (f" [mapped closed dead-end pocket beyond {direction} edge: "
                    f"{len(beyond_all)} off-screen walkable tile(s), relative x in [{min(xs)}, {max(xs)}], "
                    f"y in [{min(ys)}, {max(ys)}], no unexplored tiles or doors]")
        closed_cells = [c for r in closed_runs for c in r]
        closed_str = ", ".join(f"({x}, {y})" for x, y in closed_cells)
        return (f" [dead-end alcove at {closed_str}: leads into a mapped closed pocket "
                f"(relative x in [{min(xs)}, {max(xs)}], y in [{min(ys)}, {max(ys)}], no unexplored tiles or doors)]")

    def _describe_edges(
        self,
        kinds: Dict[Tuple[int, int], str],
        identified: Optional[Dict[Tuple[int, int, str], Any]] = None,
        people: Optional[Dict[Tuple[int, int], str]] = None,
    ) -> str:
        from execution.perception.pokemon.navigation import (
            edge_hazard_annotations,
            filter_open_lane_edge_cells,
            warp_cells,
        )
        gmap = self._global_map()
        warps = warp_cells(identified=identified, global_map=gmap)
        grass = tall_grass_cells(identified=identified, global_map=gmap)
        lines = []
        for direction in DIRECTIONS:
            cells = edge_cells(kinds, direction)
            if cells:
                runs = edge_runs(cells, direction)
                open_cells = [c for r in runs if self._run_pocket_bounds(direction, r) is None for c in r]
                open_lane_cells = filter_open_lane_edge_cells(
                    open_cells or cells, direction, kinds, gmap, identified=identified, people=people
                )
                listed = ", ".join(f"({x}, {y})" for x, y in cells)
                path = shortest_path(
                    kinds,
                    (0, 0),
                    open_lane_cells or open_cells or cells,
                    avoid_cells=warps,
                    people=people,
                    grass_cells=grass,
                )
                if path:
                    target = path[-1][2]
                    lat_path = shortest_path(
                        kinds,
                        (0, 0),
                        [target],
                        prefer_lateral=True,
                        avoid_cells=warps,
                        people=people,
                        grass_cells=grass,
                    )
                    runs_text = format_path_runs(compress_path(lat_path or path))
                    listed += f" (shortest path to {target}: {runs_text})"
                listed += edge_hazard_annotations(cells, kinds, people=people, direction=direction)
                note = self._edge_pocket_note(direction, cells)
                if note:
                    listed += note
            else:
                listed = "none"
            lines.append(f"- {direction} edge: {listed}")
        return "\n".join(lines)

    def _area_map_block(self, local_kinds: Optional[Dict[Tuple[int, int], str]] = None) -> str:
        gmap = self._global_map()
        place = self._current_map_place()
        if gmap is None or place is None:
            return ""
        if self._agent_state() != AgentState.FREE_ROAM or self._is_in_dialogue():
            return ""
        cur_seg, cur_pos = place
        lines = []
        if hasattr(gmap, "place_label"):
            try:
                lines.append(f"Current area: {gmap.place_label(cur_seg, cur_pos)}.")
            except Exception:  # noqa: BLE001
                pass
        remaining_calls = max(0, self._max_steps - self._calls)
        if self._start_place is not None:
            s_seg, s_pos = gmap.resolve(self._start_place[0], self._start_place[1])
            if s_seg == cur_seg:
                dx, dy = cur_pos[0] - s_pos[0], cur_pos[1] - s_pos[1]
                lines.append(
                    f"Current area coordinate: {cur_pos} (episode start: {s_pos}; "
                    f"net displacement: ({dx:+d}, {dy:+d}), where +x is right/east and +y is up/north; "
                    f"episode action budget used: {self._calls}/{self._max_steps}, {remaining_calls} remaining)."
                )
            else:
                lines.append(
                    f"Current area coordinate: {cur_pos} (entered a new area since episode start; "
                    f"episode action budget used: {self._calls}/{self._max_steps}, {remaining_calls} remaining)."
                )
        else:
            lines.append(
                f"Current area coordinate: {cur_pos} (+x is right/east, +y is up/north; "
                f"episode action budget used: {self._calls}/{self._max_steps}, {remaining_calls} remaining)."
            )
        same_seg_stops = []
        for seg, pos in self._leg_stops:
            r_seg, r_pos = gmap.resolve(seg, pos)
            if r_seg == cur_seg and (not same_seg_stops or same_seg_stops[-1] != r_pos):
                same_seg_stops.append(r_pos)
        if not same_seg_stops or same_seg_stops[-1] != cur_pos:
            same_seg_stops.append(cur_pos)
        if len(same_seg_stops) > 1:
            xs = [p[0] for p in same_seg_stops]
            ys = [p[1] for p in same_seg_stops]
            trail_str = " -> ".join(f"({x}, {y})" for x, y in same_seg_stops)
            lines.append(
                f"Leg positions visited in this area during this episode: {trail_str} "
                f"(x span [{min(xs)}, {max(xs)}], y span [{min(ys)}, {max(ys)}])."
            )
        prior_departures = []
        for dep_place, dep_req, dst_place in self._leg_departures:
            try:
                d_seg, d_pos = gmap.resolve(dep_place[0], dep_place[1])
                t_seg, t_pos = gmap.resolve(dst_place[0], dst_place[1])
            except Exception:  # noqa: BLE001
                continue
            if d_seg == cur_seg and d_pos == cur_pos and (d_seg, d_pos) != (t_seg, t_pos):
                entry = f"{dep_req} -> {t_pos}" if t_seg == cur_seg else f"{dep_req} -> entered another area"
                if entry not in prior_departures:
                    prior_departures.append(entry)
        if prior_departures:
            lines.append(
                f"Actions already taken from your current coordinate {cur_pos} earlier in this episode "
                f"(do NOT repeat a leg that led into a dead-end pocket): {'; '.join(prior_departures)}."
            )
        seg_blocked_moves = self._current_segment_blocked_moves()
        lines.append(
            "Map of what has been seen in this area around the player "
            "(@ is the player at (0, 0) on the current screen, north is up, one character per tile):"
        )
        lines.append(ascii_window(gmap, blocked_moves=seg_blocked_moves))
        lines.append("Legend: " + LEGEND)
        blocked_by_pos: Dict[Tuple[int, int], Dict[str, List[str]]] = {}
        for r_pos, dirs in seg_blocked_moves.items():
            for d in sorted(dirs):
                blocked_by_pos.setdefault(r_pos, {}).setdefault(d, [])
        for (b_seg, b_pos), by_dir in self._blocked_moves.items():
            r_seg, r_pos = gmap.resolve(b_seg, b_pos)
            if r_seg == cur_seg:
                valid_dirs = seg_blocked_moves.get(r_pos, set())
                for d, notes in by_dir.items():
                    if d not in valid_dirs:
                        continue
                    dst_notes = blocked_by_pos.setdefault(r_pos, {}).setdefault(d, [])
                    for n_str in notes:
                        if n_str not in dst_notes:
                            dst_notes.append(n_str)
        blocked_lines = []
        for r_pos in sorted(blocked_by_pos):
            by_dir = blocked_by_pos[r_pos]
            if not by_dir:
                continue
            here_tag = " [HERE]" if r_pos == cur_pos else ""
            dir_summaries = [
                f"{d} ({'; '.join(notes[-2:])})" if notes else d
                for d, notes in by_dir.items()
            ]
            blocked_lines.append(f"- at {r_pos}{here_tag}: blocked moving {', '.join(dir_summaries)}")
        if blocked_lines:
            lines.append("Blocked movement directions recorded in this area during this episode (do NOT repeat these from the same coordinate):")
            lines.extend(blocked_lines)
        lines += traversed_walkway_lines(gmap, local_kinds, blocked_moves=seg_blocked_moves)
        lines += door_lines(gmap, local_kinds, blocked_moves=seg_blocked_moves)
        frontier_count = len(gmap.frontier())
        targets, _ = frontier_targets(gmap, local_kinds, blocked_moves=seg_blocked_moves)
        if targets:
            lines.append(
                f"Nearest unexplored map edges in this area ({frontier_count} reachable unexplored edge square(s) "
                f"remaining in this area; x = steps right, y = steps up from the player):"
            )
            for t in targets[:6]:
                where = "on screen, reachable" if t["on_screen"] else "off screen"
                leg_note = f" [next on-screen leg: {t['next_leg']}]" if t.get("next_leg") else ""
                if t.get("path_moves"):
                    route_note = f"{where}; mapped route ({t['path_steps']} moves): {t['path_moves']}{leg_note}"
                elif t.get("path_steps") is None:
                    route_note = f"{where}; no direct mapped path yet"
                else:
                    route_note = where
                lines.append(f"- ({t['dx']}, {t['dy']}): {t['steps']} steps {t['sector']} ({route_note})")
        elif frontier_count == 0:
            lines.append("All reachable map edges in this area have been explored (0 unexplored edge squares remaining).")
            lines += untried_object_lines(gmap)
        hp_block = self._party_hp_block()
        if hp_block:
            lines.insert(1 if lines else 0, hp_block)
        return PLAYTHROUGH_AREA_MAP_BLOCK.replace("[AREA_MAP]", "\n".join(lines))

    def _format_leg_movement(
        self,
        before_place: Optional[Tuple[int, Tuple[int, int]]],
        after_place: Optional[Tuple[int, Tuple[int, int]]],
        prior_stops: List[Tuple[int, Tuple[int, int]]],
        is_move_action: bool = False,
    ) -> str:
        gmap = self._global_map()
        if gmap is None or before_place is None or after_place is None:
            return ""
        b_seg, b_pos = gmap.resolve(before_place[0], before_place[1])
        a_seg, a_pos = gmap.resolve(after_place[0], after_place[1])
        if b_seg != a_seg:
            from_pos = b_pos
            if gmap.warps:
                _, wa, wpa, wb, wpb = gmap.warps[-1]
                ra, rpa = gmap.resolve(wa, wpa)
                rb, _ = gmap.resolve(wb, wpb)
                if ra == b_seg and rb == a_seg:
                    from_pos = rpa
            return f"[Area coordinate: {from_pos} -> {a_pos} (entered new area)]"
        if b_pos == a_pos and not is_move_action:
            return ""
        dx, dy = a_pos[0] - b_pos[0], a_pos[1] - b_pos[1]
        prior_same = [gmap.resolve(seg, pos)[1] for seg, pos in prior_stops if gmap.resolve(seg, pos)[0] == a_seg]
        revisit = ""
        if a_pos != b_pos and a_pos in prior_same:
            revisit = "; revisited an earlier coordinate from this episode"
        if self._start_place is not None:
            s_seg, s_pos = gmap.resolve(self._start_place[0], self._start_place[1])
            if s_seg == a_seg:
                net_dx, net_dy = a_pos[0] - s_pos[0], a_pos[1] - s_pos[1]
                return (
                    f"[Area coordinate: {b_pos} -> {a_pos} "
                    f"(step delta ({dx:+d}, {dy:+d}); net from episode start {s_pos}: ({net_dx:+d}, {net_dy:+d}){revisit})]"
                )
        return f"[Area coordinate: {b_pos} -> {a_pos} (step delta ({dx:+d}, {dy:+d}){revisit})]"

    def _sync_screen_to_global_map(self, frame, identified, gmap) -> None:
        if (
            gmap is None
            or not getattr(gmap, "current", None)
            or getattr(gmap, "pos", None) is None
            or getattr(gmap, "residual", None) != (0, 0)
            or getattr(gmap, "faded", False)
            or getattr(gmap, "pending", None) is not None
            or int(getattr(gmap, "lost", 0) or 0) > 0
            or (getattr(gmap, "trail", None) and gmap.trail[-1][0] != getattr(gmap, "step", None))
            or gmap._blacks_out(frame, gmap.segment, gmap.pos, (0, 0))
        ):
            return
        try:
            gmap.observe(frame, identified, record_visit=False)
            cur_seg, (px, py) = gmap.resolve(gmap.segment, gmap.pos)
            seg = gmap.segments[cur_seg]
            seg_blocked = gmap.blocked_cells[cur_seg] if cur_seg < len(getattr(gmap, "blocked_cells", ())) else set()
            for (b_seg, b_pos), by_dir in list(self._blocked_moves.items()):
                r_seg, r_pos = gmap.resolve(b_seg, b_pos)
                if r_seg != cur_seg or r_pos != (px, py):
                    continue
                for d_name in list(by_dir):
                    if d_name not in DIRECTIONS:
                        continue
                    dx, dy = DIRECTIONS[d_name]
                    target = (px + dx, py + dy)
                    c = seg.get(target)
                    if c is not None and c.kind == WALKABLE and target not in seg_blocked:
                        by_dir.pop(d_name, None)
                if not by_dir:
                    self._blocked_moves.pop((b_seg, b_pos), None)
        except Exception:  # noqa: BLE001
            pass

    def _perceive(self, frame) -> str:
        self._record_map_stop()
        state = self._effective_state(frame)
        if state != AgentState.FREE_ROAM:
            self._identified = {}
            self._last_perceived_frame = None
            self._last_perceived_step = None
            self._last_perceived_kinds = None
            self._last_perceived_people = None
            self._screen_tiles = describe_state_screen(state)
            return self._screen_tiles
        gmap = self._global_map()
        cur_step = getattr(gmap, "step", None) if gmap is not None else None
        if (
            self._screen_tiles is not None
            and self._identified
            and self._last_perceived_frame is not None
            and cur_step is not None
            and self._last_perceived_step == cur_step
            and (frame is self._last_perceived_frame or np.array_equal(frame, self._last_perceived_frame))
        ):
            return self._screen_tiles
        self._tile_recognizer.record_tiles(frame, self._episode_number)
        if gmap is not None:
            gmap.refresh(self._tile_recognizer._by_hash)
        self._identified = self._tile_recognizer.identify_tiles(frame, global_map=gmap)
        self._sync_screen_to_global_map(frame, self._identified, gmap)
        refresh_npcs = getattr(self._env, "refresh_npcs", None)
        if callable(refresh_npcs):
            refresh_npcs(frame, self._identified, free=True)
        people = self._people_now()
        kinds = cell_kinds(self._identified, getattr(self._env, "ledge_patterns", None),
                           getattr(self._env, "walk_patterns", None), people,
                           getattr(self._env, "left_ledge_patterns", None),
                           self._local_blocked_cells(), global_map=gmap)
        banner_note = (
            "\nNote: The thin 2-tile-tall bordered box at the bottom of the screen is a non-blocking area/location "
            "name popup banner (NOT a dialogue box). The player is already in free roam and can walk normally right "
            "now (the banner disappears automatically as you walk)—do NOT plan a dialogue-clearing subgoal or call "
            "Dialogue() or Free() to dismiss it; proceed directly with MoveTo, MoveOff, or Interact."
            if has_bottom_location_banner(frame) and not has_bottom_dialogue_box(frame)
            else ""
        )
        self._screen_tiles = (verbalize_tiles(self._identified, people, kinds)
                              + "\nWalkable cells on each edge of the screen:\n"
                              + self._describe_edges(kinds, identified=self._identified, people=people)
                              + banner_note)
        self._last_perceived_frame = frame
        self._last_perceived_step = getattr(gmap, "step", None) if gmap is not None else None
        self._last_perceived_kinds = kinds
        self._last_perceived_people = people
        return self._screen_tiles

    def _people_now(self) -> Optional[Dict[Tuple[int, int], str]]:
        if self._screen_people is None:
            return None
        try:
            return self._screen_people()
        except Exception as e:  # noqa: BLE001
            log_warn(f"People on screen could not be named: {type(e).__name__}: {e}", self._parameters)
            return None

    def _log_block(self) -> str:
        if not self.report.narrative:
            return ""
        entries = "\n".join(f"- {entry}" for entry in self.report.narrative)
        return PLAYTHROUGH_LOG_BLOCK.replace("[LOG]", entries)

    def _current_local_kinds(self) -> Optional[Dict[Tuple[int, int], str]]:
        if self._effective_state() == AgentState.FREE_ROAM and self._identified:
            return cell_kinds(
                self._identified,
                getattr(self._env, "ledge_patterns", None),
                getattr(self._env, "walk_patterns", None),
                self._people_now(),
                getattr(self._env, "left_ledge_patterns", None),
                self._local_blocked_cells(),
                global_map=self._global_map(),
            )
        return None

    _NON_MOVEMENT_COORD_SUBGOAL_RE = re.compile(
        r"\b(?:door(?:way)?s?|entrances?|exits?|mats?|stair(?:s|cases?)?|ladders?|elevators?"
        r"|talk(?:s|ed|ing)?|speak(?:s|ing)?|spoke|spoken|chat(?:s|ted|ting)?"
        r"|interact(?:s|ed|ing)?|heal(?:s|ed|ing)?|battl(?:e|es|ed|ing)|fight(?:s|ing)?|fought|challeng(?:e|es|ed|ing)"
        r"|person|people|npcs?|clerks?|nurses?|attendants?|receptionists?|customers?|patrons?|residents?|trainers?|leaders?"
        r"|boys?|girls?|man|men|woman|women|gentleman|lady|dialogue|conversations?)\b",
        re.IGNORECASE,
    )

    def _is_satisfied_room_reveal_subgoal(self, subgoal: str) -> bool:
        if not subgoal or not re.search(r"\b(?:reveal|uncover)\b", subgoal, re.IGNORECASE):
            return False
        if self._NON_MOVEMENT_COORD_SUBGOAL_RE.search(subgoal):
            return False
        if re.search(
            r"\b(?:item|ball|sign|pc|computer|machine|book|shelf|tv|console|menu|potion)\b",
            subgoal,
            re.IGNORECASE,
        ):
            return False
        if self._agent_state() != AgentState.FREE_ROAM or self._is_in_dialogue():
            return False
        gmap = self._global_map()
        place = self._current_map_place()
        if gmap is None or place is None:
            return False
        cur_seg, cur_pos = place
        if gmap.info(cur_seg).kind in ("outdoors", "cave"):
            return False
        if gmap.frontier(cur_seg):
            return False
        seg = gmap.segments[cur_seg] if 0 <= cur_seg < len(gmap.segments) else {}
        walk_cells = [g for g, mc in seg.items() if mc.kind == WALKABLE]
        if walk_cells:
            w_xmin = min(g[0] for g in walk_cells)
            w_xmax = max(g[0] for g in walk_cells)
            w_ymin = min(g[1] for g in walk_cells)
            w_ymax = max(g[1] for g in walk_cells)
            sub_lower = subgoal.lower()
            if re.search(r"\b(?:north(?:ern|east|west)?|up(?:per)?|top|back)\b", sub_lower):
                if not any(w_xmin <= gx <= w_xmax and gy > w_ymax and mc.kind != WALKABLE for (gx, gy), mc in seg.items()):
                    return False
            if re.search(r"\b(?:south(?:ern|east|west)?|down|bottom)\b", sub_lower):
                if not any(w_xmin <= gx <= w_xmax and gy < w_ymin and mc.kind != WALKABLE for (gx, gy), mc in seg.items()):
                    return False
            if re.search(r"\b(?:west(?:ern)?|left)\b", sub_lower):
                if not any(w_ymin <= gy <= w_ymax and gx < w_xmin and mc.kind != WALKABLE for (gx, gy), mc in seg.items()):
                    return False
            if re.search(r"\b(?:east(?:ern)?|right)\b", sub_lower):
                if not any(w_ymin <= gy <= w_ymax and gx > w_xmax and mc.kind != WALKABLE for (gx, gy), mc in seg.items()):
                    return False
        s_pos = (0, 0)
        if self._start_place is not None:
            s_seg, sp = gmap.resolve(self._start_place[0], self._start_place[1])
            if s_seg == cur_seg:
                s_pos = sp
        m_area = re.search(
            r"\barea\s+coordinates?\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)",
            subgoal,
            re.IGNORECASE,
        )
        m_coord = re.search(
            r"\b(?:to|at|reach(?:ed)?|around|toward|towards)\s*(?:area\s+coordinates?\s*)?\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)",
            subgoal,
            re.IGNORECASE,
        )
        cands: List[Tuple[int, int]] = []
        if m_area:
            cands.append((int(m_area.group(1)), int(m_area.group(2))))
        if m_coord:
            tx, ty = int(m_coord.group(1)), int(m_coord.group(2))
            cands.extend([(tx, ty), (s_pos[0] + tx, s_pos[1] + ty), (cur_pos[0] + tx, cur_pos[1] + ty)])
            for p_seg, p_pos in getattr(self, "_leg_stops", ()):
                try:
                    r_seg, r_pos = gmap.resolve(p_seg, p_pos)
                    if r_seg == cur_seg:
                        cands.append((r_pos[0] + tx, r_pos[1] + ty))
                except Exception:  # noqa: BLE001
                    pass
        if cands and not any(c in seg and in_bounds((c[0] - cur_pos[0], c[1] - cur_pos[1])) for c in cands):
            return False
        return True

    def _unreached_explicit_coordinate_subgoal_note(
        self,
        subgoal: str,
        local_kinds: Optional[Dict[Tuple[int, int], str]] = None,
        *,
        subgoal_index: int = 0,
        reached_index: int = 0,
    ) -> Optional[str]:
        if not subgoal or max(0, self._max_steps - self._calls) < 1:
            return None
        if self._agent_state() != AgentState.FREE_ROAM or self._is_in_dialogue():
            return None
        if self._NON_MOVEMENT_COORD_SUBGOAL_RE.search(subgoal):
            return None
        m_area = re.search(
            r"\barea\s+coordinates?\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)",
            subgoal,
            re.IGNORECASE,
        )
        m = m_area or re.search(
            r"\b(?:to|at|reach(?:ed)?)\s*(?:area\s+coordinates?\s*)?\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)",
            subgoal,
            re.IGNORECASE,
        )
        if not m:
            return None
        tx, ty = int(m.group(1)), int(m.group(2))
        gmap = self._global_map()
        place = self._current_map_place()
        if gmap is None or place is None or self._start_place is None:
            return None
        cur_seg, cur_pos = place
        s_seg, s_pos = gmap.resolve(self._start_place[0], self._start_place[1])
        if cur_seg != s_seg:
            return None
        seg = gmap.segments[cur_seg] if 0 <= cur_seg < len(gmap.segments) else {}
        visits = gmap.visits[cur_seg] if 0 <= cur_seg < len(getattr(gmap, "visits", ())) else {}
        rel_target = (s_pos[0] + tx, s_pos[1] + ty)
        abs_target = (tx, ty)
        candidate_targets = {abs_target, rel_target}
        if not m_area:
            for p_seg, p_pos in getattr(self, "_leg_stops", ()):
                try:
                    r_seg, r_pos = gmap.resolve(p_seg, p_pos)
                    if r_seg == cur_seg and r_pos != cur_pos:
                        candidate_targets.add((r_pos[0] + tx, r_pos[1] + ty))
                except Exception:  # noqa: BLE001
                    pass
        later_exits_without_exploring = any(
            re.search(r"\b(?:exit\s+mat|leave\s+the\s+building|exit\s+the\s+(?:building|room)|step\s+out)\b", sg, re.IGNORECASE)
            for sg in self.plan[subgoal_index + 1:]
        )
        unentered_here = [
            d for d in gmap.reachable_door_list(cur_seg)
            if d.get("leads_to") is None
            and not (hasattr(gmap, "is_perimeter_exit_mat_door") and gmap.is_perimeter_exit_mat_door(d, segment=cur_seg))
        ]
        # Check if the coordinate target referenced relative to episode start s_pos is actually BLOCKED (e.g. inside a counter/wall)
        rel_cell = seg.get(rel_target)
        if (
            not m_area
            and s_pos != (0, 0)
            and cur_pos != rel_target
            and rel_cell is not None
            and rel_cell.kind == BLOCKED
        ):
            return (
                f"the subgoal target ({tx}, {ty}) relative to episode start {s_pos} (area coordinate {rel_target}) "
                f"is blocked by an obstacle while the player is at area coordinate {cur_pos}"
            )
        is_frontier_reveal_subgoal = bool(
            not m_area
            and re.search(r"\b(?:explor(?:e|ed|ing)|reveal(?:ed|ing)?|uncover(?:ed|ing)?)\b", subgoal, re.IGNORECASE)
            and re.search(r"\b(?:edges?|frontiers?|borders?|corners?)\b", subgoal, re.IGNORECASE)
        )
        if is_frontier_reveal_subgoal:
            after_at = re.split(r"\b(?:edges?|frontiers?|borders?|corners?)\b", subgoal, maxsplit=1, flags=re.IGNORECASE)[-1]
            extra_pairs = [
                (int(mx.group(1)), int(mx.group(2)))
                for mx in re.finditer(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", after_at)
            ]
            rel_targets = [(s_pos[0] + px, s_pos[1] + py) for px, py in (extra_pairs or [(tx, ty)])]
            for rt in rel_targets:
                candidate_targets.add(rt)
            cur_frontiers = set(gmap.frontier(cur_seg))
            if (
                all(rt in seg and rt not in cur_frontiers for rt in rel_targets)
                and any(
                    cur_pos == rt
                    or visits.get(rt, 0) > 0
                    or (abs(cur_pos[0] - rt[0]) + abs(cur_pos[1] - rt[1]) <= 1)
                    or (
                        in_bounds((rt[0] - cur_pos[0], rt[1] - cur_pos[1]))
                        and not any(
                            abs(fx - rt[0]) + abs(fy - rt[1]) <= 2
                            for fx, fy in cur_frontiers
                        )
                    )
                    for rt in rel_targets
                )
            ):
                reached_any_target = True
            else:
                reached_any_target = any(
                    cur_pos == cand or visits.get(cand, 0) > 0
                    for cand in candidate_targets
                )
        else:
            reached_any_target = any(
                cur_pos == cand or visits.get(cand, 0) > 0
                for cand in candidate_targets
            )
        if not reached_any_target and not self._is_satisfied_room_reveal_subgoal(subgoal):
            return (
                f"the player is at area coordinate {cur_pos} and has not reached the subgoal target ({tx}, {ty})"
            )
        if (
            later_exits_without_exploring
            and unentered_here
            and not any(
                self._NON_MOVEMENT_COORD_SUBGOAL_RE.search(sg)
                for sg in self.plan[subgoal_index + 1:]
            )
        ):
            door_coords = [min(d["cells"], key=lambda g: abs(g[0] - cur_pos[0]) + abs(g[1] - cur_pos[1])) for d in unentered_here]
            door_rels = [(dc[0] - cur_pos[0], dc[1] - cur_pos[1]) for dc in door_coords]
            return (
                f"revealing the room uncovered {len(unentered_here)} unentered interior door(s)/staircase(s) at relative "
                f"{', '.join(str(r) for r in door_rels)} — replan to investigate the room/stairs or talk to people inside rather than immediately exiting"
            )
        return None

    def _unfinished_room_exploration_note(
        self,
        text: str,
        local_kinds: Optional[Dict[Tuple[int, int], str]] = None,
    ) -> Optional[str]:
        if max(0, self._max_steps - self._calls) < 2:
            return None
        if self._agent_state() != AgentState.FREE_ROAM or self._is_in_dialogue():
            return None
        gmap = self._global_map()
        place = self._current_map_place()
        if gmap is None or place is None:
            return None
        cur_seg, _ = place
        is_indoor = (
            gmap.is_indoor_building_segment(cur_seg)
            if hasattr(gmap, "is_indoor_building_segment")
            else (gmap.info(cur_seg).kind == "building")
        )
        if not is_indoor:
            return None
        if self._start_place is not None:
            try:
                s_seg, _ = gmap.resolve(self._start_place[0], self._start_place[1])
                if s_seg != cur_seg:
                    explores_new_area = bool(
                        re.search(
                            r"\b(?:explore|reveal)\s+(?:the\s+)?(?:new\s+|next\s+)?(?:room|interior|inside|building|house|shop|mart|center|gatehouse|hall|chamber|floor|area)\b"
                            r"|\b(?:talk|speak)\s+(?:to|with)\b[^.]*\binside\b",
                            text or "",
                            re.IGNORECASE,
                        )
                    )
                    explore_before_portal = bool(
                        re.search(
                            r"\b(?:explore|reveal)\b[^.]*\b(?:and\s+(?:then\s+)?|,?\s*then\s+)(?:enter|step\s+onto|take|go\s+(?:up|down|into|through))\b",
                            text or "",
                            re.IGNORECASE,
                        )
                    )
                    if not explores_new_area or explore_before_portal:
                        return None
            except Exception:  # noqa: BLE001
                pass
        doors_here = gmap.reachable_door_list(cur_seg)
        unentered_doors = [
            d for d in doors_here
            if d.get("leads_to") is None and d.get("cells")
        ]
        if unentered_doors and not re.search(
            r"\b(?:explore|reveal)\b[^.]*\b(?:corridors?|edges?|sections?)\b",
            text or "",
            re.IGNORECASE,
        ):
            return None
        if not re.search(r"\b(?:explore|reveal)\b", text or "", re.IGNORECASE):
            return None
        if (
            hasattr(gmap, "is_completed_single_door_room")
            and gmap.is_completed_single_door_room(cur_seg)
        ) or (
            not unentered_doors
            and len(doors_here) <= 1
            and hasattr(gmap, "_unexplored_indoor_people_count")
            and gmap._unexplored_indoor_people_count(cur_seg) == 0
            and 0 <= cur_seg < len(gmap.segments)
            and len(gmap.segments[cur_seg]) >= 120
        ):
            return None
        frontier_cells = gmap.frontier()
        if not (1 <= len(frontier_cells) <= 16):
            return None
        targets, _ = frontier_targets(gmap, local_kinds, blocked_moves=self._current_segment_blocked_moves())
        if not targets:
            return None
        nearest = targets[0]
        dist = nearest.get("path_steps") if nearest.get("path_steps") is not None else nearest.get("steps")
        if dist is None or dist > 15:
            return None
        leg_str = f" [next on-screen leg: {nearest['next_leg']}]" if nearest.get("next_leg") else ""
        route_str = f"; mapped route ({nearest['path_steps']} moves): {nearest['path_moves']}{leg_str}" if nearest.get("path_moves") else ""
        return (
            f"{len(frontier_cells)} reachable unexplored edge square(s) still remain in this room "
            f"(nearest at ({nearest['dx']}, {nearest['dy']}), {nearest['steps']} steps {nearest['sector']}{route_str}) "
            f"— walk to reveal the remaining unexplored edge squares before finishing"
        )

    def _unfinished_subgoal_interactable_object_note(
        self,
        subgoal: str,
        local_kinds: Optional[Dict[Tuple[int, int], str]] = None,
        *,
        identified: Optional[Dict[Any, Any]] = None,
        people: Optional[Dict[Tuple[int, int], str]] = None,
    ) -> Optional[str]:
        if not subgoal or max(0, self._max_steps - self._calls) < 1:
            return None
        if self._agent_state() != AgentState.FREE_ROAM or self._is_in_dialogue():
            return None
        m_obj = re.search(
            r"\b(?:inspect(?:ed|ing)?|check(?:ed|ing)?|search(?:ed|ing)?|examin(?:e|ed|ing)|interact(?:ed|ing)?\s+with)\b"
            r"[^.;]*?\b(trash\s+cans?|bins?|bookshelves?|bookshelf|shelves|pc|computers?|machines?|statues?|posters?|clipboards?|notebooks?|journals?|cabinets?|stoves?|sinks?)\b"
            r"|\b(trash\s+cans?|bins?)\b[^.;]*?\b(?:inspect(?:ed|ing)?|check(?:ed|ing)?|search(?:ed|ing)?|examin(?:e|ed|ing))\b",
            subgoal,
            re.IGNORECASE,
        )
        if not m_obj:
            if (
                re.search(
                    r"\b(?:small\s+(?:cuttable\s+)?(?:tree|bush)|cuttable\s+(?:tree|bush)|cut\s+bush|use\s+cut|used\s+cut|clear(?:ed)?\s+the\s+(?:small\s+)?(?:tree|bush)|chop(?:ped)?\s+down)\b",
                    subgoal,
                    re.IGNORECASE,
                )
                and not self._is_move_teaching_subgoal(subgoal)
                and not re.search(
                    r"\bentered\s+the\b",
                    subgoal,
                    re.IGNORECASE,
                )
            ):
                from execution.strategist.pokemon.global_map.text import cuttable_obstacle_info, is_cuttable_obstacle_cell

                gmap_c = self._global_map()
                place_c = self._current_map_place()
                if gmap_c is not None and place_c is not None:
                    cur_seg_c, cur_pos_c = place_c
                    ident_c = identified if identified is not None else (self._identified or {})
                    adj_cuttable = any(
                        is_cuttable_obstacle_cell(gmap_c, cur_seg_c, (cur_pos_c[0] + ox, cur_pos_c[1] + oy))
                        for ox, oy in DIRECTIONS.values()
                    ) or any(
                        isinstance(k, tuple)
                        and len(k) >= 2
                        and abs(k[0]) + abs(k[1]) == 1
                        and getattr(inf, "tag", None) == "interactable object"
                        and re.search(r"\b(?:cuttable|tree|bush|shrub|sapling)\b", str(getattr(inf, "description", "") or ""), re.IGNORECASE)
                        for k, inf in (ident_c or {}).items()
                    )
                    if not adj_cuttable:
                        cut_items_now = cuttable_obstacle_info(
                            gmap_c,
                            local_kinds=local_kinds,
                            blocked_moves=self._current_segment_blocked_moves(),
                            segment=cur_seg_c,
                        )
                        if cut_items_now:
                            cit = cut_items_now[0]
                            ba = cit["best_approach"]
                            leg_h = f" (next action: {ba['next_leg']})" if ba.get("next_leg") else ""
                            return (
                                f"there is no cuttable tree or bush adjacent to the player's current position {cur_pos_c} "
                                f"(adjacent tiles here are non-cuttable obstacles/signs); the actual cuttable tree/bush is "
                                f"at relative ({cit['dx']}, {cit['dy']}) [area {cit['pos']}], with walkable approach tile at "
                                f"relative ({ba['dx']}, {ba['dy']}) [area {ba['cell']}] (face {ba['face_dir']}){leg_h} — "
                                f"walk to ({ba['dx']}, {ba['dy']}) before using CUT"
                            )
            return None
        raw_obj = (m_obj.group(1) or m_obj.group(2) or "").strip().lower()
        gmap = self._global_map()
        place = self._current_map_place()
        if gmap is None or place is None:
            return None
        cur_seg, cur_pos = place
        if not (0 <= cur_seg < len(gmap.segments)):
            return None
        seg_cells = gmap.segments[cur_seg]
        tile_lookup = getattr(gmap, "_tile_lookup", None) or {}
        if "trash" in raw_obj or "bin" in raw_obj:
            kw_re = re.compile(r"\b(?:trash|bin|can)\b", re.IGNORECASE)
            label_noun = "trash can"
        elif "book" in raw_obj or "shelf" in raw_obj or "shelves" in raw_obj:
            kw_re = re.compile(r"\b(?:book|shelf|shelves)\b", re.IGNORECASE)
            label_noun = "bookshelf"
        elif "pc" in raw_obj or "computer" in raw_obj:
            kw_re = re.compile(r"\b(?:pc|computer)\b", re.IGNORECASE)
            label_noun = "PC"
        else:
            stem = re.sub(r"s$", "", raw_obj.split()[-1])
            kw_re = re.compile(r"\b" + re.escape(stem), re.IGNORECASE)
            label_noun = raw_obj
        interacted_here: set = set()
        for p_seg, p_pos in getattr(self, "_interacted_places", ()):
            try:
                r_seg, r_pos = gmap.resolve(p_seg, p_pos)
                if r_seg == cur_seg:
                    interacted_here.add(r_pos)
            except Exception:  # noqa: BLE001
                pass
        npc_reg = getattr(gmap, "_npcs", None) or getattr(self._env, "_npcs", None)
        if npc_reg is not None:
            for sign in (getattr(npc_reg, "signs", None) or {}).values():
                try:
                    r_seg, r_sq = gmap.resolve(sign.segment, sign.square)
                    if r_seg == cur_seg:
                        interacted_here.add(r_sq)
                except Exception:  # noqa: BLE001
                    pass
            for conv in (getattr(npc_reg, "conversations", None) or {}).values():
                try:
                    if getattr(conv, "episode", None) == self._episode_number and getattr(conv, "target", None) is not None:
                        r_seg, r_sq = gmap.resolve(conv.segment, conv.target)
                        if r_seg == cur_seg:
                            interacted_here.add(r_sq)
                except Exception:  # noqa: BLE001
                    pass
        matching_squares: List[Tuple[int, int]] = []
        for pos, mc in seg_cells.items():
            if getattr(mc, "kind", None) == WALKABLE:
                continue
            descs = [
                str(getattr(tile_lookup.get(h), "description", "") or "")
                for h in (getattr(mc, "hashes", None) or ())
                if h is not None
            ]
            if any(kw_re.search(d) for d in descs):
                matching_squares.append(pos)
        ident_map = identified if identified is not None else (self._identified or {})
        for key, info in (ident_map or {}).items():
            if not isinstance(key, tuple) or len(key) < 2:
                continue
            lx, ly = key[0], key[1]
            desc = str(getattr(info, "description", "") or "")
            if kw_re.search(desc):
                abs_p = (cur_pos[0] + lx, cur_pos[1] + ly)
                if abs_p not in matching_squares:
                    matching_squares.append(abs_p)
        if not matching_squares:
            return None
        if any(
            any(abs(ms[0] - ip[0]) + abs(ms[1] - ip[1]) <= 0 for ip in interacted_here)
            for ms in matching_squares
        ):
            return None
        from execution.strategist.pokemon.global_map.routes import _snap, path_in_segment, walked_squares
        from execution.strategist.pokemon.global_map.text import project_route_next_leg

        walked = walked_squares(gmap, cur_seg)
        seg_blocked = self._current_segment_blocked_moves()
        kinds_now = local_kinds if local_kinds is not None else (self._current_local_kinds() or {})
        people_now = people if people is not None else self._people_now()
        best_cand = None
        for ms in sorted(matching_squares, key=lambda p: abs(p[0] - cur_pos[0]) + abs(p[1] - cur_pos[1])):
            rel = (ms[0] - cur_pos[0], ms[1] - cur_pos[1])
            if in_bounds(rel) and kinds_now:
                goals = approach_cells(kinds_now, rel, identified=ident_map, people=people_now)
                if goals:
                    if (0, 0) in goals:
                        best_cand = (0, ms, rel, f"Interact({label_noun} at {rel})")
                        break
                    sp = shortest_path(kinds_now, (0, 0), goals, people=people_now)
                    if sp is not None:
                        cand = (len(sp), ms, rel, f"Interact({label_noun} at {rel})")
                        if best_cand is None or cand[0] < best_cand[0]:
                            best_cand = cand
                        continue
            snapped = _snap(gmap, cur_seg, ms, walked)
            if snapped is not None:
                found = path_in_segment(gmap, cur_seg, cur_pos, snapped, walked, blocked_moves=seg_blocked)
                if found is not None and found[1]:
                    n_leg = project_route_next_leg(gmap, found[1], local_kinds=kinds_now, goal_rel=None)
                    cand = (found[0], ms, rel, n_leg)
                    if best_cand is None or cand[0] < best_cand[0]:
                        best_cand = cand
        if best_cand is None:
            ms = min(matching_squares, key=lambda p: abs(p[0] - cur_pos[0]) + abs(p[1] - cur_pos[1]))
            rel = (ms[0] - cur_pos[0], ms[1] - cur_pos[1])
            return (
                f"the subgoal also requires checking/inspecting the {label_noun} (at relative {rel}, area coordinate {ms}), "
                f"which has not been interacted with yet"
            )
        dist, ms, rel, n_leg = best_cand
        leg_hint = f" (next action: {n_leg})" if n_leg else ""
        return (
            f"the subgoal also requires checking/inspecting the {label_noun} at relative {rel} (area coordinate {ms}), "
            f"which has not been interacted with yet{leg_hint} — interact with the {label_noun} before completing this subgoal"
        )

    def _unfinished_task_clauses_note(
        self,
        local_kinds: Optional[Dict[Tuple[int, int], str]] = None,
    ) -> Optional[str]:
        remaining_calls = max(0, self._max_steps - self._calls)
        if remaining_calls < 2:
            return None
        if self._agent_state() != AgentState.FREE_ROAM or self._is_in_dialogue():
            return None
        gmap = self._global_map()
        place = self._current_map_place()
        if gmap is None or place is None or self._start_place is None:
            return None
        cur_seg, cur_pos = place
        s_seg, s_pos = gmap.resolve(self._start_place[0], self._start_place[1])
        if cur_seg != s_seg or self._has_visited_other_segment(s_seg, gmap=gmap):
            return None
        task_text = self._task or ""
        from execution.strategist.pokemon.global_map.routes import _snap, path_in_segment, walked_squares

        walked = walked_squares(gmap, cur_seg)
        seg_blocked = self._current_segment_blocked_moves()
        kinds_now = local_kinds if local_kinds is not None else (self._current_local_kinds() or {})
        people_now = self._people_now()
        interacted_here: set = set()
        for p_seg, p_pos in getattr(self, "_interacted_places", ()):
            try:
                r_seg, r_pos = gmap.resolve(p_seg, p_pos)
                if r_seg == cur_seg:
                    interacted_here.add(r_pos)
            except Exception:  # noqa: BLE001
                pass

        # 1. If the task asks to talk to or battle people found inside, check if any untalked-to NPC in this area was skipped.
        if re.search(
            r"\b(?:talk(?:s|ed|ing)?|speak(?:s|ing)?|spoke|battl(?:e|es|ed|ing)|interact(?:s|ed|ing)?)\b[^.]*\b(?:person|people|anyone|occupants?|trainers?|chefs?|clerks?|residents?)\b",
            task_text,
            re.IGNORECASE,
        ):
            npc_reg = getattr(gmap, "_npcs", None) or getattr(self._env, "_npcs", None)
            if npc_reg is not None and hasattr(npc_reg, "map_people"):
                try:
                    marks = list(npc_reg.map_people(gmap, cur_seg))
                except Exception:  # noqa: BLE001
                    marks = []
                talked_squares = {m.square for m in marks if getattr(m, "talked", "no") != "no"} | interacted_here
                for tm in marks:
                    if getattr(tm, "talked", "no") != "no":
                        for esq in (getattr(tm, "earlier", None) or ()):
                            talked_squares.add(esq)
                is_indoor = (
                    gmap.is_indoor_building_segment(cur_seg)
                    if hasattr(gmap, "is_indoor_building_segment")
                    else (gmap.info(cur_seg).kind == "building")
                )
                cap_reached = (
                    is_indoor
                    and len(talked_squares) >= 3
                    and len(gmap.reachable_door_list(cur_seg)) <= 1
                    and "gym" not in (gmap.info(cur_seg).name or "").lower()
                )
                if not cap_reached:
                    for m in marks:
                        if getattr(m, "talked", "no") != "no":
                            continue
                        sq = m.square
                        if any(abs(sq[0] - ts[0]) + abs(sq[1] - ts[1]) <= 1 for ts in talked_squares):
                            continue
                        rel_npc = (sq[0] - cur_pos[0], sq[1] - cur_pos[1])
                        snapped = _snap(gmap, cur_seg, sq, walked)
                        if snapped is not None:
                            found = path_in_segment(gmap, cur_seg, cur_pos, snapped, walked, blocked_moves=seg_blocked)
                            if found is not None and found[0] <= 15:
                                return (
                                    f"the task requires talking to or battling people found in this area, and an untalked-to person "
                                    f"is still present at relative {rel_npc} (area coordinate {sq}) — talk to or battle them before finishing"
                                )

        # 2. If the task asks to inspect/check a specific object (e.g. trash can) or collect items, check if an uninspected target remains.
        obj_note = self._unfinished_subgoal_interactable_object_note(
            task_text, kinds_now, identified=self._identified, people=people_now
        )
        if obj_note is not None:
            return obj_note

        # 3. If the task asks to enter an unentered staircase or doorway in this area, check if an unentered door/staircase is already discovered and reachable.
        if re.search(
            r"\b(?:enter|take|step\s+onto|go\s+(?:up|down|into|through)|descend|ascend|climb)\b[^.]*\b(?:stair(?:s|case)?|door(?:way)?|ladder|exit)\b",
            task_text,
            re.IGNORECASE,
        ):
            unentered_doors = [
                d for d in gmap.reachable_door_list(cur_seg)
                if d.get("leads_to") is None
                and d.get("cells")
                and (
                    not (hasattr(gmap, "is_perimeter_exit_mat_door") and gmap.is_perimeter_exit_mat_door(d, segment=cur_seg))
                    or self._is_returning_exit_subgoal(task_text)
                )
            ]
            for d in unentered_doors:
                goal_cell = min(d["cells"], key=lambda g: abs(g[0] - cur_pos[0]) + abs(g[1] - cur_pos[1]))
                rel_d = (goal_cell[0] - cur_pos[0], goal_cell[1] - cur_pos[1])
                snapped = _snap(gmap, cur_seg, goal_cell, walked)
                if snapped is not None:
                    found = path_in_segment(gmap, cur_seg, cur_pos, snapped, walked, blocked_moves=seg_blocked)
                    if found is not None and found[0] <= 20:
                        return (
                            f"the task requires entering an unentered staircase or doorway in this area, and an unentered doorway/staircase "
                            f"is reachable at relative {rel_d} (area coordinate {goal_cell}) — enter it before finishing"
                        )
        return None

    def _fill_prompt(
        self,
        prompt: str,
        local_kinds_override: Optional[Dict[Tuple[int, int], str]] = None,
    ) -> str:
        if self._screen_tiles is None:
            log_error("Supervisor prompt built before the screen was perceived.", self._parameters)
        guidance_block = PLAYTHROUGH_GUIDANCE_BLOCK.replace("[GUIDANCE]", self._guidance) if self._guidance else ""
        plan = "\n".join(f"{n + 1}. {subgoal}" for n, subgoal in enumerate(self.plan))
        raw_state = self._effective_state()
        state = raw_state.name.lower().replace("_", " ")
        local_kinds = local_kinds_override if local_kinds_override is not None else self._current_local_kinds()
        return (prompt.replace("[GAME]", self._game)
                .replace("[TASK]", self._task)
                .replace("[GUIDANCE_BLOCK]", guidance_block)
                .replace("[LOG_BLOCK]", self._log_block())
                .replace("[SCREEN_TILES]", self._screen_tiles)
                .replace("[AREA_MAP_BLOCK]", self._area_map_block(local_kinds))
                .replace("[AGENT_STATE]", state)
                .replace("[PRIMITIVES]", PRIMITIVES)
                .replace("[PLAN]", plan))

    def call_executor(self, tag: str, task: str, *, hint: Optional[str] = None,
                      allow_self_termination: bool = False,
                      max_steps: Optional[int] = None, counted: bool = True,
                      **executor_kwargs: Any) -> Any:
        if tag not in self.EXECUTORS:
            log_error(f"Unknown executor tag {tag!r}. Options: {list(self.EXECUTORS)}",
                      self._parameters)
        run_kwargs = dict(self._executor_kwargs)
        if tag in ("combat", "menu", "interaction", "dialogue", "free"):
            run_kwargs.setdefault("party_state", self.party_state)
        if tag in ("interaction", "dialogue", "menu", "free", "on_screen_move", "off_screen_move"):
            run_kwargs.setdefault("episode_task", self._task)
            run_kwargs.setdefault("guidance", self._guidance)
            run_kwargs.setdefault("subgoal", getattr(self, "_active_subgoal", None))
        run_kwargs.update(executor_kwargs)
        run_kwargs["hint"] = hint
        run_kwargs["allow_self_termination"] = allow_self_termination
        self._sync_dialogue_failure_state()
        frame_before = self._current_frame()
        was_in_dialogue = self._is_in_overworld_modal(frame_before)
        step_before = self._current_step_count()
        self._current_tag = tag
        self._total_calls += 1
        if counted:
            self._calls += 1
        try:
            executor = self.EXECUTORS[tag](
                env=self._env,
                task=task,
                game=self._game,
                max_steps=EXECUTOR_STEPS[tag] if max_steps is None else max_steps,
                parameters=self._parameters,
                **run_kwargs,
            )
            self.last_executor = executor
            self.report.event_log.append(executor.report)
            hook = getattr(self, "_on_event_logged", None)
            if callable(hook):
                hook()
            result = self.process_executor_return(executor.report)
            step_after = self._current_step_count()
            frame_after = self._current_frame()
            self._record_dialogue_executor_outcome(
                tag,
                executor,
                result,
                was_in_dialogue,
                step_before,
                step_after,
                frame_before=frame_before,
                frame_after=frame_after,
            )
            return result
        finally:
            self._current_tag = None

    def process_executor_return(self, report: ExecutorReport) -> Any:
        for step_rec in getattr(report, "steps", None) or ():
            for fr in (getattr(step_rec, "frame_before", None), getattr(step_rec, "frame_after", None)):
                if fr is not None:
                    self._scan_frame_for_party_move_status(fr)
        processors = {
            "interaction": self._process_interaction,
            "on_screen_move": self._process_on_screen_move,
            "off_screen_move": self._process_off_screen_move,
            "combat": self._process_combat,
            "menu": self._process_menu,
            "dialogue": self._process_dialogue,
            "free": self._process_free,
        }
        if self._current_tag not in processors:
            log_error(f"process_executor_return called with no processor for tag "
                      f"{self._current_tag!r}", self._parameters)
        return processors[self._current_tag](report)

    def _result(self, tag: str, report: ExecutorReport, succeeded: bool, **extra) -> Dict[str, Any]:
        return {
            "tag": tag,
            "report": report,
            "succeeded": succeeded,
            "code": report.outcome,
            "reason": report.termination_reason,
            "notes": report.notes,
            **extra,
        }

    def _update_party_from_dialogue_text(self, notes: Optional[str]) -> None:
        self.party_state.update_from_dialogue_notes(notes, episode_number=self._episode_number)

    def _process_interaction(self, report: ExecutorReport) -> Dict[str, Any]:
        succeeded = report.outcome in (0, 1, 2)
        if succeeded:
            self._update_party_from_dialogue_text(report.notes)
        return self._result("interaction", report, succeeded,
                            dialogue=report.notes if succeeded else None)

    def _process_on_screen_move(self, report: ExecutorReport) -> Dict[str, Any]:
        return self._result("on_screen_move", report, report.outcome == MOVE_OK,
                            location_failed=report.outcome in LOCATION_FAIL_CODES,
                            ambiguous=report.outcome == MOVE_TARGET_AMBIGUOUS)

    def _process_off_screen_move(self, report: ExecutorReport) -> Dict[str, Any]:
        return self._result("off_screen_move", report, report.outcome == MOVE_OK,
                            location_failed=report.outcome in LOCATION_FAIL_CODES,
                            ambiguous=report.outcome == MOVE_TARGET_AMBIGUOUS)

    def _update_party_hp_from_combat(self, report: ExecutorReport) -> None:
        self.party_state.update_from_combat_report(
            report,
            executor=self.last_executor,
            episode_number=self._episode_number,
        )
        ex = self.last_executor
        term_reason = getattr(report, "termination_reason", None)
        if ex is not None and term_reason not in ("battle_ended", "left_battle_to_dialogue", "battle_lost"):
            self._ongoing_combat_state = {
                "initial_opponent_name": getattr(ex, "_current_opponent_name", None),
                "initial_opponent_level": getattr(ex, "_current_opponent_level", None),
                "initial_resisted_moves_for_opponent": dict(getattr(ex, "_resisted_moves_for_opponent", None) or {}),
                "initial_immune_moves_for_opponent": dict(getattr(ex, "_immune_moves_for_opponent", None) or {}),
                "initial_inferred_opponent_types": set(getattr(ex, "_inferred_opponent_types", None) or ()),
                "initial_species_resisted_moves": {
                    k: set(v) for k, v in (getattr(ex, "_species_resisted_moves", None) or {}).items()
                },
                "initial_species_immune_moves": {
                    k: set(v) for k, v in (getattr(ex, "_species_immune_moves", None) or {}).items()
                },
                "initial_species_inferred_types": {
                    k: set(v) for k, v in (getattr(ex, "_species_inferred_types", None) or {}).items()
                },
                "initial_consecutive_fury_cutter_hits": int(getattr(ex, "_consecutive_fury_cutter_hits", 0) or 0),
                "initial_lead_player_pokemon_name": getattr(ex, "_lead_player_pokemon_name", None),
                "initial_active_player_pokemon_name": getattr(ex, "_active_player_pokemon_name", None),
                "initial_opponent_escalating_move": getattr(ex, "_opponent_escalating_move", None),
                "initial_opponent_accuracy_lowered": int(getattr(ex, "_opponent_accuracy_lowered", 0) or 0),
                "initial_opponent_defense_boosted": int(getattr(ex, "_opponent_defense_boosted", 0) or 0),
                "initial_opponent_non_damaging_defense_moves": int(
                    getattr(ex, "_opponent_non_damaging_defense_moves", 0) or 0
                ),
                "initial_opponent_used_super_effective": bool(
                    getattr(ex, "_opponent_used_super_effective", False)
                ),
                "initial_used_bide_against_opponent": int(getattr(ex, "_used_bide_against_opponent", 0) or 0),
                "initial_bide_failed_against_opponent": bool(
                    getattr(ex, "_bide_failed_against_opponent", False)
                ),
                "initial_last_opponent_damage": getattr(ex, "_last_opponent_damage", None),
                "initial_max_opponent_damage": int(getattr(ex, "_max_opponent_damage", 0) or 0),
                "initial_max_player_attack_bar_damage": int(getattr(ex, "_max_player_attack_bar_damage", 0) or 0),
                "initial_heal_turns_against_opponent": int(getattr(ex, "_heal_turns_against_opponent", 0) or 0),
                "initial_consecutive_heal_turns": int(getattr(ex, "_consecutive_heal_turns", 0) or 0),
                "initial_last_heal_amount": getattr(ex, "_last_heal_amount", None),
                "initial_last_turn_was_net_negative_heal": bool(
                    getattr(ex, "_last_turn_was_net_negative_heal", False)
                ),
                "initial_player_cursed": bool(getattr(ex, "_player_cursed", False)),
                "initial_lead_player_fainted": bool(getattr(ex, "_lead_player_fainted", False)),
                "initial_lead_player_revived_on_bench": bool(
                    getattr(ex, "_lead_player_revived_on_bench", False)
                ),
                "initial_lead_player_hp": getattr(ex, "_lead_player_hp", None),
                "initial_cannot_escape_battle": bool(getattr(ex, "_cannot_escape_battle", False)),
                "initial_lead_move_names": dict(getattr(ex, "_lead_move_names", None) or {}),
                "initial_lead_move_types": dict(getattr(ex, "_lead_move_types", None) or {}),
                "initial_move_names": dict(getattr(ex, "_move_names", None) or {}),
                "initial_move_types": dict(getattr(ex, "_move_types", None) or {}),
                "initial_move_pp": dict(getattr(ex, "_move_pp", None) or {}),
            }
        else:
            self._ongoing_combat_state = None

    def _update_party_hp_from_menu(self, report: ExecutorReport) -> None:
        self.party_state.update_from_menu_report(
            report,
            episode_number=self._episode_number,
        )

    def _party_hp_block(self) -> str:
        fully_healed = (
            self.party_state.fought_since_heal <= 0
            and (self._last_seen_battle_hp is None or self._last_seen_battle_hp[0] >= self._last_seen_battle_hp[1])
            and not self._active_pokemon_status
            and not self._zero_pp_moves
        )
        if (
            not fully_healed
            and self._last_seen_battle_hp is None
            and not self._healing_bag_empty
            and not self._active_pokemon_status
            and not self._zero_pp_moves
            and not self._known_bag_items
            and not self._learned_moves
            and not getattr(self.party_state, "active_move_names", None)
        ):
            return ""
        lines: List[str] = []
        if fully_healed:
            last_heal_ep = self.party_state.last_heal_episode
            heal_ref = f" in episode {last_heal_ep}" if last_heal_ep is not None else ""
            lines.append(
                f"Party health status: Fully healed (0 battles fought since last heal{heal_ref} — "
                f"party is at full HP and PP; do NOT interact with a Pokemon Center nurse to heal again unless "
                f"Your task explicitly asks to heal at the counter)."
            )
        status_note = ""
        if self._active_pokemon_status:
            if self._status_heal_bag_empty:
                status_note = (
                    f" [status: {self._active_pokemon_status} — bag was already checked and has NO status-curing item "
                    f"for {self._active_pokemon_status}; do NOT ask for a status-healing item in the menu]"
                )
            else:
                status_note = (
                    f" [status: {self._active_pokemon_status} — cure {self._active_pokemon_status} with a status-healing item "
                    f"from the ITEM/PACK menu before trainer battles]"
                )
        if self._last_seen_battle_hp is not None:
            cur_hp, max_hp = self._last_seen_battle_hp
            low = cur_hp * 2 <= max_hp
            bag_note = (
                " (healing bag was already checked and has NO usable healing items — "
                "do NOT open the ITEM menu or instruct the player to use a Potion, even if task guidance mentions Potions)"
                if self._healing_bag_empty else ""
            )
            if low and not self._healing_bag_empty:
                cure_clause = (
                    f" and a status-healing item to cure {self._active_pokemon_status}"
                    if (self._active_pokemon_status and not self._status_heal_bag_empty)
                    else ""
                )
                lines.append(
                    f"Active Pokemon last seen battle HP: {cur_hp}/{max_hp} HP{status_note} (LOW — at or below 50% max HP; "
                    f"before walking further along a route/cave or talking to a trainer, use Menu(open the ITEM menu "
                    f"and use a Potion{cure_clause} to heal your active Pokemon, then close the menu) first)."
                )
            elif low and self._healing_bag_empty:
                lines.append(
                    f"Active Pokemon last seen battle HP: {cur_hp}/{max_hp} HP{status_note} (LOW — at or below 50% max HP){bag_note}."
                )
            else:
                lines.append(f"Active Pokemon last seen battle HP: {cur_hp}/{max_hp} HP{status_note}{bag_note}.")
        else:
            if self._active_pokemon_status:
                lines.append(f"Active Pokemon status: {self._active_pokemon_status}{status_note}.")
            if self._healing_bag_empty:
                lines.append(
                    "Bag healing item status: No usable healing items in bag (checked earlier — "
                    "do NOT open the ITEM menu or instruct the player to use a Potion)."
                )
        if self._zero_pp_moves:
            lines.append(
                f"Active Pokemon moves at 0 PP (cannot be used until healed at a Pokemon Center): "
                f"{', '.join(self._zero_pp_moves)}."
            )
        if self._known_bag_items:
            complete_note = " (all bag slots checked)" if self._known_bag_complete else ""
            lines.append(f"Bag items currently known: {', '.join(self._known_bag_items)}{complete_note}.")
        active_moves_str = self.party_state.format_active_moves()
        if active_moves_str:
            lines.append(f"Active Pokemon current battle moves: {active_moves_str}.")
        if self._learned_moves:
            formatted_moves = self.party_state.format_learned_moves()
            lines.append(
                f"Party moves learned / confirmed known: {', '.join(formatted_moves)} "
                f"(already learned — do NOT open the Pack or ITEM menu to teach {', '.join(self._learned_moves)} again)."
            )
        return "\n".join(lines)

    def _process_combat(self, report: ExecutorReport) -> Dict[str, Any]:
        self._update_party_hp_from_combat(report)
        return self._result("combat", report, report.outcome in (BATTLE_ENDED, BATTLE_LEFT_TO_DIALOGUE),
                            dialogue=report.notes,
                            left_battle=report.outcome in (BATTLE_LEFT_TO_DIALOGUE, BATTLE_LEFT_TO_MENU))

    def _process_menu(self, report: ExecutorReport) -> Dict[str, Any]:
        self._update_party_hp_from_menu(report)
        succeeded = (report.outcome in (MENU_OK, MENU_LEFT_TO_DIALOGUE, MENU_LEFT_TO_BATTLE)
                     and bool(report.steps))
        return self._result("menu", report,
                            succeeded,
                            dialogue=report.notes,
                            left_menu=report.outcome in (MENU_LEFT_TO_DIALOGUE, MENU_LEFT_TO_BATTLE))

    def _process_dialogue(self, report: ExecutorReport) -> Dict[str, Any]:
        self._update_party_from_dialogue_text(report.notes)
        return self._result("dialogue", report,
                            report.outcome in (DIALOGUE_CLEARED, DIALOGUE_LEFT_TO_MENU, DIALOGUE_LEFT_TO_BATTLE),
                            dialogue=report.notes,
                            left_dialogue=report.outcome in (DIALOGUE_LEFT_TO_MENU, DIALOGUE_LEFT_TO_BATTLE))

    def _process_free(self, report: ExecutorReport) -> Dict[str, Any]:
        dialogue = getattr(self.last_executor, "dialogue_text", None) or None
        if dialogue:
            self._update_party_from_dialogue_text(dialogue)
        return self._result("free", report,
                            report.outcome == FREE_OK and bool(report.steps),
                            dialogue=dialogue)

    def _plan_subgoals(self, frame) -> List[str]:
        output = self._vlm_call("plan", texts=self._fill_prompt(PLAYTHROUGH_PLAN_PROMPT), images=[frame])
        subgoals = [line.strip() for line in parse_list(output, "Subgoals") if line.strip()]
        if not subgoals:
            log_warn(f"Could not parse a plan from: {output!r}", self._parameters)
        return subgoals

    MAX_DECISION_RETRY_CHARS = 1500

    def _best_open_edge_target(
        self,
        direction: str,
        local_kinds: Dict[Tuple[int, int], str],
    ) -> Optional[Tuple[int, int]]:
        cells = edge_cells(local_kinds, direction)
        if not cells:
            return None
        runs = edge_runs(cells, direction)
        open_cells = [c for r in runs if self._run_pocket_bounds(direction, r) is None for c in r]
        if not open_cells:
            return None
        gmap = self._global_map()
        people = self._people_now()
        warps = warp_cells(identified=self._identified, global_map=gmap)
        open_lane_cells = filter_open_lane_edge_cells(
            open_cells, direction, local_kinds, gmap, identified=self._identified, people=people
        )
        candidates = open_lane_cells or open_cells
        grass = tall_grass_cells(identified=self._identified, global_map=gmap)
        path = shortest_path(
            local_kinds, (0, 0), candidates, avoid_cells=warps, people=people, grass_cells=grass
        )
        return path[-1][2] if path else candidates[0]

    def _coerce_free_navigation_decision(
        self,
        argument: Optional[str],
        frame,
    ) -> Optional[Tuple[str, str]]:
        if not argument:
            return None
        if not self._is_plain_overworld_frame(frame):
            return None
        instruction, termination = split_free_argument(argument)
        if re.search(
            r"\b(?:start|menu|dialogue|text|cutscene|wait|evolve|evolution)\b"
            r"|(?:\b(?:press|pressing|hit|push|tap|hold)\s+(?:the\s+)?b\b|\bb\s+button\b)",
            instruction,
            re.IGNORECASE,
        ):
            return None
        wants_interact = bool(
            re.search(
                r"\b(?:talk|speak|interact)\b"
                r"|(?:\b(?:press|pressing|hit|push|tap|hold|then|and)\s+(?:the\s+)?a\b|\ba\s+button\b)",
                instruction,
                re.IGNORECASE,
            )
        )
        if re.search(
            r"\b(?:up\s+and\s+down|down\s+and\s+up|left\s+and\s+right|right\s+and\s+left|back\s+and\s+forth|tall\s+grass|grind|level\s+up)\b",
            instruction,
            re.IGNORECASE,
        ):
            return None
        if termination and re.search(r"\bwild\s+pokemon\b", termination, re.IGNORECASE) and not re.search(
            r"\b(?:or|walked|reached|passed|past|cleared|entered|exited|chamber|corridor|passage|pillar|wall)\b",
            termination,
            re.IGNORECASE,
        ):
            return None
        local_kinds = self._current_local_kinds()
        if not local_kinds:
            return None
        if boundary_exit_direction(
            local_kinds, self._identified, (0, 0), global_map=self._global_map()
        ) is not None:
            return None
        legs = parse_free_directional_legs(instruction)
        if not legs:
            return None
        if len(legs) == 1 and legs[0][1] <= 2 and is_boundary_exit_direction(local_kinds, (0, 0), legs[0][0]):
            return None
        if len(legs) < 2 and legs[0][1] < 4:
            return None
        gmap = self._global_map()
        people = self._people_now()
        warps = warp_cells(identified=self._identified, global_map=gmap)
        if wants_interact:
            explicit_coords = [c for c in parse_all_cells(instruction) if in_bounds(c) and c != (0, 0)]
            if len(explicit_coords) == 1:
                tc = explicit_coords[0]
                goals = approach_cells(local_kinds, tc, identified=self._identified, people=people)
                if goals and shortest_path(local_kinds, (0, 0), goals, avoid_cells=warps) is not None:
                    return "Interact", f"person at {tc}"
            cur_i = (0, 0)
            for d_leg, n_leg in legs:
                dx_l, dy_l = DIRECTIONS[d_leg]
                for _ in range(n_leg):
                    nxt = (cur_i[0] + dx_l, cur_i[1] + dy_l)
                    if in_bounds(nxt) and local_kinds.get(nxt) == WALKABLE and nxt not in warps:
                        cur_i = nxt
                    else:
                        break
            if cur_i != (0, 0) and legs:
                last_dx, last_dy = DIRECTIONS[legs[-1][0]]
                cand_target = (cur_i[0] + last_dx, cur_i[1] + last_dy)
                if in_bounds(cand_target) and cand_target != (0, 0) and local_kinds.get(cand_target) == BLOCKED:
                    goals = approach_cells(local_kinds, cand_target, identified=self._identified, people=people)
                    if goals and shortest_path(local_kinds, (0, 0), goals, avoid_cells=warps) is not None:
                        return "Interact", f"person at {cand_target}"
            return None
        if len(legs) >= 2:
            cur = (0, 0)
            prefix_ok = True
            first_leg_reached_edge = False
            for leg_idx, (d_leg, n_leg) in enumerate(legs[:-1]):
                dx_l, dy_l = DIRECTIONS[d_leg]
                for _ in range(n_leg):
                    if leg_idx == 0 and is_on_edge(cur, d_leg):
                        first_leg_reached_edge = True
                    nxt = (cur[0] + dx_l, cur[1] + dy_l)
                    if not in_bounds(nxt) or local_kinds.get(nxt) != WALKABLE or nxt in warps:
                        prefix_ok = False
                        break
                    cur = nxt
                    if leg_idx == 0 and is_on_edge(cur, d_leg):
                        first_leg_reached_edge = True
                if not prefix_ok:
                    break
            if prefix_ok:
                dir_last, n_last = legs[-1]
                dx_last, dy_last = DIRECTIONS[dir_last]
                exact_end = cur
                exact_ok = True
                for _ in range(n_last):
                    nxt = (exact_end[0] + dx_last, exact_end[1] + dy_last)
                    if not in_bounds(nxt) or local_kinds.get(nxt) != WALKABLE or nxt in warps:
                        exact_ok = False
                        break
                    exact_end = nxt
                probe = cur
                reached_edge_cell = None
                for _ in range(max(n_last, 10)):
                    if is_on_edge(probe, dir_last):
                        reached_edge_cell = probe
                        break
                    nxt = (probe[0] + dx_last, probe[1] + dy_last)
                    if not in_bounds(nxt) or local_kinds.get(nxt) != WALKABLE or nxt in warps:
                        break
                    probe = nxt
                    if is_on_edge(probe, dir_last):
                        reached_edge_cell = probe
                        break
                if reached_edge_cell is not None and reached_edge_cell in edge_cells(local_kinds, dir_last):
                    return "MoveOff", f"{dir_last} via {reached_edge_cell}"
                if exact_ok and exact_end != (0, 0):
                    if shortest_path(local_kinds, (0, 0), [exact_end], avoid_cells=warps, people=people) is not None:
                        return "MoveTo", f"{exact_end}"
            if prefix_ok or first_leg_reached_edge:
                d_first = legs[0][0]
                target = self._best_open_edge_target(d_first, local_kinds)
                if target is not None:
                    return "MoveOff", f"{d_first} via {target}"
        elif len(legs) == 1 and legs[0][1] >= 4:
            target = self._best_open_edge_target(legs[0][0], local_kinds)
            if target is not None:
                return "MoveOff", f"{legs[0][0]} via {target}"
        return None

    def _coerce_moveto_navigation_decision(
        self,
        argument: Optional[str],
        subgoal: str,
        frame,
    ) -> Optional[Tuple[str, str]]:
        if not argument or not subgoal:
            return None
        if not self._is_plain_overworld_frame(frame):
            return None
        coords = parse_all_cells(argument)
        if len(coords) != 1:
            return None
        target = coords[0]
        if target == (0, 0) or not in_bounds(target):
            return None
        if re.search(
            r"\b(?:door(?:way)?|stair(?:s|case)?|ladder|entrance|exit|elevator|sign(?:post)?|person|npc|trainer|leader|clerk|nurse|guide|item|ball|statue|trash|bin|book|shelf|pc|computer)\b",
            argument,
            re.IGNORECASE,
        ):
            return None
        local_kinds = self._current_local_kinds()
        if not local_kinds:
            return None
        legs = parse_free_directional_legs(subgoal, counted_only=True)
        if not legs:
            return None
        cur = (0, 0)
        hits_blocked_on_trace = False
        warps = warp_cells(identified=self._identified, global_map=self._global_map())
        for d_leg, n_leg in legs:
            dx_l, dy_l = DIRECTIONS[d_leg]
            for _ in range(n_leg):
                nxt = (cur[0] + dx_l, cur[1] + dy_l)
                if not in_bounds(nxt) or local_kinds.get(nxt) != WALKABLE or nxt in warps:
                    hits_blocked_on_trace = True
                cur = nxt
        if cur != target:
            return None
        if not hits_blocked_on_trace and local_kinds.get(target) == WALKABLE:
            return None
        steps_str = ", ".join(f"{d} {n}" for d, n in legs)
        clean_sg = subgoal.strip().rstrip(".")
        return "Free", f"walk the exact step sequence {steps_str}; stop when: {clean_sg}"

    def _pending_invited_table_object_target(
        self,
        subgoal: str,
        attempts: List[str],
        frame,
    ) -> Optional[Tuple[Tuple[int, int], str]]:
        if not subgoal or not self._is_plain_overworld_frame(frame):
            return None
        if not re.search(
            r"\b(?:talk(?:ed|ing)?|speak(?:ing)?|spoke|people|person|npcs?|dialogue|inside|choose|pick|pok[eé]\s*ball)\b",
            f"{subgoal} {self._task or ''}",
            re.IGNORECASE,
        ):
            return None
        recent_log = "\n".join(list(self.report.narrative[-4:]) + list(attempts[-4:]))
        if not re.search(
            r"\b(?:invited\s+the\s+player\s+to\s+(?:pick|choose|take)|pick\s+(?:a|one\s+of\s+the)\s+(?:starter\s+|three\s+)?(?:pok[eé]mon|pok[eé]\s*balls?)|choose\s+(?:a|one\s+of\s+the)\s+(?:starter\s+|three\s+)?(?:pok[eé]mon|pok[eé]\s*balls?)|go\s+on[.,!]?\s+pick\s+one|contained\s+in\s+these\s+balls|wait!\s+where\s+are\s+you\s+going)\b",
            recent_log,
            re.IGNORECASE,
        ):
            return None
        if re.search(
            r"\b(?:received\s+[a-z0-9]|chose\s+the\s+.*\bpok[eé]\s*ball\s+on\s+the\s+table|obtained\s+[a-z0-9]+\s+from)\b",
            recent_log,
            re.IGNORECASE,
        ):
            return None
        local_kinds = self._current_local_kinds() or {}
        ident_map = self._identified or {}
        people_now = self._people_now() or {}
        gmap = self._global_map()
        place = self._current_map_place()
        interacted_here: set = set()
        if gmap is not None and place is not None:
            cur_seg, cur_pos = place
            for p_seg, p_pos in getattr(self, "_interacted_places", ()):
                try:
                    r_seg, r_pos = gmap.resolve(p_seg, p_pos)
                    if r_seg == cur_seg:
                        interacted_here.add(r_pos)
                except Exception:  # noqa: BLE001
                    pass
            npc_reg = getattr(gmap, "_npcs", None) or getattr(self._env, "_npcs", None)
            if npc_reg is not None:
                for sign in (getattr(npc_reg, "signs", None) or {}).values():
                    try:
                        r_seg, r_sq = gmap.resolve(sign.segment, sign.square)
                        if r_seg == cur_seg:
                            interacted_here.add(r_sq)
                    except Exception:  # noqa: BLE001
                        pass
        else:
            cur_pos = None
        table_ball_cells: set = set()
        for key, info in ident_map.items():
            if not isinstance(key, tuple) or len(key) < 2:
                continue
            cell = (key[0], key[1])
            if cell == (0, 0) or not in_bounds(cell):
                continue
            tag = getattr(info, "tag", None)
            desc = str(getattr(info, "description", "") or "")
            if tag in ("interactable object", "item") and re.search(
                r"\b(?:poke\s*ball\s+on\s+the\s+(?:lab\s+)?table|ball\s+on\s+the\s+table|fossil\s+on\s+a\s+table)\b",
                desc,
                re.IGNORECASE,
            ):
                if cur_pos is not None and (cur_pos[0] + cell[0], cur_pos[1] + cell[1]) in interacted_here:
                    continue
                table_ball_cells.add(cell)
        if not table_ball_cells:
            return None
        candidates: List[Tuple[int, int, Tuple[int, int]]] = []
        for cell in sorted(table_ball_cells):
            goals = approach_cells(local_kinds, cell, identified=ident_map, people=people_now)
            if not goals:
                continue
            if (0, 0) in goals:
                candidates.append((0, cell[0], cell))
            else:
                sp = shortest_path(local_kinds, (0, 0), goals, people=people_now)
                if sp is not None:
                    candidates.append((len(sp), cell[0], cell))
        if not candidates:
            return None
        candidates.sort()
        _, _, best_cell = candidates[0]
        return best_cell, f"Poke Ball on the table at {best_cell}"

    def _decide(self, subgoal: str, attempts: List[str], frame) -> Tuple[Optional[Tuple[str, Optional[str]]], str]:
        attempts_block = ""
        effective_attempts = list(attempts)
        if self._is_in_dialogue(frame) and self._dialogue_executor_failed and not self._free_in_dialogue_failed:
            snippet = f" (\"{self._last_failed_dialogue_text[:120]}\")" if self._last_failed_dialogue_text else ""
            warn_note = (
                f"Dialogue() already ran out of steps without closing the currently open dialogue box{snippet} — "
                f"do NOT choose Dialogue() again; choose Free(press b and a alternately to close the open dialogue box; "
                f"stop when: the dialogue box disappears and the player is in free roam)"
            )
            if not any("do NOT choose Dialogue() again" in a for a in effective_attempts):
                effective_attempts.append(warn_note)
        invited_table_target = self._pending_invited_table_object_target(subgoal, effective_attempts, frame)
        if invited_table_target is not None:
            t_cell, t_desc = invited_table_target
            invite_note = (
                f"The NPC's dialogue just invited the player to pick a starter Poke Ball from the adjacent table — "
                f"interact with the {t_desc} (`Interact({t_desc})`) first before walking away to talk to anyone else in the room."
            )
            if not any("invited the player to pick a starter Poke Ball" in a for a in effective_attempts):
                effective_attempts.append(invite_note)
        if effective_attempts:
            attempts_block = PLAYTHROUGH_ATTEMPTS_BLOCK.replace(
                "[ATTEMPTS]", "\n".join(f"- {attempt}" for attempt in effective_attempts))
        prompt = (self._fill_prompt(PLAYTHROUGH_SUBGOAL_DECISION_PROMPT)
                  .replace("[SUBGOAL]", subgoal)
                  .replace("[ATTEMPTS_BLOCK]", attempts_block))
        output, records = self._vlm_infer("decision", texts=prompt, images=[frame])
        decision = parse_decision(output)
        if decision is None:
            self.report.event_log.extend(records)
            hook = getattr(self, "_on_event_logged", None)
            if callable(hook):
                hook()
            retry_prompt = prompt + PLAYTHROUGH_DECISION_RETRY_BLOCK.replace(
                "[PREVIOUS]", (output or "")[-self.MAX_DECISION_RETRY_CHARS:]
            )
            output, records = self._vlm_infer("decision", texts=retry_prompt, images=[frame])
            decision = parse_decision(output)
        if decision is None:
            log_warn(f"Could not parse a decision from: {output!r}", self._parameters)
        elif decision[0] == "Dialogue" and self._is_in_dialogue(frame) and self._dialogue_executor_failed and not self._free_in_dialogue_failed:
            coerced = (
                "Free",
                "press b and a alternately to close the open dialogue box; "
                "stop when: the dialogue box disappears and the player is in free roam",
            )
            decision = coerced
            if records:
                records[-1].response = re.sub(
                    r"(?im)^(\s*Action\s*:\s*).*$",
                    f"\1{coerced[0]}({coerced[1]})",
                    str(records[-1].response),
                )
        elif decision[0] == "Free":
            coerced = self._coerce_free_navigation_decision(decision[1], frame)
            if coerced is not None:
                decision = coerced
                if records:
                    records[-1].response = re.sub(
                        r"(?im)^(\s*Action\s*:\s*).*$",
                        f"\1{coerced[0]}({coerced[1]})",
                        str(records[-1].response),
                    )
        elif decision[0] == "MoveTo":
            coerced = self._coerce_moveto_navigation_decision(decision[1], subgoal, frame)
            if coerced is not None:
                decision = coerced
                if records:
                    records[-1].response = re.sub(
                        r"(?im)^(\s*Action\s*:\s*).*$",
                        f"\\1{coerced[0]}({coerced[1]})",
                        str(records[-1].response),
                    )
        if (
            invited_table_target is not None
            and decision is not None
            and (
                decision[0] == "MoveOff"
                or (
                    decision[0] == "Interact"
                    and re.search(r"\b(?:person|npc|assistant|aide|clerk)\b", str(decision[1] or ""), re.IGNORECASE)
                    and any(c[1] <= -3 for c in parse_all_cells(str(decision[1] or "")))
                )
            )
        ):
            _, t_desc = invited_table_target
            coerced = ("Interact", t_desc)
            decision = coerced
            if records:
                records[-1].response = re.sub(
                    r"(?im)^(\s*Action\s*:\s*).*$",
                    f"\\1{coerced[0]}({coerced[1]})",
                    str(records[-1].response),
                )
        self.report.event_log.extend(records)
        hook = getattr(self, "_on_event_logged", None)
        if callable(hook):
            hook()
        reasoning = (parse_key_value(output, "Reasoning") or "").strip()
        return decision, reasoning

    def _judge(self, subgoal: str, request: str, result: Dict[str, Any],
               subgoal_index: int = 0, move_tag: str = "",
               decision_reasoning: str = "") -> Tuple[bool, str, int, bool]:
        report = result["report"]
        before = report.initial_state["core"]["current_frame"]
        after = report.final_state["core"]["current_frame"]
        after_state = self._effective_state(after, raw_state=report.final_state["pokemon_core"]["agent_state"])
        after_kinds = None
        if after_state == AgentState.FREE_ROAM:
            gmap = self._global_map()
            cur_step = getattr(gmap, "step", None) if gmap is not None else None
            if (
                self._identified
                and self._last_perceived_frame is not None
                and self._last_perceived_kinds is not None
                and cur_step is not None
                and self._last_perceived_step == cur_step
                and (after is self._last_perceived_frame or np.array_equal(after, self._last_perceived_frame))
            ):
                after_identified = self._identified
                after_people = self._last_perceived_people
                after_kinds = self._last_perceived_kinds
            else:
                self._tile_recognizer.record_tiles(after, self._episode_number)
                if gmap is not None:
                    gmap.refresh(self._tile_recognizer._by_hash)
                after_identified = self._tile_recognizer.identify_tiles(after, global_map=gmap)
                self._sync_screen_to_global_map(after, after_identified, gmap)
                after_people = self._people_now()
                after_kinds = cell_kinds(after_identified, getattr(self._env, "ledge_patterns", None),
                                         getattr(self._env, "walk_patterns", None), after_people,
                                         getattr(self._env, "left_ledge_patterns", None),
                                         self._local_blocked_cells(), global_map=gmap)
            after_banner_stop_note = (
                "\nNote: The thin 2-tile-tall bordered box at the bottom of the screen is a non-blocking area/location "
                "name popup banner (NOT a dialogue box). The player is already in free roam and can walk normally right "
                "now (the banner disappears automatically as you walk)—do NOT plan a dialogue-clearing subgoal or call "
                "Dialogue() or Free() to dismiss it; proceed directly with MoveTo, MoveOff, or Interact."
                if has_bottom_location_banner(after) and not has_bottom_dialogue_box(after)
                else ""
            )
            after_banner_note = (
                "\nNote: The thin 2-tile-tall bordered box at the bottom of the screen is a non-blocking area/location "
                "name popup banner (NOT a dialogue box); the player is in free roam."
                if has_bottom_location_banner(after) and not has_bottom_dialogue_box(after)
                else ""
            )
            base_after_tiles = (verbalize_tiles(after_identified, after_people, after_kinds)
                                + "\nWalkable cells on each edge of the screen:\n"
                                + self._describe_edges(after_kinds, identified=after_identified, people=after_people))
            self._identified = after_identified
            self._screen_tiles = base_after_tiles + after_banner_stop_note
            self._last_perceived_frame = after
            self._last_perceived_step = getattr(gmap, "step", None) if gmap is not None else None
            self._last_perceived_kinds = after_kinds
            self._last_perceived_people = after_people
            after_tiles = base_after_tiles + after_banner_note
            if move_tag:
                after_tiles += f"\n{move_tag}"
            after_block = PLAYTHROUGH_AFTER_BLOCK.replace("[AFTER_TILES]", after_tiles)
        else:
            after_desc = describe_state_screen(after_state)
            if move_tag:
                after_desc += f"\n{move_tag}"
            after_block = PLAYTHROUGH_AFTER_BLOCK.replace("[AFTER_TILES]", after_desc)
        text = result.get("dialogue") or ""
        text_block = PLAYTHROUGH_TEXT_BLOCK.replace("[TEXT]", text) if text.strip() else ""
        executor_report = f"{result['reason']} (code {result['code']})"
        if result.get("notes") and result.get("notes") != text:
            executor_report += f": {result['notes']}"
        if move_tag and not getattr(report, "steps", None) and result.get("reason") == "arrived":
            executor_report += " (0 movement actions executed — already standing on the adjacent approach tile; did NOT step into the target)" 
        remaining = [f"{n + 1}. {sg}" for n, sg in enumerate(self.plan) if n > subgoal_index]
        if remaining:
            remaining_block = PLAYTHROUGH_REMAINING_SUBGOALS_BLOCK.replace(
                "[REMAINING_SUBGOALS]", "\n".join(remaining))
            remaining_line = PLAYTHROUGH_REMAINING_SUBGOALS_LINE
        else:
            remaining_block = ""
            remaining_line = ""
        request_with_context = request
        if decision_reasoning:
            request_with_context = f"{request}\nWhy you chose that action: {decision_reasoning}"
        prompt = (self._fill_prompt(PLAYTHROUGH_JUDGE_PROMPT, local_kinds_override=after_kinds)
                  .replace("[SUBGOAL_NUMBER]", str(subgoal_index + 1))
                  .replace("[SUBGOAL]", subgoal)
                  .replace("[REMAINING_SUBGOALS_BLOCK]", remaining_block)
                  .replace("[REMAINING_SUBGOALS_LINE]", remaining_line)
                  .replace("[REQUEST]", request_with_context)
                  .replace("[AFTER_BLOCK]", after_block)
                  .replace("[TEXT_BLOCK]", text_block)
                  .replace("[EXECUTOR_REPORT]", executor_report))
        output = self._vlm_call("judge", texts=prompt, images=[before, after])
        summary = (parse_key_value(output, "Summary") or "").strip()
        if not summary:
            summary = f"{request} -> {executor_report}"
        if re.search(
            r"\b(?:all\s+potions\s+(?:in\s+the\s+bag\s+)?have\s+(?:now\s+)?been\s+used\s+up"
            r"|used\s+up\s+(?:all\s+)?(?:our\s+|the\s+)?remaining\s+potions"
            r"|using\s+up\s+(?:all\s+)?(?:our\s+|the\s+)?remaining\s+potions"
            r"|no\s+(?:usable\s+)?healing\s+items\s+(?:left\s+|remaining\s+)?in\s+(?:the\s+)?bag"
            r"|healing\s+bag\s+is\s+empty)\b",
            f"{output}\n{summary}",
            re.IGNORECASE,
        ):
            self._healing_bag_empty = True
        complete = bool(parse_yes_no(output, "Subgoal complete"))
        replan_needed = bool(parse_yes_no(output, "Replan needed")) and not complete
        if (
            not complete
            and not replan_needed
            and decision_reasoning
            and self._should_replan_blocked_subgoal_for_task_fallback(subgoal, subgoal_index)
            and re.search(r"\b(?:blocked|guards?|cannot|inaccessible|off\s+limits)\b", decision_reasoning, re.IGNORECASE)
            and re.search(r"\b(?:exit|entrance\s+mat|exit\s+mat|fallback|instead|either)\b", decision_reasoning, re.IGNORECASE)
        ):
            replan_needed = True
        reached = parse_int(output, "Reached subgoal", lo=subgoal_index + 1, hi=len(self.plan)) if remaining else None
        if not complete and reached is not None and reached > subgoal_index + 1:
            complete = True
            replan_needed = False
        reached_index = (reached - 1) if (complete and reached is not None) else subgoal_index
        combined_report_text = f"{text}\n{executor_report}"
        self.party_state.update_learned_moves_from_text(combined_report_text, episode_number=self._episode_number)
        if (
            self._is_unconditional_move_teaching_subgoal(subgoal)
            and "[No move was taught in menu:" in combined_report_text
            and not self._subgoal_target_move_is_learned(subgoal)
            and not re.search(r"\[Move (?:taught|already known) in menu:", combined_report_text, re.IGNORECASE)
            and not re.search(
                r"(?:^|\n)\s*[A-Z][A-Z0-9♀♂.'-]{1,10}\s+(?:learned|(?:already\s+)?knows)\s+[A-Z][A-Z0-9 -]{2,14}[!.]?",
                combined_report_text,
            )
        ):
            if complete or reached_index > subgoal_index:
                complete = False
                reached_index = subgoal_index
                replan_needed = False
                summary = (
                    f"{summary} [Note: no move was taught to any party Pokemon before the menu closed — "
                    f"reopen the menu and complete teaching the move on the party screen.]"
                )
        elif (
            self._is_pure_move_teaching_subgoal(subgoal)
            and after_state == AgentState.FREE_ROAM
            and (
                self._subgoal_target_move_is_learned(subgoal)
                or bool(re.search(r"\[Move taught in menu:\s*[A-Z0-9♀♂.'-]+\s+learned\s+[A-Z]", combined_report_text, re.IGNORECASE))
            )
            and not complete
        ):
            complete = True
            replan_needed = False
            learned_str = ", ".join(self.party_state.format_learned_moves())
            summary = f"{summary} [Note: {learned_str} is already confirmed learned and the menu is closed in free roam.]"
        elif (
            after_state == AgentState.FREE_ROAM
            and request.startswith("Menu(")
            and (
                "[Field move failed in menu:" in combined_report_text
                or re.search(r"there\s+isn't\s+anything\s+to\s+cut|nothing\s+to\s+cut", combined_report_text, re.IGNORECASE)
            )
        ):
            if complete or reached_index > subgoal_index:
                complete = False
                reached_index = subgoal_index
            replan_needed = False
            cut_approach_note = self._unfinished_subgoal_interactable_object_note(
                subgoal,
                after_kinds,
                identified=after_identified,
                people=after_people,
            )
            if cut_approach_note and cut_approach_note not in summary:
                summary = f"{summary} [Note: field move failed in menu because {cut_approach_note}.]"
            elif "[Field move failed in menu:" not in summary:
                summary = (
                    f"{summary} [Note: field move failed in menu because there is no valid target adjacent to the player's current position — "
                    f"do NOT reopen the menu to use the field move from this tile; walk to the tile adjacent to the target obstacle first.]"
                )
        elif (
            not self._is_pure_move_teaching_subgoal(subgoal)
            and after_state == AgentState.FREE_ROAM
            and request.startswith("Menu(")
            and (self._subgoal_target_move_is_learned(request) or self._subgoal_target_move_is_learned(subgoal))
        ):
            replan_needed = False
            if re.search(
                r"\b(?:without\s+teaching|not\s+(?:yet\s+)?(?:been\s+)?taught|has\s+not\s+learned|no\s+party\s+pok[eé]mon\s+knows)\b",
                summary,
                re.IGNORECASE,
            ):
                learned_str = ", ".join(self.party_state.format_learned_moves())
                summary = (
                    f"{summary} [Note: {learned_str} is already confirmed learned on the party — "
                    f"do NOT reopen the Pack or ITEM menu to teach it again; interact directly with the obstacle or use the field move.]"
                )
        elif (
            not complete
            and after_state == AgentState.FREE_ROAM
            and request.startswith("Interact(")
            and self._is_completed_room_gift_conversation(subgoal, text, summary)
        ):
            complete = True
            replan_needed = False
        elif (
            not complete
            and after_state == AgentState.FREE_ROAM
            and self._is_satisfied_across_water_trainer_subgoal(
                subgoal, request, after_kinds, after_identified if after_state == AgentState.FREE_ROAM else None,
                after_people if after_state == AgentState.FREE_ROAM else None,
            )
        ):
            complete = True
            replan_needed = False
            summary = (
                f"{summary} [Note: the across-water trainer has no adjacent walkable approach tile and did not trigger "
                f"from the aligned walkway tile (already defeated) — advancing to the next subgoal.]"
            )
        if complete and after_state != AgentState.FREE_ROAM:
            checked_subgoals = [subgoal]
            if reached_index > subgoal_index and self.plan:
                checked_subgoals = self.plan[subgoal_index : min(len(self.plan), reached_index + 1)]
            if any(
                re.search(
                    r"\b(?:return(?:ed|ing)?\s+to\s+free\s+roam|back\s+in\s+free\s+roam"
                    r"|dialogue\s+has\s+(?:finished|ended|cleared)|finish(?:ed)?\s+(?:any\s+|all\s+|the\s+)?(?:post-battle\s+)?dialogue"
                    r"|clear(?:ed)?\s+(?:any\s+|all\s+|the\s+)?(?:post-battle\s+)?dialogue)\b",
                    sg or "",
                    re.IGNORECASE,
                )
                for sg in checked_subgoals
            ):
                complete = False
                reached_index = subgoal_index
                replan_needed = False
                summary = (
                    f"{summary} [Note: the player is currently in {after_state.name.lower()} "
                    f"(not yet in free roam with dialogue finished).]"
                )
        if complete and after_state == AgentState.FREE_ROAM:
            unreached_coord_note = self._unreached_explicit_coordinate_subgoal_note(
                subgoal, after_kinds, subgoal_index=subgoal_index, reached_index=reached_index
            )
            unfinished_obj_note = (
                None
                if unreached_coord_note
                else self._unfinished_subgoal_interactable_object_note(
                    subgoal,
                    after_kinds,
                    identified=after_identified,
                    people=after_people,
                )
            )
            if unreached_coord_note:
                complete = False
                reached_index = subgoal_index
                replan_needed = True
                summary = f"{summary} [Note: {unreached_coord_note}.]"
            elif unfinished_obj_note:
                complete = False
                reached_index = subgoal_index
                replan_needed = False
                summary = f"{summary} [Note: {unfinished_obj_note}.]"
            elif re.search(
                r"\b(?:item(?:\s+ball)?|poke\s*ball|pick(?:ed|ing)?\s+up|collect(?:ed|ing)?)\b",
                subgoal or "",
                re.IGNORECASE,
            ):
                place_now = self._current_map_place()
                gmap_now = self._global_map()
                if (
                    place_now is not None
                    and gmap_now is not None
                    and hasattr(gmap_now, "is_compact_enclosed_room")
                    and gmap_now.is_compact_enclosed_room(place_now[0])
                ):
                    interacted_here_now = {
                        gmap_now.resolve(p_s, p_p)[1]
                        for p_s, p_p in getattr(self, "_interacted_places", ())
                        if gmap_now.resolve(p_s, p_p)[0] == place_now[0]
                    }
                    rem_items = [
                        c
                        for c in sorted(
                            self._on_screen_item_cells(
                                after_identified,
                                gmap=gmap_now,
                                seg=place_now[0],
                                pos=place_now[1],
                                people=after_people,
                                interacted_here=interacted_here_now,
                            )
                        )
                        if approach_cells(after_kinds, c, identified=after_identified, people=after_people)
                    ]
                    if rem_items:
                        complete = False
                        reached_index = subgoal_index
                        replan_needed = False
                        summary = (
                            f"{summary} [Note: an uncollected item ball is still visible and reachable on screen at "
                            f"{rem_items[0]} — interact with it to pick it up before completing this subgoal.]"
                        )
        if complete and reached_index >= len(self.plan) - 1:
            final_subgoal = self.plan[min(len(self.plan) - 1, reached_index)] if self.plan else subgoal
            unfinished_note = self._unfinished_room_exploration_note(final_subgoal, after_kinds)
            if unfinished_note is None:
                unfinished_note = self._unfinished_open_corridor_target_note(
                    final_subgoal,
                    after_kinds,
                    identified=after_identified if after_state == AgentState.FREE_ROAM else None,
                    people=after_people if after_state == AgentState.FREE_ROAM else None,
                    judge_output=f"{output}\n{summary}",
                    move_tag=move_tag,
                    request=request,
                )
            if unfinished_note is None:
                unfinished_note = self._unfinished_corridor_traversal_note(after_kinds, subgoal=final_subgoal)
            if unfinished_note is None:
                unfinished_note = self._budget_exhausted_unfinished_subgoal_note(final_subgoal, output, after_kinds)
            if unfinished_note:
                complete = False
                replan_needed = False
                summary = f"{summary} [Note: {unfinished_note}.]"
        self._last_judge_completed_final_subgoal = bool(
            complete and self.plan and reached_index >= len(self.plan) - 1
        )
        return complete, summary, reached_index, replan_needed

    @staticmethod
    def _is_move_teaching_subgoal(text: str) -> bool:
        if not text:
            return False
        return bool(
            re.search(r"\b(?:teach|taught|learn(?:ed)?)\b", text, re.IGNORECASE)
            and re.search(
                r"\b(?:hm\s*\d*|tm\s*\d*|tm\s*pocket|pack|bag|item|move|cut|flash|surf|strength|fly|whirlpool|waterfall|rock\s+smash|headbutt)\b",
                text,
                re.IGNORECASE,
            )
        )

    @classmethod
    def _is_unconditional_move_teaching_subgoal(cls, text: str) -> bool:
        if not cls._is_move_teaching_subgoal(text):
            return False
        return not bool(
            re.search(
                r"\b(?:if\s+(?:present|available|you\s+have|in\s+(?:the\s+)?bag)|check\s+(?:your\s+|the\s+)?(?:item|bag|pack)\b.*\bfor)\b",
                text,
                re.IGNORECASE,
            )
        )

    @classmethod
    def _is_pure_move_teaching_subgoal(cls, text: str) -> bool:
        if not cls._is_move_teaching_subgoal(text):
            return False
        return not bool(
            re.search(
                r"\b(?:cut\s+down|chop\s+down|walk(?:ed)?\s+(?:to|north|south|east|west|up|down|left|right|past|through|along)"
                r"|stand(?:ing)?\s+(?:at|below|above|beside|in\s+front)|talk(?:ed)?\s+to|speak|spoken|defeat(?:ed)?)\b",
                text,
                re.IGNORECASE,
            )
        )

    def _subgoal_target_move_is_learned(self, text: str) -> bool:
        if not text or not self._learned_moves:
            return False
        for move in self._learned_moves:
            if re.search(r"\b" + re.escape(move) + r"\b", text, re.IGNORECASE):
                return True
        tm_map = getattr(self.party_state, "tm_move_names", None) or {}
        if tm_map:
            for m_code in re.finditer(r"\b(TM\s*\d{1,2}|HM\s*0?\d)\b", text, re.IGNORECASE):
                code = self.party_state.extract_tm_hm_code(m_code.group(1))
                mapped_move = tm_map.get(code or "")
                if mapped_move and mapped_move in self._learned_moves:
                    return True
        return False

    @staticmethod
    def _is_completed_room_gift_conversation(subgoal: str, dialogue_text: str, judge_summary: str) -> bool:
        if not subgoal or not (dialogue_text or judge_summary):
            return False
        is_generic_room_talk = bool(
            re.search(
                r"\b(?:talk(?:ed)?|speak|spoke(?:n)?|chat(?:ted)?|converse[ds]?)\s+(?:to|with)\s+"
                r"(?:each\s+of\s+|all\s+(?:of\s+)?)?(?:the\s+)?(?:people|npcs|everyone|residents|folks)\b",
                subgoal,
                re.IGNORECASE,
            )
        )
        if not is_generic_room_talk:
            return False
        combined_text = f"{dialogue_text or ''}\n{judge_summary or ''}"
        received_gift = bool(
            re.search(
                r"\b(?:received\s+(?:tm|hm)\d+|received\s+[a-z0-9][a-z0-9\s'\-]{1,24}[!.]"
                r"|put\s+the\s+[a-z0-9][a-z0-9\s'\-]{1,24}\s+in\s+the\s+(?:tm|item|key\s+item|ball)\s+pocket"
                r"|obtained\s+(?:tm|hm)\d+|gave\s+(?:the\s+player\s+)?(?:tm|hm)\d+)\b",
                combined_text,
                re.IGNORECASE,
            )
        )
        if not received_gift:
            return False
        if re.search(
            r"\b(?:pok[eé]mon\s+beside|pok[eé]mon\s+behind|npc/pok[eé]mon|companion\s+pok[eé]mon|bird|butterfly|butterfree|pikachu|clefairy|jigglypuff|nidoran|slowpoke|fearow|pidgey|murkrow)\b",
            judge_summary or "",
            re.IGNORECASE,
        ) or not re.search(
            r"\b(?:guard|clerk|receptionist|nurse|captain|elder|leader|professor|aide)\b",
            judge_summary or "",
            re.IGNORECASE,
        ):
            return True
        return False

    @staticmethod
    def _is_satisfied_across_water_trainer_subgoal(
        subgoal: str,
        request: str,
        after_kinds: Optional[Dict[Tuple[int, int], str]],
        after_identified: Optional[Dict[Any, Any]],
        after_people: Optional[Dict[Tuple[int, int], str]],
    ) -> bool:
        if not subgoal or not after_kinds or not after_people:
            return False
        if re.search(r"\b(?:gym\s+leader|leader)\b", subgoal, re.IGNORECASE):
            return False
        if not re.search(
            r"\b(?:swimmer|subordinate\s+(?:gym\s+)?trainers?|trainer\s+in\s+the\s+(?:eastern\s+|western\s+|gym\s+)?(?:water|pool))\b",
            subgoal,
            re.IGNORECASE,
        ):
            return False
        found_unreachable_water_npc = False
        for cell, label in after_people.items():
            if cell == (0, 0) or not in_bounds(cell) or str(label or "").startswith("sign:"):
                continue
            goals = approach_cells(after_kinds, cell, identified=after_identified, people=after_people)
            if goals:
                continue
            lower_lbl = str(label or "").lower()
            if (
                "talked to here" in lower_lbl
                or "aligned walkway tile already walked" in lower_lbl
                or cell[0] == 0
                or cell[1] == 0
                or request.startswith("Free(")
            ):
                found_unreachable_water_npc = True
        return found_unreachable_water_npc

    _TASK_FALLBACK_CLAUSE_RE = re.compile(
        r"\b(?:or\s+(?:if\b|south\b|north\b|east\b|west\b|back\b|return\b|exit\b|leave\b|walk\b|step\b|through\b)|otherwise\b|if\s+(?:it\s+is\s+|that\s+is\s+)?(?:blocked|inaccessible|closed|a\s+dead\s+end))",
        re.IGNORECASE,
    )

    def _should_replan_blocked_subgoal_for_task_fallback(
        self,
        subgoal: str,
        subgoal_index: int = 0,
    ) -> bool:
        if not subgoal or not self._task:
            return False
        if not self._TASK_FALLBACK_CLAUSE_RE.search(self._task):
            return False
        if self._TASK_FALLBACK_CLAUSE_RE.search(subgoal):
            return False
        later = " ".join(self.plan[subgoal_index + 1:]) if self.plan else ""
        if later and re.search(r"\b(?:exit\s+mat|entrance\s+mat|leave\s+the\s+building|return\s+outside)\b", later, re.IGNORECASE):
            return False
        gmap = self._global_map()
        place = self._current_map_place()
        if gmap is not None and place is not None:
            cur_seg, cur_pos = place
            if hasattr(gmap, "guarded_passage_cells") and gmap.guarded_passage_cells(cur_seg):
                return True
            m_coord = re.search(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", subgoal)
            if m_coord and self._last_perceived_kinds:
                tx, ty = int(m_coord.group(1)), int(m_coord.group(2))
                s_pos = cur_pos
                if self._start_place is not None:
                    try:
                        s_seg, sp = gmap.resolve(self._start_place[0], self._start_place[1])
                        if s_seg == cur_seg:
                            s_pos = sp
                    except Exception:  # noqa: BLE001
                        pass
                abs_t = (s_pos[0] + tx, s_pos[1] + ty)
                rel_t = (abs_t[0] - cur_pos[0], abs_t[1] - cur_pos[1])
                if in_bounds(rel_t):
                    goals = self._walk_goals(
                        self._last_perceived_kinds, rel_t, self._identified, self._last_perceived_people
                    )
                    if not goals or shortest_path(
                        self._last_perceived_kinds, (0, 0), goals, people=self._last_perceived_people
                    ) is None:
                        return True
        return True

    def _reconsider(self, subgoal: str, attempts: List[str], frame) -> Tuple[str, Optional[str], List[str]]:
        prompt = (self._fill_prompt(PLAYTHROUGH_ACHIEVABLE_PROMPT)
                  .replace("[SUBGOAL]", subgoal)
                  .replace("[ATTEMPTS]", "\n".join(f"- {attempt}" for attempt in attempts)))
        output = self._vlm_call("reconsider", texts=prompt, images=[frame])
        decision = (parse_key_value(output, "Decision") or "").strip().lower()
        reason = (parse_key_value(output, "Reason") or "").strip()
        subgoals = [line.strip() for line in parse_list(output, "Subgoals") if line.strip()]
        if (
            subgoals
            and self._effective_state(frame) == AgentState.FREE_ROAM
            and not self._is_in_dialogue(frame)
            and self._learned_moves
        ):
            while (
                len(subgoals) > 1
                and self._is_pure_move_teaching_subgoal(subgoals[0])
                and self._subgoal_target_move_is_learned(subgoals[0])
            ):
                subgoals.pop(0)
        if "quit" in decision or not subgoals:
            return "quit", reason or "No new plan was given.", []
        return "replan", None, subgoals

    def _has_visited_other_segment(self, start_seg: int, *, gmap: Optional[Any] = None) -> bool:
        if gmap is None:
            gmap = self._global_map()
        if gmap is None:
            return False
        for stop_seg, stop_pos in getattr(self, "_leg_stops", ()):
            try:
                if gmap.resolve(stop_seg, stop_pos)[0] != start_seg:
                    return True
            except Exception:  # noqa: BLE001
                pass
        for b_place, _, a_place in getattr(self, "_leg_departures", ()):
            try:
                if gmap.resolve(b_place[0], b_place[1])[0] != start_seg or gmap.resolve(a_place[0], a_place[1])[0] != start_seg:
                    return True
            except Exception:  # noqa: BLE001
                pass
        return False

    @staticmethod
    def _has_unconditional_portal_target(text: Optional[str]) -> bool:
        if not text:
            return False
        if not re.search(r"\b(?:ladder|stair(?:s|case)?|door(?:way)?|exit)\b", text, re.IGNORECASE):
            return False
        if re.search(
            r"\b(?:enter(?:ed|ing)?|take|taking|taken|step(?:ped|ping)?\s+onto)\s+any\s+(?:unentered\s+|new(?:ly\s+discovered)?\s+|outgoing\s+)*(?:building\s+|interior\s+|house\s+)*(?:ladder|stair(?:s|case)?|door(?:way)?s?|exit)\b"
            r"|\b(?:or\s+(?:read(?:ing)?|talk(?:ing)?|check(?:ing)?|inspect(?:ing)?)|(?:read(?:ing)?|talk(?:ing)?|check(?:ing)?|inspect(?:ing)?)\s+[^.]{0,40}\bor\s+enter(?:ed|ing)?)\b"
            r"|\b(?:ladder|stair(?:s|case)?|door(?:way)?s?)\s+(?:you\s+find|found|if\s+(?:any|present|found|revealed|discovered))\b",
            text,
            re.IGNORECASE,
        ):
            return False
        return True

    def _unfinished_open_corridor_target_note(
        self,
        subgoal: str,
        local_kinds: Optional[Dict[Tuple[int, int], str]] = None,
        *,
        identified: Optional[Dict[Any, Any]] = None,
        people: Optional[List[Tuple[int, int]]] = None,
        judge_output: Optional[str] = None,
        move_tag: Optional[str] = None,
        request: Optional[str] = None,
    ) -> Optional[str]:
        remaining_calls = max(0, self._max_steps - self._calls)
        if remaining_calls < 1 or local_kinds is None:
            return None
        if self._agent_state() != AgentState.FREE_ROAM or self._is_in_dialogue():
            return None
        if move_tag and "entered new area" in move_tag.lower():
            return None
        if request is not None and not request.startswith("MoveOff("):
            return None
        if re.search(
            r"\bexit(?:ed|ing)?\s+(?:the\s+|this\s+)?(?:cabin|room|building|house|shop|mart|center|gym|hall|chamber|interior)\b"
            r"|\bback\s+(?:out\s+)?(?:into|to)\s+the\b",
            subgoal or "",
            re.IGNORECASE,
        ):
            return None
        if subgoal and subgoal.strip():
            if not self._has_unconditional_portal_target(subgoal):
                return None
        elif not self._has_unconditional_portal_target(self._task):
            return None
        gmap = self._global_map()
        if gmap is not None and self._start_place is not None:
            cur_place = self._current_map_place()
            if cur_place is not None:
                c_seg, _ = gmap.resolve(cur_place[0], cur_place[1])
                s_seg, _ = gmap.resolve(self._start_place[0], self._start_place[1])
                if c_seg != s_seg or self._has_visited_other_segment(s_seg, gmap=gmap):
                    return None
        if not self._leg_departures:
            return None
        last_dep_req = request if (request and request.startswith("MoveOff(")) else self._leg_departures[-1][1]
        if not last_dep_req.startswith("MoveOff("):
            return None
        last_move_dir = parse_edge_direction(last_dep_req[len("MoveOff("):-1])
        if last_move_dir not in DIRECTIONS:
            return None
        if judge_output and re.search(
            r"\b(?:stepped\s+onto|entered\s+(?:the\s+)?(?:eastern\s+|western\s+|northern\s+|southern\s+)?(?:stair(?:s|case)?|door(?:way)?|ladder|new\s+area)|exited\s+(?:the\s+|through\s+|via\s+)|warped)\b",
            judge_output,
            re.IGNORECASE,
        ) and not re.search(
            r"\b(?:not\s+yet\s+(?:visible|reached|entered)|blocks?\s+access|0\s+unexplored)\b",
            judge_output,
            re.IGNORECASE,
        ):
            return None
        ident_map = identified if identified is not None else (self._identified or {})
        people_list = people if people is not None else self._people_now()
        for key, info in ident_map.items():
            if not isinstance(key, tuple) or len(key) < 2:
                continue
            lx, ly = key[0], key[1]
            tag = getattr(info, "tag", None)
            tags = (tag,) if tag else (info if isinstance(info, (set, list, tuple)) else getattr(info, "tags", ()))
            if any(t in ("door", "staircase", "entrance", "exit") for t in (tags or ())):
                if (lx, ly) == (0, 0):
                    return None
                if shortest_path(local_kinds, (0, 0), [(lx, ly)], people=people_list) is not None:
                    return None
                if approach_cells(local_kinds, (lx, ly), identified=ident_map, people=people_list):
                    return None
        cells = edge_cells(local_kinds, last_move_dir)
        if not cells:
            return None
        runs = edge_runs(cells, last_move_dir)
        if not any(self._run_pocket_bounds(last_move_dir, r) is None for r in runs):
            return None
        return (
            f"the target ladder/stairs/door has not been reached on the current screen while the {last_move_dir} "
            f"screen edge ({', '.join(str(c) for c in cells[:3])}) continues open and {remaining_calls} action "
            f"call(s) remain — continue along the open {last_move_dir} screen edge toward the target"
        )

    def _budget_exhausted_unfinished_subgoal_note(
        self,
        subgoal: str,
        judge_output: str,
        local_kinds: Optional[Dict[Tuple[int, int], str]] = None,
    ) -> Optional[str]:
        if not self._out_of_calls():
            return None
        if not re.search(
            r"\b(?:action\s+budget|budget\s*\(\s*\d+\s*/\s*\d+\s*\)|exhausted|out\s+of\s+(?:action\s+)?calls|no\s+actions?\s+remaining|0\s+action\s+calls?\s+remaining)\b",
            judge_output or "",
            re.IGNORECASE,
        ):
            return None
        combined = f"{self._task or ''} {subgoal or ''}"
        gmap = self._global_map()
        if gmap is not None and re.search(r"\b(?:explore|reveal|sweep|unexplored)\b", combined, re.IGNORECASE):
            place = self._current_map_place()
            cur_seg = place[0] if place is not None else gmap.segment
            is_indoor = (
                gmap.is_indoor_building_segment(cur_seg)
                if hasattr(gmap, "is_indoor_building_segment")
                else (gmap.info(cur_seg).kind == "building")
            )
            open_ended_outdoor_progressed = False
            if not is_indoor and place is not None and self._start_place is not None:
                try:
                    s_seg, s_pos = gmap.resolve(self._start_place[0], self._start_place[1])
                    cur_pos = place[1]
                    net_disp = abs(cur_pos[0] - s_pos[0]) + abs(cur_pos[1] - s_pos[1]) if cur_seg == s_seg else 20
                except Exception:  # noqa: BLE001
                    net_disp = 0
                has_unentered_door = any(d.get("leads_to") is None for d in gmap.reachable_door_list(cur_seg))
                is_directional_open_task = bool(
                    re.search(
                        r"\b(?:continue|continuing|along|ahead|paths?|route|corridor|walkway|battl(?:e|ing)|talking)\b",
                        self._task or "",
                        re.IGNORECASE,
                    )
                )
                if (net_disp >= 12 and is_directional_open_task) or has_unentered_door:
                    open_ended_outdoor_progressed = True
            if not open_ended_outdoor_progressed:
                targets, _ = frontier_targets(gmap, local_kinds, blocked_moves=self._current_segment_blocked_moves())
                if targets:
                    nearest = targets[0]
                    return (
                        f"exhausting the episode action budget ({self._calls}/{self._max_steps}) does not complete an "
                        f"exploration/reveal subgoal while reachable unexplored map edges remain "
                        f"(nearest at ({nearest['dx']}, {nearest['dy']}), {nearest['steps']} steps {nearest['sector']})"
                    )
        if re.search(r"\b(?:catch|catching|capture|capturing)\b", combined, re.IGNORECASE):
            if not re.search(r"\b(?:caught|captured|gotcha)\b", judge_output or "", re.IGNORECASE):
                return (
                    f"exhausting the episode action budget ({self._calls}/{self._max_steps}) without catching the "
                    f"target wild Pokemon does not complete the subgoal"
                )
        m_away = re.search(
            r"\b(\d+)\s+(?:moves?|steps?|tiles?)\s+(?:away\s+from|north\s+of|south\s+of|east\s+of|west\s+of|short\s+of)\s+"
            r"(?:the\s+)?[^.\n]{0,40}\b(?:door(?:way)?|entrance|center|mart|gym|house|cottage|ladder|stairs|staircase|gatehouse)\b",
            judge_output or "",
            re.IGNORECASE,
        )
        if m_away and int(m_away.group(1)) >= 2:
            return (
                f"exhausting the episode action budget ({self._calls}/{self._max_steps}) while still "
                f"{m_away.group(0)} does not complete the destination task"
            )
        return None

    def _unfinished_corridor_traversal_note(
        self,
        local_kinds: Optional[Dict[Tuple[int, int], str]] = None,
        *,
        subgoal: Optional[str] = None,
    ) -> Optional[str]:
        remaining_calls = max(0, self._max_steps - self._calls)
        if remaining_calls < 2:
            return None
        if self._agent_state() != AgentState.FREE_ROAM or self._is_in_dialogue():
            return None
        if self._last_seen_battle_hp is not None:
            cur_hp, max_hp = self._last_seen_battle_hp
            if max_hp > 0 and cur_hp * 2 <= max_hp:
                return None
        gmap = self._global_map()
        place = self._current_map_place()
        if gmap is None or place is None or self._start_place is None:
            return None
        cur_seg, cur_pos = place
        s_seg, s_pos = gmap.resolve(self._start_place[0], self._start_place[1])
        same_seg = cur_seg == s_seg
        cur_kind = gmap.info(cur_seg).kind
        start_kind = gmap.info(s_seg).kind
        if cur_kind == "building" or start_kind == "building":
            return None
        move_legs = 0
        net_steps = 0
        for b_place, _, a_place in self._leg_departures:
            try:
                b_seg, b_pos = gmap.resolve(b_place[0], b_place[1])
                a_seg, a_pos = gmap.resolve(a_place[0], a_place[1])
            except Exception:  # noqa: BLE001
                continue
            if (b_seg, b_pos) == (a_seg, a_pos):
                continue
            move_legs += 1
            if b_seg == a_seg:
                net_steps += abs(a_pos[0] - b_pos[0]) + abs(a_pos[1] - b_pos[1])
            else:
                net_steps += 5
        if same_seg:
            net_steps = abs(cur_pos[0] - s_pos[0]) + abs(cur_pos[1] - s_pos[1])
        if move_legs == 0:
            return None
        if re.search(
            r"\b(?:heal|potion|menu|poke\s*mart|pokemon\s*center|talk|speak|interact|pick\s+up|collect|cut|teach|learn|buy|sell)\b",
            self._task or "",
            re.IGNORECASE,
        ):
            return None
        is_ongoing_route_task = bool(
            re.search(
                r"\b(?:continue\s+(?:walking\s+|heading\s+)?(?:north|south|east|west|up|down|left|right|along|through|into)"
                r"|follow\s+the\s+.*\b(?:route|path|corridor|bridge)"
                r"|battl(?:e|ing)\s+(?:any\s+|the\s+)?trainers)\b",
                self._task or "",
                re.IGNORECASE,
            )
        )
        if move_legs >= 3 or net_steps >= 15:
            if not is_ongoing_route_task:
                return None
            if move_legs >= 6 and not re.search(
                r"\bbattl(?:e|ing)\s+(?:any\s+|the\s+)?trainers\b",
                self._task or "",
                re.IGNORECASE,
            ) and remaining_calls < 3:
                return None
        dir_map = {
            "north": "up", "up": "up",
            "south": "down", "down": "down",
            "west": "left", "left": "left",
            "east": "right", "right": "right",
        }
        task_dirs = []
        for m in re.finditer(r"\b(north|south|east|west|up|down|left|right)\b", self._task or "", re.IGNORECASE):
            d = dir_map[m.group(1).lower()]
            if d not in task_dirs:
                task_dirs.append(d)
        if not task_dirs:
            return None
        active_dirs = list(task_dirs)
        if subgoal and (move_legs >= 3 or len(task_dirs) > 1):
            sg_dirs = []
            for m in re.finditer(r"\b(north|south|east|west|up|down|left|right)\b", subgoal, re.IGNORECASE):
                d = dir_map[m.group(1).lower()]
                if d not in sg_dirs:
                    sg_dirs.append(d)
            if sg_dirs:
                active_dirs = sg_dirs
        if local_kinds is not None:
            for (lx, ly) in self._on_screen_item_cells(
                self._identified,
                gmap=gmap,
                seg=cur_seg,
                pos=cur_pos,
                people=self._last_perceived_people,
            ):
                if abs(lx) + abs(ly) <= 6:
                    return None
        targets, _ = frontier_targets(gmap, local_kinds, blocked_moves=self._current_segment_blocked_moves())
        doors_here = gmap.reachable_door_list(cur_seg)
        unentered_doors = [d for d in doors_here if d.get("leads_to") is None]
        for d in unentered_doors:
            for gx, gy in d.get("cells") or ():
                rel = (gx - cur_pos[0], gy - cur_pos[1])
                if in_bounds(rel) or (abs(rel[0]) + abs(rel[1]) <= 8):
                    return None
        if not targets and not unentered_doors:
            return None
        if local_kinds is not None:
            for key, info in (self._identified or {}).items():
                if not isinstance(key, tuple) or len(key) < 2:
                    continue
                lx, ly = key[0], key[1]
                tag = getattr(info, "tag", None)
                tags = (tag,) if tag else (info if isinstance(info, (set, list, tuple)) else getattr(info, "tags", ()))
                if any(t in ("door", "staircase", "entrance", "exit") for t in (tags or ())):
                    if (lx, ly) != (0, 0) and abs(lx) + abs(ly) <= 6:
                        return None
        open_task_dirs = []
        if local_kinds is not None:
            for d in active_dirs:
                cells = edge_cells(local_kinds, d)
                if not cells:
                    continue
                runs = edge_runs(cells, d)
                if any(self._run_pocket_bounds(d, r) is None for r in runs):
                    open_task_dirs.append(d)
        if not open_task_dirs:
            return None

        def _target_matches_dirs(t: Dict[str, Any], dirs: List[str]) -> bool:
            tdx, tdy = t.get("dx", 0), t.get("dy", 0)
            n_leg = t.get("next_leg") or ""
            for d in dirs:
                if is_on_edge((tdx, tdy), d) or n_leg.startswith(f"MoveOff({d} via "):
                    return True
                if d == "right" and tdx > 0:
                    return True
                if d == "left" and tdx < 0:
                    return True
                if d == "up" and tdy > 0:
                    return True
                if d == "down" and tdy < 0:
                    return True
            return False

        forward_targets = [t for t in targets if _target_matches_dirs(t, open_task_dirs)]
        if targets and not forward_targets and not unentered_doors:
            return None
        chosen_targets = forward_targets or targets
        if chosen_targets:
            nearest = chosen_targets[0]
            tdx, tdy = nearest.get("dx", 0), nearest.get("dy", 0)
            dist = nearest.get("path_steps") if nearest.get("path_steps") is not None else nearest.get("steps")
            on_open_edge = any(is_on_edge((tdx, tdy), d) for d in open_task_dirs)
            if (
                same_seg
                and dist is not None
                and dist <= 6
                and nearest.get("on_screen")
                and not on_open_edge
                and not any(
                    not t.get("on_screen") or any(is_on_edge((t.get("dx", 0), t.get("dy", 0)), d) for d in open_task_dirs)
                    for t in chosen_targets
                )
            ):
                return None
            next_leg = nearest.get("next_leg")
            if on_open_edge:
                for d in open_task_dirs:
                    if is_on_edge((tdx, tdy), d):
                        next_leg = f"MoveOff({d} via ({tdx}, {tdy}))"
                        break
            leg_str = f" [next on-screen leg: {next_leg}]" if next_leg else ""
            route_info = (
                f"nearest unexplored edge is at ({tdx}, {tdy}), {nearest['steps']} steps {nearest['sector']}"
                + (f" (mapped route, {nearest['path_steps']} moves: {nearest['path_moves']}{leg_str})" if nearest.get("path_moves") else leg_str)
            )
        else:
            route_info = f"{len(unentered_doors)} unentered door(s)/stairs remain in this area"
        span_desc = f"from {s_pos} to {cur_pos}" if same_seg else f"to {cur_pos} across area boundary"
        return (
            f"only {move_legs} movement leg(s) ({net_steps} net steps {span_desc}) completed so far "
            f"with {remaining_calls} action calls remaining in this episode's budget, while the {', '.join(open_task_dirs)} "
            f"corridor edge continues open and {route_info} — continue advancing along the corridor/route in this episode"
        )

    def _continuation_unfinished_note(
        self,
        local_kinds: Optional[Dict[Tuple[int, int], str]] = None,
        *,
        can_continue: bool = True,
    ) -> Optional[str]:
        if not can_continue:
            return None
        if local_kinds is None:
            local_kinds = self._current_local_kinds()
        unfinished_note = self._unfinished_room_exploration_note(self._task, local_kinds)
        if unfinished_note is None:
            unfinished_note = self._unfinished_task_clauses_note(local_kinds)
        if unfinished_note is None:
            unfinished_note = self._unfinished_corridor_traversal_note(
                local_kinds,
                subgoal=self.plan[-1] if self.plan else None,
            )
        if unfinished_note is None and self.plan:
            unfinished_note = self._unfinished_open_corridor_target_note(self.plan[-1], local_kinds)
        return unfinished_note

    def _unreached_task_destination_note(
        self,
        check_output: str,
        local_kinds: Optional[Dict[Tuple[int, int], str]] = None,
    ) -> Optional[str]:
        final_subgoal = self.plan[-1] if self.plan else ""
        budget_note = self._budget_exhausted_unfinished_subgoal_note(final_subgoal, check_output, local_kinds)
        if budget_note is not None:
            return budget_note
        m_away = re.search(
            r"\b(\d+)\s+(?:moves?|steps?|tiles?)\s+(?:away\s+from|north\s+of|south\s+of|east\s+of|west\s+of|short\s+of)\s+"
            r"(?:the\s+)?[^.\n]{0,40}\b(?:door(?:way)?|entrance|center|mart|gym|house|cottage|ladder|stairs|staircase|gatehouse)\b",
            check_output or "",
            re.IGNORECASE,
        )
        if m_away and int(m_away.group(1)) >= 2:
            return f"the player is still {m_away.group(0)} and has not reached the task's destination"
        return None

    def _task_check(self, frame, *, can_continue: bool = True) -> Tuple[bool, str]:
        remaining_calls = max(0, self._max_steps - self._calls)
        local_kinds = self._current_local_kinds()
        unfinished_note = self._continuation_unfinished_note(local_kinds, can_continue=can_continue)
        if can_continue and remaining_calls > 0:
            extra = f" ({unfinished_note}.)" if unfinished_note else ""
            continuation_note = (
                f"\nNote: A continuation replan is available ({remaining_calls} action call(s) remaining in this episode's budget) "
                f"if the task needs further movement steps.{extra}"
            )
        else:
            continuation_note = (
                "\nNote: No further continuation replan will occur in this episode. Judge strictly whether the stages "
                "named in \"Your task\" have already been achieved on screen; do not answer no merely to use remaining "
                "action calls for extra forward movement, and do not answer yes if a specific destination doorway, building "
                "entrance, ladder, or staircase named in \"Your task\" has not yet been reached."
            )
        prompt = self._fill_prompt(PLAYTHROUGH_TASK_CHECK_PROMPT).replace("[CONTINUATION_NOTE]", continuation_note)
        output = self._vlm_call("task_check", texts=prompt, images=[frame])
        summary = (parse_key_value(output, "Summary") or "").strip()
        complete = bool(parse_yes_no(output, "Task complete"))
        if complete and unfinished_note is None:
            unfinished_note = self._unreached_task_destination_note(f"{output}\n{summary}", local_kinds)
        if complete and unfinished_note:
            complete = False
            summary = f"{summary} ({unfinished_note}.)"
        return complete, summary

    def _clarify_target(self, target: str, candidates: Optional[str], frame) -> Optional[str]:
        prompt = (self._fill_prompt(PLAYTHROUGH_CLARIFY_TARGET_PROMPT)
                  .replace("[TARGET]", target)
                  .replace("[CANDIDATES]", candidates or "(the candidates were not listed)"))
        output = self._vlm_call("clarify", texts=prompt, images=[frame])
        clarified = parse_key_value(output, "Target")
        if not clarified or not clarified.strip():
            log_warn(f"Could not parse a clarified target from: {output!r}", self._parameters)
            return None
        return clarified.strip().strip("\"'")

    def _menu_objective(self, instruction: str, frame) -> Tuple[str, bool]:
        self._scan_frame_for_party_move_status(frame)
        state = self._effective_state(frame).name.lower().replace("_", " ")
        hp_line = self._party_hp_block()
        inst_text = f"{instruction}\n({hp_line})" if hp_line else instruction
        prompt = (self._fill_prompt(PLAYTHROUGH_MENU_OBJECTIVE_PROMPT)
                  .replace("[INSTRUCTION]", inst_text)
                  .replace("[AGENT_STATE]", state))
        output = self._vlm_call("menu_objective", texts=prompt, images=[frame])
        objective = parse_key_value(output, "Objective")
        if not objective or not objective.strip():
            log_warn(f"Could not parse a menu objective, using the instruction as given: {output!r}", self._parameters)
            objective = instruction
        return objective.strip().strip("\"'"), bool(parse_yes_no(output, "Start menu"))

    def _tips_text(self, *, for_combat_instructions: Optional[str] = None) -> str:
        tips = list(self._battle_tips)
        active_moves_dict = getattr(self.party_state, "active_move_names", None) or {}
        active_move_set = {
            str(m).strip().upper()
            for m in active_moves_dict.values()
            if m and str(m).strip()
        }
        forgotten_move_set = {
            str(m).strip().upper()
            for m in (getattr(self.party_state, "forgotten_moves", None) or ())
            if m and str(m).strip()
        }
        forgotten_only = {
            fm
            for fm in forgotten_move_set
            if not any(am == fm or am.startswith(fm) or fm.startswith(am) for am in active_move_set)
        }
        bad_moves: set = set()
        if self._ongoing_combat_state:
            for d_key in ("initial_resisted_moves_for_opponent", "initial_immune_moves_for_opponent"):
                for m_val in (self._ongoing_combat_state.get(d_key) or {}).values():
                    if m_val:
                        bad_moves.add(str(m_val).strip().upper())
        has_strong_heal = any(
            is_healing_item_name(it) and (healing_item_restore_amount(it, 999) or 20) > 20
            for it in (self._known_bag_items or ())
        )
        if for_combat_instructions is not None and not re.search(r"\bbide\b", for_combat_instructions, re.IGNORECASE):
            tips = [t for t in tips if not re.search(r"\bbide\b", t, re.IGNORECASE)]

        filtered_tips: List[str] = []
        for tip in tips:
            if forgotten_only and any(
                re.search(rf"\b{re.escape(fm)}\b", tip, re.IGNORECASE)
                for fm in forgotten_only
            ):
                continue
            m_main = re.search(
                r"\buse\s+([A-Z][A-Za-z0-9 -]{2,14}?)\s+as\s+[A-Za-z0-9'’ -]+?\s+main\s+attack\b",
                tip,
                re.IGNORECASE,
            )
            if m_main:
                main_mv = m_main.group(1).strip().upper()
                if any(main_mv == bm or main_mv.startswith(bm) or bm.startswith(main_mv) for bm in (bad_moves | forgotten_only)):
                    continue
                if not re.search(r"\b(?:water|resist|not\s+very\s+effective)\b", tip, re.IGNORECASE):
                    continue
            if for_combat_instructions is not None:
                m_pref = re.search(
                    r"\bprefer\s+([A-Z][A-Za-z0-9 -]{2,14}?)\s+over\s+([A-Z][A-Za-z0-9 -]{2,14}?)\b",
                    tip,
                    re.IGNORECASE,
                )
                if m_pref:
                    pref_move = m_pref.group(1).strip().upper()
                    over_move = m_pref.group(2).strip().upper()
                    if pref_move in bad_moves:
                        continue
                    pos_pref = for_combat_instructions.upper().find(pref_move)
                    pos_over = for_combat_instructions.upper().find(over_move)
                    if pos_over != -1 and (pos_pref == -1 or pos_over < pos_pref):
                        continue
                    if re.search(
                        rf"\bswitch(?:ing)?\s+(?:away\s+)?from\s+{re.escape(pref_move)}\b",
                        for_combat_instructions,
                        re.IGNORECASE,
                    ):
                        continue
                if (has_strong_heal or self._healing_bag_empty) and re.search(
                    r"\b20[-\s]*hp\s+potion\b",
                    tip,
                    re.IGNORECASE,
                ):
                    continue
            filtered_tips.append(tip)
        return "\n".join(f"- {tip}" for tip in filtered_tips)

    MAX_BATTLE_INTRO_SETTLE_TICKS = 16

    def _settle_battle_intro_frame(
        self,
        frame,
        pending_crops: Optional[List[Any]] = None,
    ) -> Tuple[Any, Optional[List[Any]]]:
        crops = list(pending_crops) if pending_crops else []
        for _ in range(self.MAX_BATTLE_INTRO_SETTLE_TICKS):
            if (
                self._env_done()
                or self._agent_state() != AgentState.IN_BATTLE
                or not is_unrevealed_battle_intro_frame(frame)
            ):
                break
            _, frame = self._step_wait_action()
            crop = extract_bottom_dialogue_crop(frame)
            if crop is not None:
                drop_prefix_crops([crop], crops)
        crop = extract_bottom_dialogue_crop(frame)
        if crop is not None:
            drop_prefix_crops([crop], crops)
        return frame, (crops if crops else pending_crops)

    def _deterministic_battle_instructions(
        self,
        frame,
        *,
        pre_battle_dialogue: Optional[str] = None,
        from_move_interruption: bool = False,
    ) -> Optional[str]:
        active_moves = getattr(self.party_state, "active_move_names", None) or {}
        if not active_moves:
            return None
        active_subgoal = getattr(self, "_active_subgoal", None) or ""
        combined_text = " ".join(
            str(part)
            for part in (self._task, self._guidance, active_subgoal, pre_battle_dialogue)
            if part
        )
        if re.search(
            r"\b(?:gym\s+leader|leader|champion|elite\s+four|executive|boss|captain|elder|master|catch|capture)\b",
            combined_text,
            re.IGNORECASE,
        ):
            return None
        zero_slots: set = set()
        zero_names: set = set()
        for entry in (self._zero_pp_moves or ()):
            text = str(entry).strip()
            if not text:
                continue
            m_slot = re.search(r"\bmove\s*([1-4])\b", text, re.IGNORECASE)
            m_name = re.search(r"\(([A-Z0-9 -]+)\)", text)
            name_val = m_name.group(1).strip().upper() if m_name else ""
            if not name_val and not m_slot:
                name_val = text.upper()
            if m_slot:
                zero_slots.add(int(m_slot.group(1)))
            if name_val:
                zero_names.add(name_val)
        non_direct_moves = set(PartyInventoryState.NON_DAMAGING_TM_MOVES) | set(CombatExecutor.NON_DIRECT_DAMAGE_MOVE_NAMES) | {
            "BIDE",
            "METRONOME",
            "COUNTER",
            "MIRROR COAT",
            "FOCUS ENERGY",
            "SUBSTITUTE",
            "REST",
            "RECOVER",
            "SOFTBOILED",
            "MILK DRINK",
            "SYNTHESIS",
            "MORNING SUN",
            "MOONLIGHT",
            "AMNESIA",
            "AGILITY",
            "BARRIER",
            "ACID ARMOR",
            "SWORDS DANCE",
            "MEDITATE",
            "SHARPEN",
            "GROWTH",
            "MINIMIZE",
            "DOUBLE TEAM",
            "REFLECT",
            "LIGHT SCREEN",
            "MIST",
            "SAFEGUARD",
            "HAZE",
            "CONVERSION",
            "TRANSFORM",
            "MIMIC",
            "SKETCH",
            "ENCORE",
            "DISABLE",
            "SPITE",
            "PAIN SPLIT",
            "DESTINY BOND",
            "PERISH SONG",
            "MEAN LOOK",
            "SPIDER WEB",
            "ATTRACT",
            "CONFUSE RAY",
            "SUPERSONIC",
            "SWEET KISS",
            "SWAGGER",
            "THUNDER WAVE",
            "STUN SPORE",
            "GLARE",
            "POISONPOWDER",
            "POISON GAS",
            "TOXIC",
            "SLEEP POWDER",
            "HYPNOSIS",
            "SING",
            "LOVELY KISS",
            "SPORE",
            "LEECH SEED",
        }
        low_power_hm = set(CombatExecutor.LOW_POWER_UTILITY_HM_MOVES)
        move_types = getattr(self.party_state, "active_move_types", None) or {}
        stab_types: set = set()
        for slot, raw_m in active_moves.items():
            _, mt = CombatExecutor.lookup_move_info(raw_m, move_types.get(slot))
            if mt in ("FIRE", "WATER", "GRASS", "ELECTRIC"):
                stab_types.add(mt)
        primary_moves: List[Tuple[int, int, int, str]] = []
        fallback_moves: List[Tuple[int, str]] = []
        for slot in sorted(active_moves):
            m_name = (active_moves.get(slot) or "").strip().upper()
            if not m_name or slot in zero_slots:
                continue
            if any(m_name == zn or m_name.startswith(zn) or zn.startswith(m_name) for zn in zero_names):
                continue
            if m_name in non_direct_moves:
                continue
            if m_name in low_power_hm:
                fallback_moves.append((slot, m_name))
                continue
            bp, m_type = CombatExecutor.lookup_move_info(m_name, move_types.get(slot))
            stab_mult = 1.5 if (m_type in stab_types and m_type != "NORMAL") else 1.0
            eff_power = int(round(bp * stab_mult))
            is_weak_start = 1 if eff_power < 35 else 0
            primary_moves.append((is_weak_start, -eff_power, slot, m_name))
        primary_moves.sort()
        ordered_names = [m_name for _, _, _, m_name in primary_moves] + [m_name for _, m_name in fallback_moves]
        if not ordered_names:
            return None
        best_move = ordered_names[0]
        alt_moves = ordered_names[1:]
        heal_items = [it for it in (self._known_bag_items or ()) if is_healing_item_name(it)]
        heal_clause = ""
        if not self._healing_bag_empty and heal_items:
            best_heal_item = max(
                heal_items,
                key=lambda it: healing_item_restore_amount(it, 999) or 20,
            )
            heal_clause = (
                f", and use {best_heal_item} from the bag only if your active Pokemon's HP drops "
                f"within 1-to-2 hits of fainting"
            )
        if alt_moves:
            alt_str = " or ".join(alt_moves[:2])
            return (
                f"Defeat the trainer's Pokemon using {best_move} "
                f"(or {alt_str} if {best_move} is resisted or runs out of PP){heal_clause}."
            )
        return f"Defeat the trainer's Pokemon using {best_move}{heal_clause}."

    def _battle_instructions(
        self,
        frame,
        *,
        direct_from_free_roam: bool = False,
        pre_battle_dialogue: Optional[str] = None,
        from_move_interruption: bool = False,
    ) -> str:
        if self._agent_state() == AgentState.IN_BATTLE and is_unrevealed_battle_intro_frame(frame):
            frame, _ = self._settle_battle_intro_frame(frame)
        self._scan_frame_for_party_move_status(frame)
        if not direct_from_free_roam:
            det_inst = self._deterministic_battle_instructions(
                frame,
                pre_battle_dialogue=pre_battle_dialogue,
                from_move_interruption=from_move_interruption,
            )
            if det_inst is not None:
                return det_inst
        tips = PLAYTHROUGH_BATTLE_TIPS_BLOCK.replace("[TIPS]", self._tips_text()) if self._battle_tips else ""
        hp_line = self._party_hp_block()
        if hp_line:
            tips = f"\n{hp_line}\n" + tips
        if direct_from_free_roam:
            wild_note = (
                "Note: This battle interrupted overworld movement directly from free roam without any trainer "
                "challenge dialogue, so it is a wild Pokemon encounter (NOT a trainer battle)."
            )
            tips = f"\n{wild_note}\n" + tips
        output = self._vlm_call("battle_instructions",
                                texts=self._fill_prompt(PLAYTHROUGH_BATTLE_INSTRUCTIONS_PROMPT)
                                .replace("[BATTLE_TIPS_BLOCK]", tips),
                                images=[frame])
        instructions = (parse_key_value(output, "Instructions") or "").strip().strip("\"'")
        if not instructions or instructions.lower() == "none":
            return "win the current battle"
        return instructions

    @staticmethod
    def _is_wild_encounter_dialogue(dialogue_text: Optional[str]) -> bool:
        if not dialogue_text:
            return False
        text = " ".join(str(dialogue_text).split())
        if re.search(r"\b(?:wants\s+to\s+(?:fight|battle)|sent\s+out)\b", text, re.IGNORECASE):
            return False
        return bool(re.search(r"\bwild\b.{1,30}\bappeared\b", text, re.IGNORECASE))

    @classmethod
    def _is_wild_encounter_crops(cls, crops: Optional[List[Any]], current_frame=None) -> bool:
        from utils.vlm import cache_lookup_ocr

        if crops:
            cached = [cache_lookup_ocr(c) for c in crops]
            joined = "\n".join(t for t in cached if t)
            if joined and cls._is_wild_encounter_dialogue(joined):
                return True
        for candidate in list(crops or ()) + ([current_frame] if current_frame is not None else []):
            if candidate is None or not hasattr(candidate, "shape"):
                continue
            h = candidate.shape[0]
            if h >= 144:
                row_text = read_tile_text(candidate, 14, 1, 19)
                full_str = "".join(
                    read_tile_text(candidate, 14, tx, tx + 1) or " "
                    for tx in range(1, 19)
                )
            elif h >= 32:
                row_text = read_tile_text(candidate, 1, 0, 18)
                full_str = "".join(
                    read_tile_text(candidate, 1, tx, tx + 1) or " "
                    for tx in range(0, min(18, candidate.shape[1] // 8))
                )
            else:
                continue
            if row_text.startswith("WILD") or (
                row_text == "W" and len(full_str) >= 6 and full_str[0] == "W" and full_str[4] == " " and full_str[5].isalpha()
            ):
                return True
        return False

    def _task_wants_wild_battles(self) -> bool:
        combined = f"{self._task or ''} {self._guidance or ''}"
        if re.search(
            r"\b(?:flee|run(?:\s+away)?)\s+from\s+wild\b|\bavoid\s+wild\b",
            combined,
            re.IGNORECASE,
        ):
            if not re.search(
                r"\b(?:train|grind|level\s+up|farm\s+exp|catch|capture)\b",
                self._task or "",
                re.IGNORECASE,
            ):
                return False
        return bool(
            re.search(
                r"\b(?:train|grind|level\s+up|farm\s+exp|gain\s+(?:exp|levels?)|catch|capture)\b"
                r"|\b(?:fight|battle|defeat)\s+wild\b",
                combined,
                re.IGNORECASE,
            )
        )

    def _active_pokemon_hp_healthy(self, frame=None) -> bool:
        hp = read_battle_hud_hp(frame) if frame is not None else None
        if hp is None:
            hp = self._last_seen_battle_hp
        if hp is None and getattr(self, "party_state", None) is not None:
            hp = getattr(self.party_state, "last_battle_hp", None)
        if hp is None:
            if (
                not self._battles_lost()
                and getattr(self, "party_state", None) is not None
                and getattr(self.party_state, "fought_since_heal", 0) <= 0
            ):
                return True
            return False
        cur_hp, max_hp = hp
        return cur_hp > 0 and max_hp > 0 and (cur_hp * 2 > max_hp)

    def _combat(self, instructions: str, *, counted: bool = True, **executor_kwargs: Any) -> Any:
        tips_str = self._tips_text(for_combat_instructions=instructions) if self._battle_tips else ""
        task = instructions + (f"\nYour battle tips:\n{tips_str}" if tips_str else "")
        if self._zero_pp_moves and "initial_zero_pp_moves" not in executor_kwargs:
            executor_kwargs["initial_zero_pp_moves"] = list(self._zero_pp_moves)
        if (
            self._healing_bag_empty
            and (not self._active_pokemon_status or self._status_heal_bag_empty)
            and "initial_bag_unavailable" not in executor_kwargs
        ):
            executor_kwargs["initial_bag_unavailable"] = True
        if self._ongoing_combat_state:
            for k, v in self._ongoing_combat_state.items():
                executor_kwargs.setdefault(k, v)
        return self.call_executor("combat", task, counted=counted, **executor_kwargs)

    def _record_leg_blocked_moves(self, request: str) -> Dict[Any, Any]:
        exec_blocked = getattr(self.last_executor, "_blocked_at_place", None) or {}
        gmap_now = self._global_map()
        kept_blocked: Dict[Any, List[str]] = {}
        for b_place, b_dirs in exec_blocked.items():
            for b_dir in b_dirs:
                accepted = True
                if gmap_now is not None and isinstance(b_place, tuple) and len(b_place) == 2:
                    try:
                        r_seg, r_pos = gmap_now.resolve(b_place[0], b_place[1])
                        if r_seg == gmap_now.segment:
                            recorded = gmap_now.record_blocked_step(direction=b_dir, source_cell=r_pos)
                            dx, dy = DIRECTIONS.get(b_dir, (0, 0))
                            c_t = gmap_now.segments[r_seg].get((r_pos[0] + dx, r_pos[1] + dy))
                            if recorded is None and (c_t is None or c_t.kind != "occupied"):
                                accepted = False
                    except Exception:  # noqa: BLE001
                        pass
                if not accepted:
                    continue
                kept_blocked.setdefault(b_place, []).append(b_dir)
                detail = f"{request} -> blocked moving {b_dir}"
                dir_list = self._blocked_moves.setdefault(b_place, {}).setdefault(b_dir, [])
                if detail not in dir_list:
                    dir_list.append(detail)
        return kept_blocked

    def _prepare_wild_move_resume(
        self,
        action: str,
        current_task: str,
        leg_start_place: Optional[Tuple[int, Tuple[int, int]]],
        after_place: Optional[Tuple[int, Tuple[int, int]]],
        state_chain: str,
        handled: Dict[str, Any],
        *,
        allow_async_dialogue: bool = False,
        current_argument: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], bool]:
        if (
            not handled.get("succeeded")
            or self._agent_state() != AgentState.FREE_ROAM
            or self._is_in_dialogue()
            or self._battles_lost()
            or self._env_done()
        ):
            return False, None, False
        is_wild_battle_clear = (
            handled.get("reason") == "battle_ended"
            and "in_battle" in state_chain
            and self._is_wild_encounter_dialogue(handled.get("dialogue"))
            and not self._task_wants_wild_battles()
            and self._active_pokemon_hp_healthy()
        )
        active_subgoal = getattr(self, "_active_subgoal", None) or ""
        subgoal_targets_trainer_or_npc = bool(
            re.search(
                r"\b(?:trainer|leader|rival|champion|elite\s+four|executive|boss|grunt|rocket|person|people|npc|clerk|nurse|guard|receptionist|captain|professor|elder|guide|battle|defeat|fight|challenge|talk|speak|interact)\b",
                active_subgoal,
                re.IGNORECASE,
            )
            and not re.search(
                r"\b(?:defeat\s+or\s+run\s+from\s+any|any\s+(?:wild\s+encounters?\s+or\s+)?trainers?\s+(?:blocking|along))\b",
                active_subgoal,
                re.IGNORECASE,
            )
        )
        is_trainer_battle_clear = (
            action in ("MoveOff", "MoveTo")
            and not subgoal_targets_trainer_or_npc
            and handled.get("reason") == "battle_ended"
            and "in_battle" in state_chain
            and not self._is_wild_encounter_dialogue(handled.get("dialogue"))
            and self._active_pokemon_hp_healthy()
            and (not self._active_pokemon_status or self._status_heal_bag_empty)
        )
        is_async_dialogue_clear = (
            allow_async_dialogue
            and handled.get("reason") == "dialogue_cleared"
            and "in_battle" not in state_chain
            and "in_menu" not in state_chain
        )
        if not (is_wild_battle_clear or is_trainer_battle_clear or is_async_dialogue_clear):
            return False, None, False
        if action == "Free":
            resumed_arg = current_argument if current_argument is not None else current_task
            if not resumed_arg:
                return False, None, False
            gmap = self._global_map()
            if gmap is not None and leg_start_place is not None and after_place is not None:
                s_seg, _ = gmap.resolve(leg_start_place[0], leg_start_place[1])
                a_seg, _ = gmap.resolve(after_place[0], after_place[1])
                if s_seg != a_seg:
                    return False, None, True
            return True, resumed_arg, False
        gmap = self._global_map()
        if gmap is None or leg_start_place is None or after_place is None:
            return False, None, False
        s_seg, s_pos = gmap.resolve(leg_start_place[0], leg_start_place[1])
        a_seg, a_pos = gmap.resolve(after_place[0], after_place[1])
        if s_seg != a_seg:
            return False, None, False
        dx = a_pos[0] - s_pos[0]
        dy = a_pos[1] - s_pos[1]
        if action == "MoveOff":
            direction = parse_edge_direction(current_task)
            if direction not in DIRECTIONS:
                return False, None, False
            frame_now = self._current_frame()
            if self._effective_state(frame_now) != AgentState.FREE_ROAM or self._is_in_dialogue(frame_now):
                return False, None, False
            self._perceive(frame_now)
            kinds_now = self._current_local_kinds() or {}
            cells_now = edge_cells(kinds_now, direction)
            if not cells_now:
                return False, None, False
            people_now = self._people_now()
            warps_now = warp_cells(identified=self._identified, global_map=gmap)
            coords = [c for c in parse_all_cells(current_task) if in_bounds(c)]
            if len(coords) == 1 and (dx, dy) != (0, 0):
                old_c = coords[0]
                new_c = (old_c[0] - dx, old_c[1] - dy)
                if (
                    is_on_edge(old_c, direction)
                    and in_bounds(new_c)
                    and is_on_edge(new_c, direction)
                    and new_c in cells_now
                    and shortest_path(kinds_now, (0, 0), [new_c], avoid_cells=warps_now, people=people_now) is not None
                ):
                    return True, f"{direction} via {new_c}", False
            elif len(coords) == 1 and (dx, dy) == (0, 0):
                old_c = coords[0]
                if (
                    old_c in cells_now
                    and shortest_path(kinds_now, (0, 0), [old_c], avoid_cells=warps_now, people=people_now) is not None
                ):
                    return True, current_task, False
            best_c = self._best_open_edge_target(direction, kinds_now)
            if (
                best_c is not None
                and shortest_path(kinds_now, (0, 0), [best_c], avoid_cells=warps_now, people=people_now) is not None
            ):
                return True, f"{direction} via {best_c}", False
            return False, None, False
        if action == "MoveTo":
            coords = [c for c in parse_all_cells(current_task) if in_bounds(c)]
            if len(coords) == 1:
                old_c = coords[0]
                new_c = (old_c[0] - dx, old_c[1] - dy)
                wants_warp = bool(
                    re.search(
                        r"\b(?:ladder|stair(?:s|case)?|door(?:way)?|entrance|exit|elevator|warp)\b",
                        current_task,
                        re.IGNORECASE,
                    )
                )
                if wants_warp:
                    frame_now = self._current_frame()
                    self._perceive(frame_now)
                    kinds_now = self._current_local_kinds() or {}
                    warps_now = warp_cells(identified=self._identified, global_map=gmap) - {(0, 0)}
                    if new_c not in warps_now:
                        nearby_warps = sorted(
                            (
                                abs(wx - new_c[0]) + abs(wy - new_c[1]),
                                abs(wx) + abs(wy),
                                (wx, wy),
                            )
                            for (wx, wy) in warps_now
                            if abs(wx - new_c[0]) + abs(wy - new_c[1]) <= 2
                            and shortest_path(kinds_now, (0, 0), [(wx, wy)], people=self._people_now()) is not None
                        )
                        if nearby_warps:
                            new_c = nearby_warps[0][2]
                        elif new_c == (0, 0):
                            return False, None, False
                if new_c == (0, 0):
                    return False, None, True
                if in_bounds(new_c):
                    pattern = re.compile(rf"\(\s*{old_c[0]}\s*,\s*{old_c[1]}\s*\)")
                    updated = pattern.sub(f"({new_c[0]}, {new_c[1]})", current_task, count=1)
                    return True, updated, False
                return False, None, False
            if (dx, dy) == (0, 0):
                return True, current_task, False
        return False, None, False

    def _battles_lost(self) -> int:
        env_losses = self._env.get_info()["pokemon_core"].get("n_battles_lost", 0) - self._losses_at_start
        gmap = self._global_map()
        map_losses = (len(gmap.defeats) - self._defeats_at_start) if gmap is not None else 0
        return max(env_losses, map_losses)

    def _run_action(self, action: str, argument: Optional[str], frame) -> Tuple[Dict[str, Any], str]:
        tag, _, default_task = ACTIONS[action]
        task = argument or default_task
        if tag in MOVE_TAGS:
            result = self._move(tag, task, counted=True)
            clarifications = 0
            while (action == "MoveTo" and result.get("ambiguous")
                   and clarifications < self.MAX_CLARIFICATIONS):
                clarified = self._clarify_target(task, result["notes"], frame)
                if clarified is None:
                    break
                clarifications += 1
                task = clarified
                result = self._move(tag, task, counted=False)
        elif tag == "interaction":
            before_place = self._current_map_place()
            kinds = cell_kinds(self._identified, getattr(self._env, "ledge_patterns", None),
                               getattr(self._env, "walk_patterns", None), self._people_now(),
                               getattr(self._env, "left_ledge_patterns", None),
                               self._local_blocked_cells(), global_map=self._global_map())
            result = self.call_executor(tag, task, identified=self._identified,
                                        cell_kinds=kinds, people_fn=self._people_now)
            if result.get("dialogue") or result.get("succeeded"):
                after_place = self._current_map_place()
                self._record_interacted_target_places(
                    task,
                    before_place,
                    after_place,
                    from_battle_interruption=(result.get("reason") == "dialogue_ended_in_in_battle"),
                )
        elif tag == "menu":
            task, is_start_menu = self._menu_objective(task, frame)
            result = self.call_executor(tag, task, is_start_menu=is_start_menu)
        elif tag == "combat":
            task = argument or self._battle_instructions(frame)
            result = self._combat(task)
        elif tag == "free":
            task, termination = split_free_argument(task)
            result = self.call_executor(tag, task, termination=termination)
        else:
            result = self.call_executor(tag, task)
        return result, task

    def _move(self, tag: str, task: str, *, counted: bool = True) -> Any:
        kinds = cell_kinds(self._identified, getattr(self._env, "ledge_patterns", None),
                           getattr(self._env, "walk_patterns", None), self._people_now(),
                           getattr(self._env, "left_ledge_patterns", None),
                           self._local_blocked_cells(), global_map=self._global_map())
        return self.call_executor(tag, task, counted=counted, screen_tiles=self._screen_tiles,
                                  cell_kinds=kinds,
                                  identified=self._identified,
                                  people_fn=self._people_now)

    @staticmethod
    def _merge_handled(earlier: Optional[Dict[str, Any]], later: Dict[str, Any]) -> Dict[str, Any]:
        if earlier is None:
            return later
        combined_text = "\n".join(filter(None, [earlier.get("dialogue"), later.get("dialogue")]))
        if combined_text:
            earlier["dialogue"] = combined_text
            later["dialogue"] = combined_text
        earlier["report"].final_state = later["report"].final_state
        earlier["succeeded"] = bool(later.get("succeeded"))
        earlier["code"] = later.get("code")
        earlier["reason"] = later.get("reason")
        if later.get("notes"):
            earlier["notes"] = "\n".join(filter(None, [earlier.get("notes"), later.get("notes")]))
        return earlier

    def _handle_interruption(self, *, dialogue_task: str = "clear the dialogue that interrupted what the player was doing",
                             initial_dialogue_crops: Optional[List[Any]] = None,
                             initial_battle_instructions: Optional[str] = None,
                             from_move_interruption: bool = False) -> Tuple[str, Dict[str, Any]]:
        states_seen: List[str] = []
        combined: Optional[Dict[str, Any]] = None
        pending_crops = list(initial_dialogue_crops) if initial_dialogue_crops else None
        pre_battle_dialogue: Optional[str] = None
        active_battle_instructions: Optional[str] = initial_battle_instructions
        for step_idx in range(self.MAX_INTERRUPTION_CHAIN):
            if self._env_done() or self._battles_lost() or self._total_calls >= self._max_total_calls:
                break
            if self._agent_state() == AgentState.IN_MENU:
                self._settle_menu_state()
            frame = self._current_frame()
            self._scan_frame_for_party_move_status(frame)
            raw_cur_state = self._agent_state()
            state = self._effective_state(frame, raw_state=raw_cur_state)
            if state == AgentState.FREE_ROAM and combined is not None:
                break
            state_label = state.name.lower()
            if not states_seen or states_seen[-1] != state_label:
                states_seen.append(state_label)
            if is_overworld_confirmation_subbox(frame) and is_consequential_confirmation_prompt(
                    frame, getattr(self, "_task", None), getattr(self, "_active_subgoal", None)):
                handled = self.call_executor("free", self.ANSWER_PROMPT_INSTRUCTION,
                                             termination=self.CLEAR_EVENT_TERMINATION, counted=False)
                pending_crops = None
            elif state == AgentState.IN_DIALOGUE or (
                state == AgentState.IN_MENU and is_overworld_confirmation_subbox(frame)
            ):
                task = dialogue_task if step_idx == 0 else "clear the dialogue that followed"
                handled = self.call_executor("dialogue", task, counted=False,
                                             initial_dialogue_crops=pending_crops,
                                             defer_ocr_on_battle=True)
                diag_crops = getattr(self.last_executor, "dialogue_crops", None)
                pending_crops = list(diag_crops) if diag_crops else None
                if handled.get("dialogue"):
                    pre_battle_dialogue = (
                        f"{pre_battle_dialogue}\n{handled['dialogue']}"
                        if pre_battle_dialogue
                        else str(handled["dialogue"])
                    )
            elif state == AgentState.IN_BATTLE:
                if is_unrevealed_battle_intro_frame(frame):
                    frame, pending_crops = self._settle_battle_intro_frame(frame, pending_crops)
                direct_wild_interrupt = bool(
                    from_move_interruption
                    and not pre_battle_dialogue
                    and "in_dialogue" not in states_seen
                )
                is_wild_flee = (
                    (
                        direct_wild_interrupt
                        or self._is_wild_encounter_dialogue(pre_battle_dialogue)
                        or self._is_wild_encounter_crops(pending_crops, frame)
                    )
                    and not self._task_wants_wild_battles()
                    and self._active_pokemon_hp_healthy(frame)
                )
                instructions = (
                    active_battle_instructions
                    if (active_battle_instructions and self._ongoing_combat_state is not None)
                    else (
                        self.WILD_FLEE_INSTRUCTION
                        if is_wild_flee
                        else self._battle_instructions(
                            frame,
                            direct_from_free_roam=direct_wild_interrupt,
                            pre_battle_dialogue=pre_battle_dialogue,
                            from_move_interruption=from_move_interruption,
                        )
                    )
                )
                active_battle_instructions = instructions
                handled = self._combat(
                    instructions,
                    counted=False,
                    initial_dialogue_crops=pending_crops,
                    skip_intro_ocr=is_wild_flee,
                )
                pending_crops = None
            elif state == AgentState.IN_MENU:
                from_battle_menu = bool(
                    active_battle_instructions
                    and (combined is None or combined.get("reason") == "left_battle_to_menu")
                )
                if (
                    from_battle_menu
                    and (is_pack_screen(frame) or is_party_menu_screen(frame))
                    and not is_overworld_pack_menu(frame)
                ):
                    handled = self._combat(
                        active_battle_instructions,
                        counted=False,
                        initial_dialogue_crops=pending_crops,
                    )
                else:
                    if from_battle_menu:
                        hp_line = self._party_hp_block()
                        hp_context = f" ({hp_line})" if hp_line else ""
                        menu_instruction = (
                            f"complete the in-battle menu action for the ongoing battle "
                            f"(active battle instructions: \"{active_battle_instructions}\"){hp_context}"
                        )
                    else:
                        last_ex = self.last_executor
                        last_notes = str(getattr(getattr(last_ex, "report", None), "notes", "") or "")
                        if (
                            bool(getattr(last_ex, "_completed_field_move_rejection", False))
                            or "[Field move failed in menu:" in last_notes
                            or re.search(r"there\s+isn't\s+anything\s+to\s+cut|nothing\s+to\s+cut", last_notes, re.IGNORECASE)
                        ):
                            rej_msg = getattr(last_ex, "_last_field_move_rejection", None) or "There isn't anything to CUT!"
                            menu_instruction = (
                                f"the field move already failed from the current tile with '{rej_msg}' "
                                f"(there is no cuttable obstacle or valid field-move target adjacent to the player); "
                                f"do NOT select the field move or Pokemon again — press B repeatedly to close the submenu, "
                                f"party menu, and Start menu completely back to the overworld"
                            )
                        else:
                            menu_instruction = "deal with the menu that opened while the player was doing something else"
                    objective, is_start_menu = self._menu_objective(menu_instruction, frame)
                    handled = self.call_executor("menu", objective, is_start_menu=is_start_menu, counted=False)
                pending_crops = None
            else:
                handled = self.call_executor("free", self.CLEAR_EVENT_INSTRUCTION,
                                             termination=self.CLEAR_EVENT_TERMINATION, counted=False)
                pending_crops = None
            combined = self._merge_handled(combined, handled)
            if self._env_done() or self._battles_lost():
                break
            if self._agent_state() == AgentState.FREE_ROAM:
                step_before_settle = getattr(getattr(self._env, "_emulator", None), "step_count", None)
                self._settle_free_roam()
                step_after_settle = getattr(getattr(self._env, "_emulator", None), "step_count", None)
                if step_after_settle != step_before_settle and combined is not None:
                    combined["report"].final_state = self._env.get_info()
            next_frame = self._current_frame()
            self._scan_frame_for_party_move_status(next_frame)
            next_state = self._effective_state(next_frame)
            if next_state == AgentState.FREE_ROAM:
                break
            if (
                not handled.get("succeeded")
                and next_state == state
                and handled.get("reason") not in ("left_battle_to_menu", "left_battle_to_dialogue")
                and not (state == AgentState.IN_BATTLE and handled.get("reason") == "out_of_steps")
            ):
                break
        if combined is None:
            frame = self._current_frame()
            state = self._effective_state(frame)
            handled = self.call_executor("free", self.CLEAR_EVENT_INSTRUCTION,
                                         termination=self.CLEAR_EVENT_TERMINATION, counted=False)
            return state.name.lower(), handled
        return " -> ".join(states_seen), combined

    def _note(self, entry: str) -> None:
        self.report.narrative.append(entry)

    def _out_of_calls(self) -> bool:
        return self._calls >= self._max_steps or self._total_calls >= self._max_total_calls

    def _env_done(self) -> bool:
        return bool(self._env._emulator.check_if_done())

    def _step_wait_action(self):
        before = self._current_frame()
        self._env.step_high_level_action(WaitAction)
        return before, self._current_frame()

    def _settle_free_roam(
        self,
        ticks: int = 2,
        max_cutscene_ticks: int = 30,
        post_motion_ticks: int = 5,
        post_warp_banner_ticks: int = 6,
    ) -> None:
        env_settled = getattr(self._env, "_last_settled_step", None)
        if env_settled is not None and (self._last_settled_step is None or env_settled > self._last_settled_step):
            self._last_settled_step = env_settled
        if self._last_settled_step is not None and env_settled is None:
            try:
                self._env._last_settled_step = self._last_settled_step
            except Exception:  # noqa: BLE001
                pass
        settle_overworld_free_roam(
            env=self._env,
            get_state_fn=self._agent_state,
            get_frame_fn=self._current_frame,
            is_done_fn=self._env_done,
            step_wait_fn=self._step_wait_action,
            settle_wait=ticks,
            max_cutscene_wait=max_cutscene_ticks,
            post_motion_wait=post_motion_ticks,
            post_warp_banner_wait=post_warp_banner_ticks,
            include_top_box=True,
            record_dialogue_settled=False,
            respect_last_settled=True,
            settle_menu_fn=lambda: self._settle_menu_state(
                max_cutscene_ticks=max_cutscene_ticks,
                post_motion_ticks=post_motion_ticks,
            ),
        )
        self._last_settled_step = getattr(self._env, "_last_settled_step", self._last_settled_step)

    def _settle_menu_state(self, ticks: int = 1, max_cutscene_ticks: int = 24, post_motion_ticks: int = 4) -> AgentState:
        return settle_overworld_menu_state(
            get_state_fn=self._agent_state,
            get_frame_fn=self._current_frame,
            is_done_fn=self._env_done,
            step_wait_fn=self._step_wait_action,
            min_wait=ticks,
            settle_wait=ticks,
            max_cutscene_wait=max_cutscene_ticks,
            post_motion_wait=post_motion_ticks,
        )

    @staticmethod
    def _dialogue_snippet(handled: Dict[str, Any], limit: int = 160) -> str:
        raw = handled.get("dialogue") or ""
        if not raw:
            return ""
        non_press_lines = [
            ln.strip()
            for ln in str(raw).splitlines()
            if ln.strip() and not ln.strip().lower().startswith("presses:")
        ]
        text = " ".join(" ".join(non_press_lines if non_press_lines else [str(raw)]).split())
        return f": \"{text[:limit]}\"" if text else ""

    def _clear_pending_dialogue(self, attempts: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
        self._sync_dialogue_failure_state()
        if not self._is_in_dialogue() or self._dialogue_clear_failed or self._out_of_calls() or self._env_done():
            return None
        state_chain, handled = self._handle_interruption(dialogue_task="clear the dialogue on screen")
        label = "open dialogue" if state_chain == "in_dialogue" else f"open dialogue ({state_chain})"
        prefix = "Cleared" if handled.get("succeeded") else "Could not clear"
        note = f"{prefix} {label} ({handled['reason']}){self._dialogue_snippet(handled)}"
        self._note(note)
        if attempts is not None:
            attempts.append(note)
        return handled

    def _record_opening_script_forced_warp(
        self,
        before_place: Optional[Tuple[int, Tuple[int, int]]],
        after_place: Optional[Tuple[int, Tuple[int, int]]],
    ) -> None:
        gmap = self._global_map()
        if gmap is None or before_place is None or after_place is None:
            return
        try:
            b_seg, b_pos = gmap.resolve(before_place[0], before_place[1])
            a_seg, a_pos = gmap.resolve(after_place[0], after_place[1])
        except Exception:  # noqa: BLE001
            return
        if b_seg == a_seg:
            return
        is_round_trip_ejection = False
        try:
            if hasattr(gmap, "is_entrance_ejected_segment") and gmap.is_entrance_ejected_segment(b_seg):
                is_round_trip_ejection = True
            elif hasattr(gmap, "is_indoor_building_segment") and gmap.is_indoor_building_segment(b_seg):
                entered_from_a = any(
                    gmap.resolve(wa, (0, 0))[0] == a_seg and gmap.resolve(wb, (0, 0))[0] == b_seg
                    for _, wa, _, wb, _ in getattr(gmap, "warps", ())
                )
                visits_b = gmap.visits[b_seg] if 0 <= b_seg < len(getattr(gmap, "visits", ())) else {}
                visited_pts = [g for g, v in visits_b.items() if v > 0]
                only_at_entrance = bool(visited_pts) and all(abs(x) <= 1 and abs(y) <= 1 for x, y in visited_pts)
                if entered_from_a and only_at_entrance:
                    is_round_trip_ejection = True
        except Exception:  # noqa: BLE001
            is_round_trip_ejection = False
        if not is_round_trip_ejection:
            return
        door_note = ""
        try:
            for d in gmap.reachable_door_list(a_seg):
                if d.get("leads_to") == b_seg:
                    cells = d.get("cells") or ()
                    for gx, gy in cells:
                        rel = (gx - a_pos[0], gy - a_pos[1])
                        if abs(rel[0]) + abs(rel[1]) <= 2:
                            door_note = f" from the doorway at relative {rel} (area coordinate {(gx, gy)})"
                            break
                    if door_note:
                        break
        except Exception:  # noqa: BLE001
            door_note = ""
        move_tag = f"[Area coordinate: {b_pos} -> {a_pos} (entered new area)]"
        eject_note = (
            f"{move_tag} Automatic on-entry script in the starting room forced the player back out to "
            f"area coordinate {a_pos}{door_note} before any action could be taken — that room cannot be "
            f"explored while this automatic script is active; do NOT re-enter that doorway."
        )
        if self.report.narrative:
            self.report.narrative[-1] = f"{self.report.narrative[-1]} — {eject_note}"
        else:
            self._note(eject_note)
        self._opening_forced_warp_note = eject_note

    def _is_inaccessible_opening_forced_warp_task(self) -> bool:
        if not getattr(self, "_opening_forced_warp_note", None):
            return False
        t = self._task or ""
        if re.search(
            r"\b(?:foyer|statue|inside\s+the\s+(?:building|house|gym|room)|before\s+talking\s+to\s+the\s+old\s+man|do\s+not\s+walk\s+onto\s+the\s+south\s+exit\s+mat)\b",
            f"{t} {self._guidance or ''}",
            re.IGNORECASE,
        ) and not re.search(
            r"\b(?:outside|street|around\s+the|next\s+building)\b",
            t,
            re.IGNORECASE,
        ):
            return True
        return False

    def _clear_pending_interruption(self, attempts: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
        self._sync_dialogue_failure_state()
        if self._out_of_calls() or self._env_done():
            return None
        if not (self._is_in_dialogue() or self._effective_state() != AgentState.FREE_ROAM):
            return None
        before_place = self._current_map_place()
        frame = self._current_frame()
        if self._is_in_dialogue(frame) and self._dialogue_clear_failed:
            return None
        self._perceive(frame)
        if self._is_in_dialogue(frame):
            handled = self._clear_pending_dialogue(attempts)
            after_place = self._record_map_stop()
            if self._total_calls <= 2 and not self.plan:
                self._record_opening_script_forced_warp(before_place, after_place)
            return handled
        state_chain, handled = self._handle_interruption()
        prefix = "Cleared" if handled.get("succeeded") else "Could not clear"
        note = f"{prefix} pending {state_chain} ({handled['reason']}){self._dialogue_snippet(handled)}"
        self._note(note)
        if attempts is not None:
            attempts.append(note)
        after_place = self._record_map_stop()
        if self._total_calls <= 2 and not self.plan:
            self._record_opening_script_forced_warp(before_place, after_place)
        return handled

    def _made_new_subgoal_progress(
        self,
        before_place: Optional[Tuple[int, Tuple[int, int]]],
        after_place: Optional[Tuple[int, Tuple[int, int]]],
        subgoal_places: List[Tuple[int, Tuple[int, int]]],
    ) -> bool:
        gmap = self._global_map()
        if gmap is None or before_place is None or after_place is None:
            return False
        b_seg, b_pos = gmap.resolve(before_place[0], before_place[1])
        a_seg, a_pos = gmap.resolve(after_place[0], after_place[1])
        if b_seg != a_seg:
            return True
        if a_pos == b_pos:
            return False
        visited = {gmap.resolve(seg, pos) for seg, pos in subgoal_places}
        return (a_seg, a_pos) not in visited

    MAX_DETERMINISTIC_CORRIDOR_CHAIN = 6
    MAX_DETERMINISTIC_COMPACT_ROOM_CHAIN = 5

    def _record_interacted_target_places(
        self,
        task: Optional[str],
        before_place: Optional[Tuple[int, Tuple[int, int]]],
        after_place: Optional[Tuple[int, Tuple[int, int]]],
        *,
        from_battle_interruption: bool = False,
    ) -> None:
        interacted_places = getattr(self, "_interacted_places", None)
        if interacted_places is None:
            interacted_places = set()
            self._interacted_places = interacted_places
        added = False
        interact_dir = getattr(self.last_executor, "_last_interact_direction", None) or getattr(self._env, "facing", None)
        if after_place is not None and interact_dir in DIRECTIONS:
            dx_f, dy_f = DIRECTIONS[interact_dir]
            interacted_places.add((after_place[0], (after_place[1][0] + dx_f, after_place[1][1] + dy_f)))
            added = True
        if before_place is not None and not (
            from_battle_interruption and re.search(r"\b(?:item|ball)\b", task or "", re.IGNORECASE)
        ):
            for dx, dy in parse_all_cells(task or ""):
                target_pos = (before_place[1][0] + dx, before_place[1][1] + dy)
                if after_place is None or target_pos != after_place[1]:
                    interacted_places.add((before_place[0], target_pos))
                    added = True
        if not added and after_place is not None and not from_battle_interruption:
            interacted_places.add(after_place)

    def _on_screen_item_cells(
        self,
        identified: Optional[Dict[Any, Any]],
        *,
        gmap: Optional[Any] = None,
        seg: Optional[int] = None,
        pos: Optional[Tuple[int, int]] = None,
        people: Optional[Dict[Tuple[int, int], str]] = None,
        interacted_here: Optional[set] = None,
    ) -> set:
        from execution.perception.pokemon.navigation import OVERHANG_TOP_TAGS
        from execution.perception.pokemon.tiles import (
            _quarter_tag_map,
            is_player_overhang_floor_cell,
            is_walkable_seating_cell,
        )

        out: set = set()
        if identified:
            quarter_tags, quarter_descriptions, quarter_images = _quarter_tag_map(identified)
            player_overhang_cells = {
                cell
                for cell in quarter_tags
                if is_player_overhang_floor_cell(
                    cell, quarter_tags, quarter_descriptions, quarter_images=quarter_images
                )
            }
            seating_floor_cells = {
                cell
                for cell in quarter_tags
                if is_walkable_seating_cell(cell, quarter_tags, quarter_descriptions)
            }
            for cell, cell_q in quarter_tags.items():
                if cell == (0, 0) or not in_bounds(cell) or cell in seating_floor_cells:
                    continue
                valid_q_tags = [
                    tag
                    for q, tag in cell_q.items()
                    if not (cell in player_overhang_cells and q in ("bottom_left", "bottom_right") and tag in OVERHANG_TOP_TAGS)
                ]
                if "item" in valid_q_tags and "npc" not in valid_q_tags:
                    out.add(cell)
        if gmap is not None and seg is not None and pos is not None and 0 <= seg < len(gmap.segments):
            seg_cells = gmap.segments[seg]
            tile_lookup = getattr(gmap, "_tile_lookup", None) or {}
            for (gx, gy), mc in seg_cells.items():
                if "item" not in (getattr(mc, "tags", None) or ()):
                    continue
                if tile_lookup and getattr(mc, "hashes", None):
                    q_tags = [
                        gmap._normalized_tile_tag(h, tile_lookup.get(h))
                        for h in mc.hashes
                        if h is not None
                    ]
                    if "npc" in q_tags:
                        continue
                rel = (gx - pos[0], gy - pos[1])
                if rel != (0, 0) and in_bounds(rel):
                    out.add(rel)
        if not out:
            return out
        inspected_signs: set = set()
        if gmap is not None and seg is not None:
            npc_reg = getattr(gmap, "_npcs", None) or getattr(self._env, "_npcs", None)
            if npc_reg is not None:
                for sign in (getattr(npc_reg, "signs", None) or {}).values():
                    try:
                        r_s, r_sq = gmap.resolve(sign.segment, sign.square)
                        if r_s == seg:
                            inspected_signs.add(r_sq)
                    except Exception:  # noqa: BLE001
                        pass
        filtered: set = set()
        for rel in out:
            lbl = str((people or {}).get(rel) or "")
            if lbl.startswith("sign:"):
                continue
            if pos is not None:
                abs_c = (pos[0] + rel[0], pos[1] + rel[1])
                if interacted_here and abs_c in interacted_here:
                    continue
                if abs_c in inspected_signs:
                    continue
            filtered.add(rel)
        return filtered

    @staticmethod
    def _normalize_ascii_text(text: Optional[str]) -> str:
        import unicodedata

        return unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii").lower()

    @staticmethod
    def _is_portal_entry_subgoal(sg: Optional[str]) -> bool:
        if not sg:
            return False
        if re.search(
            r"\buntil\b[^.]*\b(?:visible|in\s+view|on\s+screen|comes?\s+into\s+view)\b",
            sg,
            re.IGNORECASE,
        ):
            return False
        return bool(
            re.search(
                r"\b(?:enter(?:ed|ing)?|exited|left\s+the\s+(?:building|gatehouse|hall|room|cabin|house|shop|kitchen|mart|center|gym)"
                r"|step(?:ped|ping)?\s+(?:inside|through|out|into|onto\s+(?:the\s+|an?\s+|that\s+)?(?:[a-z0-9_-]+\s+){0,3}(?:stair(?:s|case)?|door(?:way)?|exit|entrance|mat|ladder|warp))"
                r"|climb(?:ed|ing)?\s+(?:up|down|the\s+|onto\s+)?(?:stair(?:s|case)?|ladder)"
                r"|transition(?:ed|ing)?\s+(?:into|to)"
                r"|to\s+enter\s+(?:the\s+|an?\s+)?(?:next\s+)?(?:area|floor|room|cabin|building|hallway|corridor|door(?:way)?|stair(?:s|case)?))\b",
                sg,
                re.IGNORECASE,
            )
        )

    @staticmethod
    def _is_corridor_reveal_subgoal(sg: Optional[str]) -> bool:
        if not sg or PokemonPlayThroughSupervisor._is_portal_entry_subgoal(sg):
            return False
        return bool(
            re.search(
                r"\b(?:reveal(?:ed|ing)?|explor(?:e|ed|ing)|uncover(?:ed|ing)?)\b[^.]*\b(?:edges?|corridors?|hallways?|sections?|floor|area)\b",
                sg,
                re.IGNORECASE,
            )
        )

    @staticmethod
    def _is_pure_movement_subgoal(sg: Optional[str]) -> bool:
        if not sg or PokemonPlayThroughSupervisor._is_portal_entry_subgoal(sg):
            return False
        if re.search(
            r"\b(?:entered|stepped\s+(?:inside|through|onto\s+the\s+exit)|is\s+inside|is\s+outside|exited"
            r"|talk(?:ed|ing)?|speak(?:ing)?|spoke|interact(?:ed|ing)?|heal(?:ed|ing)?|battle[ds]?|defeat(?:ed)?"
            r"|open(?:ed)?\s+the\s+(?:start\s+)?menu|pick(?:ed)?\s+up|obtained|used\s+a\s+potion)\b",
            sg,
            re.IGNORECASE,
        ):
            return False
        return bool(
            re.search(
                r"\b(?:walk(?:ed|ing)?|step(?:ped|ping)?|mov(?:ed|ing)?|continu(?:ed|ing)?|follow(?:ed|ing)?"
                r"|head(?:ed|ing)?|jump(?:ed|ing)?|pass(?:ed|ing)?|reached|visible|in\s+view"
                r"|stand(?:ing)?\s+(?:at|in|on|below|above|beside|near)|reveal(?:ed|ing)?|uncover(?:ed|ing)?)\b",
                sg,
                re.IGNORECASE,
            )
        )

    def _movement_subgoal_window(self, subgoal: str, subgoal_index: int) -> Tuple[str, int]:
        parts = [subgoal or ""]
        end_idx = subgoal_index
        if self.plan and self._is_pure_movement_subgoal(subgoal):
            while end_idx + 1 < len(self.plan) and self._is_pure_movement_subgoal(self.plan[end_idx + 1]):
                end_idx += 1
                parts.append(self.plan[end_idx])
        return " ".join(p for p in parts if p), end_idx

    def _forward_movement_subgoal_window(
        self,
        subgoal: str,
        subgoal_index: int,
    ) -> Tuple[str, int, int, str]:
        if not self.plan or not (0 <= subgoal_index < len(self.plan)):
            text, end_idx = self._movement_subgoal_window(subgoal, subgoal_index)
            return text, subgoal_index, end_idx, (subgoal or "")
        cur_sg = self.plan[subgoal_index] or subgoal or ""
        if self._is_pure_movement_subgoal(cur_sg) or self._is_portal_entry_subgoal(cur_sg):
            text, end_idx = self._movement_subgoal_window(cur_sg, subgoal_index)
            return text, subgoal_index, end_idx, cur_sg
        for cand_idx in range(subgoal_index + 1, len(self.plan)):
            cand_sg = self.plan[cand_idx] or ""
            if self._is_pure_movement_subgoal(cand_sg) or self._is_portal_entry_subgoal(cand_sg):
                text, end_idx = self._movement_subgoal_window(cand_sg, cand_idx)
                return text, cand_idx, end_idx, cand_sg
        text, end_idx = self._movement_subgoal_window(cur_sg, subgoal_index)
        return text, subgoal_index, end_idx, cur_sg

    @classmethod
    def _is_pure_warp_or_exit_subgoal(cls, subgoal: Optional[str]) -> bool:
        if not subgoal or not (cls._is_returning_exit_subgoal(subgoal) or cls._is_portal_entry_subgoal(subgoal)):
            return False
        if re.search(
            r"\b(?:and\s+(?:then\s+)?|,?\s*then\s+)(?:talk(?:ed|ing)?|speak(?:ing)?|spoke|interact(?:ed|ing)?|read|check(?:ed|ing)?|inspect(?:ed|ing)?|battle[ds]?|defeat(?:ed)?|buy|purchase|heal(?:ed|ing)?|open(?:ed)?|collect(?:ed|ing)?|pick(?:ed|ing)?\s+up)\b",
            subgoal,
            re.IGNORECASE,
        ):
            return False
        return True

    GENERIC_PLACE_WORDS = frozenset(("area", "areas", "floor", "room", "house", "building", "town", "city",
                                     "route", "road", "outdoors", "outside", "inside", "indoors", "unnamed",
                                     "north", "south", "east", "west", "from", "with", "near", "that", "this"))

    def _try_deterministic_warp_completion(
        self,
        *,
        subgoal: str,
        subgoal_index: int,
        action: str,
        request: str,
        result: Dict[str, Any],
        before_place: Optional[Tuple[int, Tuple[int, int]]],
        after_place: Optional[Tuple[int, Tuple[int, int]]],
    ) -> Optional[Tuple[str, int]]:
        if not result.get("succeeded"):
            return None
        if action not in ("MoveTo", "MoveOff", "Free"):
            return None
        if not self._is_pure_warp_or_exit_subgoal(subgoal):
            return None
        if before_place is None or after_place is None:
            return None
        gmap = self._global_map()
        if gmap is not None:
            b_seg, b_pos = gmap.resolve(before_place[0], before_place[1])
            a_seg, a_pos = gmap.resolve(after_place[0], after_place[1])
            from_label = gmap.area_label(b_seg, b_pos)
            to_label = gmap.area_label(a_seg, a_pos)
        else:
            b_seg, b_pos = before_place
            a_seg, a_pos = after_place
            from_label = f"area #{b_seg}"
            to_label = f"area #{a_seg}"
        if b_seg == a_seg:
            return None
        if self._is_returning_exit_subgoal(subgoal):
            arrived_as_asked = gmap is not None and getattr(gmap.info(a_seg), "kind", None) == "outdoors"
        else:
            named = set(re.findall(r"[a-zé]{4,}", to_label.lower())) - self.GENERIC_PLACE_WORDS
            arrived_as_asked = any(word in subgoal.lower() for word in named) or (
                not named and bool(re.search(r"\b(?:outdoor|outside|beyond|next\s+(?:room|floor|area)|inside)\b", subgoal, re.IGNORECASE))
            )
        if not arrived_as_asked:
            return None
        after_frame = self._current_frame()
        if self._effective_state(after_frame) != AgentState.FREE_ROAM or self._is_in_dialogue(after_frame):
            return None
        self._perceive(after_frame)
        if self._is_returning_exit_subgoal(subgoal):
            summary = (
                f"The player exited {from_label} from {b_pos} and arrived in {to_label} at area coordinate {a_pos} "
                f"({request}), completing the exit subgoal."
            )
        else:
            summary = (
                f"The player transitioned from {from_label} at {b_pos} into {to_label} at area coordinate {a_pos} "
                f"({request}), completing the warp subgoal."
            )
        return summary, subgoal_index

    @staticmethod
    def _is_returning_exit_subgoal(subgoal: Optional[str]) -> bool:
        if not subgoal:
            return False
        has_front_exit = bool(
            re.search(
                r"\b(?:exit\s+mat|entrance\s+mat|south(?:ern)?\s+exit|front\s+(?:exit|entrance)"
                r"|leave\s+the\s+(?:house|room|building|shop|cabin)"
                r"|return(?:ed)?\s+(?:outside|to\s+the\s+corridor|back\s+to)"
                r"|back\s+(?:outside|to\s+the\s+corridor)"
                r"|exited\s+(?:through\s+the\s+(?:front\s+|south(?:ern)?\s+)?(?:exit|entrance)\s+mat|the\s+(?:house|room|building|shop|cabin)))\b",
                subgoal,
                re.IGNORECASE,
            )
        )
        if not has_front_exit:
            return False
        if re.search(
            r"\b(?:north\s+wall|back\s+door|unentered|upstairs|downstairs)\b",
            subgoal,
            re.IGNORECASE,
        ):
            return False
        if re.search(r"\bstair(?:s|case)?\b", subgoal, re.IGNORECASE) and not re.search(
            r"\b(?:or\b[^.]*\b(?:back\s+outside|front\s+(?:entrance|exit)|south\s+(?:entrance|exit)|(?:entrance|exit)\s+mat)|if\s+it\s+is\s+a\s+(?:small\s+)?single[-\s]+room)\b",
            subgoal,
            re.IGNORECASE,
        ):
            return False
        return True

    def _auto_small_building_traversal_or_exit_subgoal(self) -> Optional[str]:
        if (
            getattr(self, "_auto_appended_small_building_exit", False)
            or self._out_of_calls()
            or self._env_done()
            or max(0, self._max_steps - self._calls) < 1
            or self._agent_state() != AgentState.FREE_ROAM
            or self._is_in_dialogue()
        ):
            return None
        gmap = self._global_map()
        place = self._current_map_place()
        if gmap is None or place is None or self._start_place is None:
            return None
        cur_seg, cur_pos = place
        s_seg, _ = gmap.resolve(self._start_place[0], self._start_place[1])
        if cur_seg == s_seg:
            return None
        is_indoor = (
            gmap.is_indoor_building_segment(cur_seg)
            if hasattr(gmap, "is_indoor_building_segment")
            else (gmap.info(cur_seg).kind == "building")
        )
        if not is_indoor:
            return None
        interacted_here_count = 0
        for p_seg, p_pos in getattr(self, "_interacted_places", ()):
            try:
                if gmap.resolve(p_seg, p_pos)[0] == cur_seg:
                    interacted_here_count += 1
            except Exception:  # noqa: BLE001
                pass
        completed_1door = (
            hasattr(gmap, "is_completed_single_door_room")
            and gmap.is_completed_single_door_room(
                cur_seg,
                extra_interacted_count=interacted_here_count,
            )
        )
        if not completed_1door and max(0, self._max_steps - self._calls) < 2:
            return None
        if gmap.frontier(cur_seg) and not completed_1door:
            return None
        if not completed_1door and hasattr(gmap, "is_compact_enclosed_room") and not gmap.is_compact_enclosed_room(cur_seg):
            return None
        seg_cells = gmap.segments[cur_seg] if 0 <= cur_seg < len(gmap.segments) else {}
        walk_cells = [g for g, mc in seg_cells.items() if mc.kind == WALKABLE]
        max_walk_cells = 90 if completed_1door else 64
        if not walk_cells or len(walk_cells) > max_walk_cells:
            return None
        w_xmin, w_xmax = min(g[0] for g in walk_cells), max(g[0] for g in walk_cells)
        w_ymin, w_ymax = min(g[1] for g in walk_cells), max(g[1] for g in walk_cells)
        max_w_height = 12 if completed_1door else 8
        if (w_xmax - w_xmin + 1) > 10 or (w_ymax - w_ymin + 1) > max_w_height:
            return None
        doors_here = gmap.reachable_door_list(cur_seg)
        unentered_doors = [d for d in doors_here if d.get("leads_to") is None and d.get("cells")]
        entered_doors = [
            d for d in doors_here
            if d.get("leads_to") is not None and gmap.resolve(d["leads_to"], (0, 0))[0] == s_seg and d.get("cells")
        ]
        other_entered_doors = [
            d for d in doors_here
            if d.get("leads_to") is not None and gmap.resolve(d["leads_to"], (0, 0))[0] != s_seg and d.get("cells")
        ]
        if len(doors_here) == 2 and len(unentered_doors) == 0 and not other_entered_doors and len(entered_doors) == 2:
            d0_dist = min(abs(c[0] - cur_pos[0]) + abs(c[1] - cur_pos[1]) for c in entered_doors[0]["cells"])
            d1_dist = min(abs(c[0] - cur_pos[0]) + abs(c[1] - cur_pos[1]) for c in entered_doors[1]["cells"])
            if d0_dist != d1_dist:
                other_entered_doors = [entered_doors[1] if d0_dist < d1_dist else entered_doors[0]]
        is_traversed_two_door_connector = (
            len(doors_here) == 2 and len(unentered_doors) == 0 and len(other_entered_doors) == 1
        )
        interacted_here: set = set()
        for p_seg, p_pos in getattr(self, "_interacted_places", ()):
            try:
                r_seg, r_pos = gmap.resolve(p_seg, p_pos)
                if r_seg == cur_seg:
                    interacted_here.add(r_pos)
            except Exception:  # noqa: BLE001
                pass
        npc_reg = getattr(gmap, "_npcs", None) or getattr(self._env, "_npcs", None)
        if not is_traversed_two_door_connector:
            if npc_reg is not None and hasattr(npc_reg, "map_people"):
                try:
                    marks = list(npc_reg.map_people(gmap, cur_seg))
                except Exception:  # noqa: BLE001
                    marks = []
                if len(marks) > 2:
                    return None
                talked_squares = {m.square for m in marks if getattr(m, "talked", "no") != "no"} | interacted_here
                for m in marks:
                    if getattr(m, "talked", "no") != "no":
                        continue
                    if not any(abs(m.square[0] - ts[0]) + abs(m.square[1] - ts[1]) <= 1 for ts in talked_squares):
                        return None
            elif not interacted_here:
                return None
        if not interacted_here and not is_traversed_two_door_connector:
            return None
        if len(doors_here) == 2 and len(unentered_doors) == 0 and len(other_entered_doors) == 1:
            target_cell = min(
                other_entered_doors[0]["cells"],
                key=lambda c: abs(c[0] - cur_pos[0]) + abs(c[1] - cur_pos[1]),
            )
            rel_c = (target_cell[0] - cur_pos[0], target_cell[1] - cur_pos[1])
            self._auto_appended_small_building_exit = True
            return (
                f"The player has walked across the room to the outgoing doorway at {rel_c} "
                f"(area coordinate {target_cell}) and exited into the area beyond."
            )
        if len(doors_here) == 2 and len(unentered_doors) == 1:
            target_cell = min(
                unentered_doors[0]["cells"],
                key=lambda c: abs(c[0] - cur_pos[0]) + abs(c[1] - cur_pos[1]),
            )
            rel_c = (target_cell[0] - cur_pos[0], target_cell[1] - cur_pos[1])
            mc = seg_cells.get(target_cell)
            is_stairs = mc is not None and "staircase" in getattr(mc, "tags", ())
            is_perim_mat = (
                hasattr(gmap, "is_perimeter_exit_mat_door")
                and gmap.is_perimeter_exit_mat_door(unentered_doors[0], segment=cur_seg)
            )
            if is_perim_mat and not is_stairs:
                self._auto_appended_small_building_exit = True
                return (
                    f"The player has walked to the exit mat at {rel_c} "
                    f"(area coordinate {target_cell}) and exited the building back outside."
                )
            portal_word = "staircase" if is_stairs else "outgoing doorway"
            self._auto_appended_small_building_exit = True
            return (
                f"The player has walked to the unentered {portal_word} at {rel_c} "
                f"(area coordinate {target_cell}) and stepped onto it to enter the area beyond."
            )
        if (
            len(doors_here) == 1
            and (
                (len(unentered_doors) == 0 and len(entered_doors) == 1)
                or (
                    len(unentered_doors) == 1
                    and hasattr(gmap, "is_perimeter_exit_mat_door")
                    and gmap.is_perimeter_exit_mat_door(unentered_doors[0], segment=cur_seg)
                )
            )
        ):
            if re.search(r"\b(?:buy|purchase|shop|mart|heal|nurse|pc|computer)\b", self._task or "", re.IGNORECASE):
                return None
            sole_exit_door = entered_doors[0] if entered_doors else unentered_doors[0]
            target_cell = min(
                sole_exit_door["cells"],
                key=lambda c: abs(c[0] - cur_pos[0]) + abs(c[1] - cur_pos[1]),
            )
            rel_c = (target_cell[0] - cur_pos[0], target_cell[1] - cur_pos[1])
            self._auto_appended_small_building_exit = True
            return (
                f"The player has walked to the exit mat at {rel_c} "
                f"(area coordinate {target_cell}) and exited the building back outside."
            )
        return None

    def _should_stop_before_returning_exit_subgoal(self, subgoal: str, subgoal_index: int) -> Optional[str]:
        if self._total_calls <= 0 or subgoal_index <= 0 or not self._is_returning_exit_subgoal(subgoal):
            return None
        gmap = self._global_map()
        if gmap is None or self._start_place is None:
            return None
        cur_seg, cur_pos = gmap.resolve(gmap.segment, gmap.pos)
        is_indoor = (
            gmap.is_indoor_building_segment(cur_seg)
            if hasattr(gmap, "is_indoor_building_segment")
            else (gmap.info(cur_seg).kind not in ("outdoors", "cave"))
        )
        if not is_indoor:
            return None
        unentered_doors = [
            d for d in gmap.reachable_door_list(cur_seg)
            if d.get("leads_to") is None and d.get("cells")
        ]
        if unentered_doors and 0 <= cur_seg < len(gmap.segments):
            seg_cells_now = gmap.segments[cur_seg]
            subgoal_coords = set(parse_all_cells(subgoal))
            subgoal_abs_coords = (
                subgoal_coords
                | {(cur_pos[0] + dx, cur_pos[1] + dy) for dx, dy in subgoal_coords}
            )
            filtered_unentered = []
            for d in unentered_doors:
                d_cells = d["cells"]
                if subgoal_abs_coords and any(c in subgoal_abs_coords for c in d_cells):
                    continue
                if hasattr(gmap, "is_perimeter_exit_mat_door") and gmap.is_perimeter_exit_mat_door(d, segment=cur_seg):
                    continue
                if all(
                    (mc := seg_cells_now.get(c)) is not None
                    and "entrance" in (mc.tags or ())
                    and "staircase" not in (mc.tags or ())
                    and (
                        (seg_cells_now.get((c[0], c[1] - 1)) is not None and seg_cells_now[(c[0], c[1] - 1)].kind == BLOCKED)
                        or not any(
                            getattr(c_mc, "kind", None) == WALKABLE and cy < c[1]
                            for (_, cy), c_mc in seg_cells_now.items()
                        )
                    )
                    for c in d_cells
                ):
                    continue
                filtered_unentered.append(d)
            unentered_doors = filtered_unentered
        if unentered_doors:
            door_cell = unentered_doors[0]["cells"][0]
            return (
                f"An unentered interior doorway/staircase is present in this room at area coordinate {door_cell}; "
                f"stopping before exiting through the entrance mat so the unentered doorway/staircase can be explored next."
            )
        is_conditional_single_room_exit = bool(
            re.search(
                r"\b(?:if\s+(?:it\s+is|the\s+building\s+is|there\s+are\s+no)|single[-\s]+room\s+house)\b",
                f"{subgoal} {self._task or ''}",
                re.IGNORECASE,
            )
        )
        frontiers = gmap.frontier(cur_seg)
        untalked_n = (
            gmap._unexplored_indoor_people_count(cur_seg)
            if hasattr(gmap, "_unexplored_indoor_people_count")
            else 0
        )
        seg_cells = gmap.segments[cur_seg] if 0 <= cur_seg < len(gmap.segments) else {}
        walk_cells = [
            g for g, mc in seg_cells.items()
            if mc.kind == WALKABLE
            and not (
                mc.pixels is not None
                and int(mc.pixels.max()) <= 60
                and int(mc.pixels.min()) == int(mc.pixels.max())
            )
        ]
        w_width = (max(g[0] for g in walk_cells) - min(g[0] for g in walk_cells) + 1) if walk_cells else 0
        w_height = (max(g[1] for g in walk_cells) - min(g[1] for g in walk_cells) + 1) if walk_cells else 0
        not_compact = (
            hasattr(gmap, "is_compact_enclosed_room") and not gmap.is_compact_enclosed_room(cur_seg)
        )
        is_larger_multi_npc_room = (not_compact or w_width > 10 or w_height > 8 or len(frontiers) > 10 or untalked_n >= 2)
        started_outdoors = False
        try:
            s_seg, _ = gmap.resolve(self._start_place[0], self._start_place[1])
            started_outdoors = (s_seg != cur_seg and gmap.info(s_seg).kind == "outdoors")
        except Exception:  # noqa: BLE001
            started_outdoors = False
        if not is_conditional_single_room_exit and not (started_outdoors and is_larger_multi_npc_room):
            return None
        if is_larger_multi_npc_room and (frontiers or untalked_n > 0):
            return (
                f"This building is a larger multi-NPC interior ({len(frontiers)} unexplored edge square(s) and "
                f"{untalked_n} untalked-to person/people remaining inside) rather than a simple single-room house; "
                f"stopping before exiting through the entrance mat so the rest of the room and its occupants can be explored next."
            )
        return None

    def _maybe_insert_untalked_room_npc_before_exit(self, subgoal_index: int) -> bool:
        if (
            self._total_calls <= 0
            or subgoal_index <= 0
            or subgoal_index >= len(self.plan)
            or self._out_of_calls()
            or self._env_done()
        ):
            return False
        subgoal = self.plan[subgoal_index]
        if not self._is_returning_exit_subgoal(subgoal):
            return False
        if self._should_stop_before_returning_exit_subgoal(subgoal, subgoal_index) is not None:
            return False
        if not re.search(
            r"\b(?:talk|speak|person|people|clerk|resident|reveal|explore)\b",
            self._task or "",
            re.IGNORECASE,
        ) or re.search(
            r"\b(?:heal|pok[eé]mon\s+center|nurse)\b",
            self._task or "",
            re.IGNORECASE,
        ) or (
            re.search(r"\b(?:buy|purchase|sell|shop|mart)\b", self._task or "", re.IGNORECASE)
            and not re.search(
                r"\b(?:everyone|all\s+(?:the\s+)?(?:people|occupants|residents|customers|shoppers)|customers?|shoppers?|patrons?)\b",
                self._task or "",
                re.IGNORECASE,
            )
        ):
            return False
        gmap = self._global_map()
        if gmap is None or self._start_place is None:
            return False
        cur_seg, cur_pos = gmap.resolve(gmap.segment, gmap.pos)
        is_indoor = (
            gmap.is_indoor_building_segment(cur_seg)
            if hasattr(gmap, "is_indoor_building_segment")
            else (gmap.info(cur_seg).kind not in ("outdoors", "cave"))
        )
        if not is_indoor:
            return False
        auto_inserted = getattr(self, "_auto_inserted_room_npcs", None)
        if auto_inserted is None:
            auto_inserted = set()
            self._auto_inserted_room_npcs = auto_inserted
        if len(auto_inserted) >= 2:
            return False
        npc_reg = getattr(gmap, "_npcs", None) or getattr(self._env, "_npcs", None)
        if npc_reg is None or not hasattr(npc_reg, "map_people"):
            return False
        try:
            marks = list(npc_reg.map_people(gmap, cur_seg))
        except Exception:  # noqa: BLE001
            return False
        if not marks:
            return False
        interacted_here: set = set()
        for s_seg, s_pos in getattr(self, "_interacted_places", ()):
            try:
                r_seg, r_pos = gmap.resolve(s_seg, s_pos)
                if r_seg == cur_seg:
                    interacted_here.add(r_pos)
            except Exception:  # noqa: BLE001
                pass
        talked_squares = {m.square for m in marks if getattr(m, "talked", "no") != "no"} | interacted_here
        if (
            len(talked_squares) >= 3
            and len(gmap.reachable_door_list(cur_seg)) <= 1
            and "gym" not in (gmap.info(cur_seg).name or "").lower()
        ):
            return False
        from execution.strategist.pokemon.global_map.routes import path_in_segment, walked_squares

        walked = walked_squares(gmap, cur_seg)
        seg_cells = gmap.segments[cur_seg]
        seg_blocked = self._current_segment_blocked_moves()
        best_cand = None
        for m in marks:
            if getattr(m, "talked", "no") != "no":
                continue
            sq = m.square
            if sq in auto_inserted:
                continue
            if any(abs(sq[0] - ts[0]) + abs(sq[1] - ts[1]) <= 1 for ts in talked_squares):
                continue
            adj_cells = [
                (sq[0] + dx, sq[1] + dy)
                for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0))
                if seg_cells.get((sq[0] + dx, sq[1] + dy)) is not None
                and seg_cells[(sq[0] + dx, sq[1] + dy)].kind == WALKABLE
            ]
            if not adj_cells:
                adj_cells = [
                    (sq[0] + 2 * dx, sq[1] + 2 * dy)
                    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0))
                    if seg_cells.get((sq[0] + 2 * dx, sq[1] + 2 * dy)) is not None
                    and seg_cells[(sq[0] + 2 * dx, sq[1] + 2 * dy)].kind == WALKABLE
                ]
            for adj in adj_cells:
                found = path_in_segment(gmap, cur_seg, cur_pos, adj, walked, blocked_moves=seg_blocked)
                if found is not None:
                    cand = (found[0], sq, adj)
                    if best_cand is None or cand[0] < best_cand[0]:
                        best_cand = cand
        if best_cand is None:
            return False
        _, sq, adj_cell = best_cand
        auto_inserted.add(sq)
        rel_npc = (sq[0] - cur_pos[0], sq[1] - cur_pos[1])
        rel_adj = (adj_cell[0] - cur_pos[0], adj_cell[1] - cur_pos[1])
        people_now = self._people_now() or {}
        if rel_npc in people_now:
            new_sg = (
                f"The player has talked to the untalked-to person at {rel_npc} "
                f"(area coordinate {sq}) and finished their dialogue."
            )
        elif in_bounds(rel_adj):
            new_sg = (
                f"The player has walked to area coordinate {adj_cell} (at {rel_adj} on the current screen) "
                f"to bring the untalked-to person at area coordinate {sq} into view, talked to them, "
                f"and finished their dialogue."
            )
        else:
            new_sg = (
                f"The player has walked to area coordinate {adj_cell} adjacent to the untalked-to person "
                f"at area coordinate {sq}, talked to them, and finished their dialogue."
            )
        self.plan.insert(subgoal_index, new_sg)
        return True

    def _projected_route_destination_info(
        self,
        gmap,
        a_seg: int,
        a_pos: Tuple[int, int],
        after_kinds: Dict[Tuple[int, int], str],
        after_people: Optional[Dict[Tuple[int, int], str]],
        subgoal: str,
        *,
        b_pos: Optional[Tuple[int, int]] = None,
        subgoal_index: int = 0,
    ) -> Tuple[Optional[str], int, bool]:
        from execution.strategist.pokemon.global_map.routes import _snap, path_in_segment, walked_squares
        from execution.strategist.pokemon.global_map.text import project_route_next_leg, traversed_walkway_info

        self._last_reached_on_screen_door_rel: Optional[Tuple[int, int]] = None
        self._last_reached_on_screen_walkway_rel: Optional[Tuple[int, int]] = None
        doors = list(gmap.reachable_door_list(a_seg) or [])
        eff_window_text, eff_start_idx, eff_end_idx, eff_active_sg = self._forward_movement_subgoal_window(
            subgoal, subgoal_index
        )
        effective_subgoal = eff_window_text or subgoal or ""
        rem_plan_text = " ".join(self.plan[eff_start_idx:]) if self.plan else ""
        active_sg_str = eff_active_sg if self.plan else (subgoal or "")
        is_corridor_reveal_sg = self._is_corridor_reveal_subgoal(active_sg_str)
        next_portal_sg = (
            self.plan[eff_end_idx + 1]
            if (
                self.plan
                and not is_corridor_reveal_sg
                and eff_end_idx + 1 < len(self.plan)
                and self._is_portal_entry_subgoal(self.plan[eff_end_idx + 1])
            )
            else ""
        )
        scoped_plan_text = (
            f"{effective_subgoal} {next_portal_sg}".strip()
            if is_corridor_reveal_sg
            else f"{effective_subgoal} {rem_plan_text}".strip()
        )
        raw_context = f"{self._task or ''} {self._guidance or ''} {scoped_plan_text}"
        combined = self._normalize_ascii_text(raw_context)
        active_subgoal_text = self._normalize_ascii_text(scoped_plan_text)
        subgoal_and_task = self._normalize_ascii_text(
            scoped_plan_text if self.plan else f"{self._task or ''} {subgoal or ''}"
        )
        pass_by_coord_re = re.compile(
            r"\b(?:"
            r"past\s+(?:(?:the|a|an)\s+)?(?:[a-z0-9_-]+\s+){0,4}?(?:(?:at|near|around|by)\s+)?"
            r"|via\s+(?:the\s+)?(?:top|bottom|left|right|north|south|east|west|upper|lower)\s+(?:screen\s+)?edge\s+(?:at\s+)?"
            r"(?:\(\s*-?\d+\s*,\s*-?\d+\s*\)\s*(?:or|and)\s*)?"
            r")\s*$",
            re.IGNORECASE,
        )
        full_coord_text = f"{self._task or ''} {self._guidance or ''} {effective_subgoal} {rem_plan_text}"
        pass_by_coords: set = set()
        non_pass_by_positive_coords: set = set()
        for m_c in re.finditer(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", full_coord_text):
            c_val = (int(m_c.group(1)), int(m_c.group(2)))
            pref_c = full_coord_text[max(0, m_c.start() - 80):m_c.start()]
            if pass_by_coord_re.search(pref_c):
                pass_by_coords.add(c_val)
            else:
                non_pass_by_positive_coords.add(c_val)
        pass_by_only_coords = pass_by_coords - (non_pass_by_positive_coords - set(parse_avoided_cells(full_coord_text)))
        coord_context = f"{effective_subgoal} {next_portal_sg}".strip() if self.plan else raw_context
        mentioned_coords = {c for c in parse_all_cells(coord_context) if c != (0, 0)} - pass_by_only_coords
        positive_task_plan_coords = set(parse_all_cells(f"{self._task or ''} {scoped_plan_text}")) - pass_by_only_coords
        avoided_coords = (
            set(parse_avoided_cells(full_coord_text))
            - positive_task_plan_coords
            - mentioned_coords
        )
        task_coords = set(parse_all_cells(f"{self._task or ''} {self._guidance or ''}")) - pass_by_only_coords
        active_task_coords = (positive_task_plan_coords | task_coords) - avoided_coords - {(0, 0)}
        prior_subgoals_text = " ".join(self.plan[:eff_start_idx]) if (self.plan and eff_start_idx > 0) else ""
        completed_prior_coords = set(parse_all_cells(prior_subgoals_text)) - mentioned_coords
        start_seg, start_pos = self._resolved_start(gmap)
        seg_cells_for_coords = gmap.segments[a_seg] if 0 <= a_seg < len(gmap.segments) else {}
        resolved_active_task_coords: set = set()
        for mc_c in active_task_coords - completed_prior_coords:
            if start_seg == a_seg and start_pos is not None:
                cand_abs = (start_pos[0] + mc_c[0], start_pos[1] + mc_c[1])
                if cand_abs in seg_cells_for_coords:
                    resolved_active_task_coords.add(cand_abs)
                elif mc_c in seg_cells_for_coords:
                    resolved_active_task_coords.add(mc_c)
                else:
                    resolved_active_task_coords.add(cand_abs)
            else:
                resolved_active_task_coords.add(mc_c)
        seg_blocked = self._current_segment_blocked_moves()
        walked = walked_squares(gmap, a_seg)
        candidates: List[Tuple[int, int, str]] = []
        best_reached_priority = 4
        reached_door_candidates: List[Tuple[int, int, Tuple[int, int]]] = []
        reached_walkway_candidates: List[Tuple[int, int, Tuple[int, int]]] = []
        stop_words = {"area", "the", "and", "overworld", "interior", "floor"}
        door_goal_cells = []
        for door in doors:
            leads_to = door.get("leads_to")
            if leads_to is not None and gmap.resolve(leads_to, (0, 0))[0] == a_seg:
                continue
            goal_cell = min(door["cells"], key=lambda g: abs(g[0] - a_pos[0]) + abs(g[1] - a_pos[1]))
            door_goal_cells.append(goal_cell)
            dx, dy = goal_cell[0] - a_pos[0], goal_cell[1] - a_pos[1]
            rel_start = (
                (goal_cell[0] - start_pos[0], goal_cell[1] - start_pos[1])
                if (start_seg == a_seg and start_pos is not None)
                else None
            )
            if (
                (dx, dy) in avoided_coords
                or goal_cell in avoided_coords
                or (
                    rel_start is not None
                    and any(abs(rel_start[0] - ac[0]) + abs(rel_start[1] - ac[1]) <= 1 for ac in avoided_coords)
                )
            ):
                continue
            if (
                b_pos is not None
                and abs(goal_cell[0] - b_pos[0]) + abs(goal_cell[1] - b_pos[1]) <= 2
                and abs(dx) + abs(dy) > abs(goal_cell[0] - b_pos[0]) + abs(goal_cell[1] - b_pos[1])
            ):
                continue
            coord_matched = (
                (dx, dy) in mentioned_coords
                or (rel_start is not None and rel_start in mentioned_coords)
                or (goal_cell != (0, 0) and goal_cell in mentioned_coords)
                or any(
                    (cx - a_pos[0], cy - a_pos[1]) in mentioned_coords
                    or (start_seg == a_seg and start_pos is not None and (cx - start_pos[0], cy - start_pos[1]) in mentioned_coords)
                    or ((cx, cy) != (0, 0) and (cx, cy) in mentioned_coords)
                    for (cx, cy) in door.get("cells", ())
                )
            )
            task_door_coord_matched = not coord_matched and (
                (rel_start is not None and rel_start in active_task_coords and rel_start not in completed_prior_coords)
                or (goal_cell != (0, 0) and goal_cell in active_task_coords and goal_cell not in completed_prior_coords)
                or any(
                    (
                        start_seg == a_seg
                        and start_pos is not None
                        and (cx - start_pos[0], cy - start_pos[1]) in active_task_coords
                        and (cx - start_pos[0], cy - start_pos[1]) not in completed_prior_coords
                    )
                    or ((cx, cy) != (0, 0) and (cx, cy) in active_task_coords and (cx, cy) not in completed_prior_coords)
                    for (cx, cy) in door.get("cells", ())
                )
            )
            current_subgoal_only = self._normalize_ascii_text(f"{effective_subgoal} {next_portal_sg}".strip())
            subgoal_targets_unentered_warp = (
                leads_to is None
                and not is_corridor_reveal_sg
                and bool(
                    re.search(
                        r"\b(?:stair(?:s|case)?|ladder|door(?:way)?|entrance|exit|warp|unentered)\b",
                        current_subgoal_only or active_subgoal_text,
                        re.IGNORECASE,
                    )
                )
            )
            is_sole_outgoing_connector_door = (
                (
                    (
                        len(doors) == 2
                        and b_pos is not None
                        and abs(goal_cell[0] - b_pos[0]) + abs(goal_cell[1] - b_pos[1]) > 2
                    )
                    or (
                        len(doors) == 1
                        and (
                            b_pos is None
                            or abs(goal_cell[0] - b_pos[0]) + abs(goal_cell[1] - b_pos[1]) > 2
                        )
                        and bool(
                            re.search(
                                r"\b(?:exit(?:ed|ing)?|leave|left\s+the\s+(?:building|gatehouse|hall|room|cabin|house|shop|kitchen|mart|center|gym)|step(?:ped)?\s+out(?:side)?)\b",
                                current_subgoal_only,
                                re.IGNORECASE,
                            )
                        )
                    )
                )
                and gmap.info(a_seg).kind not in ("outdoors", "cave")
                and bool(
                    re.search(
                        r"\b(?:exit|leave|left|across|through|door(?:way)?|mat|out(?:side)?)\b",
                        active_subgoal_text or subgoal_and_task,
                        re.IGNORECASE,
                    )
                )
            )
            if (
                start_seg == a_seg
                and start_pos is not None
                and abs(goal_cell[0] - start_pos[0]) + abs(goal_cell[1] - start_pos[1]) <= 2
                and not (
                    (coord_matched or task_door_coord_matched or subgoal_targets_unentered_warp)
                    and abs(a_pos[0] - start_pos[0]) + abs(a_pos[1] - start_pos[1]) > 2
                )
            ):
                continue
            priority = 4
            if coord_matched:
                priority = 0
            elif is_sole_outgoing_connector_door or (leads_to is None and subgoal_targets_unentered_warp):
                priority = 1
            elif leads_to is None:
                if is_corridor_reveal_sg:
                    priority = 4
                else:
                    priority = 1 if task_door_coord_matched else 2
            else:
                try:
                    dest_pos = gmap.door_destination_pos(a_seg, door.get("cells"), leads_to) if hasattr(gmap, "door_destination_pos") else None
                    label = self._normalize_ascii_text(gmap.area_label(leads_to, dest_pos))
                    primary_label = label.split("(")[0].strip()
                    primary_words = [
                        w for w in re.findall(r"[a-z0-9]+", primary_label)
                        if len(w) >= 3 and w not in stop_words
                    ]
                    specific_words = [
                        w for w in primary_words
                        if w not in {"city", "town", "route", "island", "building", "house", "room"}
                    ] or primary_words
                    generic_door_words = {
                        "city", "town", "route", "island", "building", "house", "room", "cabin",
                        "pokemon", "north", "south", "east", "west", "northern", "southern", "eastern", "western",
                        "path", "road", "street", "corridor", "hallway", "passage", "main",
                        "entrance", "exit", "door", "doorway", "gate", "gatehouse",
                        "side", "front", "back", "top", "bottom", "left", "right", "upper", "lower",
                        "first", "second", "third", "fourth", "from", "near", "with",
                    }
                    distinguishing_words = [w for w in specific_words if w not in generic_door_words]
                    is_pass_by_only = bool(
                        specific_words
                        and not task_door_coord_matched
                        and re.search(
                            r"\b(?:past|beyond|from|outside|after|avoid(?:ing)?|do\s+not\s+(?:re-?)?enter)\s+(?:the\s+)?"
                            + r"(?:\w+\s+){0,3}"
                            + re.escape(specific_words[-1])
                            + r"\b",
                            active_subgoal_text or subgoal_and_task,
                            re.IGNORECASE,
                        )
                        and not re.search(
                            r"\b(?:enter(?:ed)?|into|toward|to\s+the|reach(?:ed)?|inside)\s+(?:the\s+)?"
                            + r"(?:\w+\s+){0,3}"
                            + re.escape(specific_words[-1])
                            + r"\b",
                            active_subgoal_text or subgoal_and_task,
                            re.IGNORECASE,
                        )
                    )
                    if is_pass_by_only:
                        continue
                    if (
                        (primary_words and all(w in subgoal_and_task for w in primary_words))
                        or (distinguishing_words and len(specific_words) >= 2 and all(w in subgoal_and_task for w in specific_words))
                        or (
                            task_door_coord_matched
                            and not is_corridor_reveal_sg
                            and (
                                len(active_task_coords - completed_prior_coords) == 1
                                or len(resolved_active_task_coords) == 1
                                or (specific_words and all(w in subgoal_and_task for w in specific_words))
                            )
                        )
                    ):
                        priority = 1
                    elif task_door_coord_matched or (
                        distinguishing_words and all(w in subgoal_and_task for w in distinguishing_words)
                    ):
                        priority = 2
                    elif (self._is_portal_entry_subgoal(active_sg_str) or bool(next_portal_sg)) and (
                        (distinguishing_words and any(w in combined for w in distinguishing_words))
                        or any(k in active_subgoal_text for k in ("gatehouse", "door", "entrance", "exit"))
                    ):
                        priority = 3
                except Exception:  # noqa: BLE001
                    if task_door_coord_matched:
                        priority = 2
            if priority >= 4:
                continue
            if (dx, dy) == (0, 0):
                if priority in (0, 1):
                    best_reached_priority = min(best_reached_priority, priority)
                continue
            on_screen_blocked = False
            if in_bounds((dx, dy)):
                goals = self._walk_goals(after_kinds, (dx, dy), self._identified, after_people)
                sp_door = shortest_path(after_kinds, (0, 0), goals, people=after_people) if goals else None
                if goals and ((0, 0) in goals or sp_door is not None):
                    if priority in (0, 1):
                        best_reached_priority = min(best_reached_priority, priority)
                        reached_door_candidates.append((priority, 0 if (0, 0) in goals else len(sp_door), (dx, dy)))
                    continue
                on_screen_blocked = True
            snapped = _snap(gmap, a_seg, goal_cell, walked)
            if snapped is None:
                continue
            found = path_in_segment(gmap, a_seg, a_pos, snapped, walked, blocked_moves=seg_blocked)
            if found is None or not found[1]:
                continue
            n_leg = project_route_next_leg(
                gmap,
                found[1],
                local_kinds=after_kinds,
                goal_rel=None if on_screen_blocked else (dx, dy),
            )
            if n_leg and n_leg.startswith("MoveOff("):
                candidates.append((priority, len(found[1]), n_leg[len("MoveOff("):-1]))

        if start_seg == a_seg and start_pos is not None and 0 <= a_seg < len(gmap.segments):
            seg_cells = gmap.segments[a_seg]
            interacted_here = self._places_in_segment(gmap, getattr(self, "_interacted_places", ()), a_seg)
            visited_here = self._places_in_segment(gmap, getattr(self, "_leg_stops", ()), a_seg)
            npc_reg = getattr(gmap, "_npcs", None) or getattr(self._env, "_npcs", None)
            if npc_reg is not None and hasattr(npc_reg, "map_people"):
                try:
                    for m in npc_reg.map_people(gmap, a_seg):
                        if getattr(m, "talked", "no") != "no" and getattr(m, "square", None) is not None:
                            interacted_here.add(m.square)
                except Exception:  # noqa: BLE001
                    pass
            step_dx = (a_pos[0] - b_pos[0]) if b_pos is not None else 0
            step_dy = (a_pos[1] - b_pos[1]) if b_pos is not None else 0
            for mc in active_task_coords:
                if mc in completed_prior_coords:
                    continue
                cand_goal = (start_pos[0] + mc[0], start_pos[1] + mc[1])
                if cand_goal not in seg_cells and mc in seg_cells:
                    cand_goal = mc
                if cand_goal in avoided_coords:
                    continue
                if any(abs(cand_goal[0] - dg[0]) + abs(cand_goal[1] - dg[1]) <= 1 for dg in door_goal_cells):
                    continue
                if mc not in mentioned_coords and cand_goal not in mentioned_coords:
                    if any(abs(cand_goal[0] - ip[0]) + abs(cand_goal[1] - ip[1]) <= 1 for ip in interacted_here):
                        continue
                    if cand_goal in visited_here:
                        continue
                prior_positions = set(visited_here)
                if start_pos is not None:
                    prior_positions.add(start_pos)
                if b_pos is not None:
                    prior_positions.add(b_pos)
                cur_goal_dist = abs(cand_goal[0] - a_pos[0]) + abs(cand_goal[1] - a_pos[1])
                prev_leg_dist = (
                    (abs(cand_goal[0] - b_pos[0]) + abs(cand_goal[1] - b_pos[1]))
                    if b_pos is not None
                    else cur_goal_dist
                )
                min_prior_dist = min(
                    (abs(cand_goal[0] - vp[0]) + abs(cand_goal[1] - vp[1]) for vp in prior_positions),
                    default=999,
                )
                if min_prior_dist <= 2 and cur_goal_dist > min_prior_dist and cur_goal_dist >= prev_leg_dist:
                    continue
                dx, dy = cand_goal[0] - a_pos[0], cand_goal[1] - a_pos[1]
                if (
                    b_pos is not None
                    and (step_dx != 0 or step_dy != 0)
                    and mc not in mentioned_coords
                    and cand_goal not in mentioned_coords
                    and (dx * step_dx + dy * step_dy) < 0
                    and (in_bounds((dx, dy)) or in_bounds((cand_goal[0] - b_pos[0], cand_goal[1] - b_pos[1])))
                ):
                    continue
                cand_prio = 0 if (mc in mentioned_coords or cand_goal in mentioned_coords) else 1
                if (dx, dy) == (0, 0):
                    best_reached_priority = min(best_reached_priority, cand_prio)
                    continue
                if in_bounds((dx, dy)):
                    goals = self._walk_goals(after_kinds, (dx, dy), self._identified, after_people)
                    if (0, 0) in goals or (
                        goals and shortest_path(after_kinds, (0, 0), goals, people=after_people) is not None
                    ):
                        best_reached_priority = min(best_reached_priority, cand_prio)
                        continue
                snapped = _snap(gmap, a_seg, cand_goal, walked)
                if snapped is None:
                    continue
                found = path_in_segment(gmap, a_seg, a_pos, snapped, walked, blocked_moves=seg_blocked)
                if found is None or not found[1]:
                    continue
                n_leg = project_route_next_leg(
                    gmap,
                    found[1],
                    local_kinds=after_kinds,
                    goal_rel=None if in_bounds((dx, dy)) else (dx, dy),
                )
                if n_leg and n_leg.startswith("MoveOff("):
                    candidates.append((cand_prio, len(found[1]), n_leg[len("MoveOff("):-1]))

        wants_cut_tree_target = bool(
            re.search(
                r"\b(?:cuttable|small\s+tree|small\s+bush|cut\s+bush|use\s+cut|clear\s+the\s+(?:small\s+)?(?:tree|bush)|chop\s+down)\b",
                subgoal_and_task or combined,
                re.IGNORECASE,
            )
        )
        if wants_cut_tree_target and 0 <= a_seg < len(gmap.segments):
            from execution.strategist.pokemon.global_map.text import cuttable_obstacle_info

            prev_seg_c, prev_pos_c = getattr(gmap, "segment", a_seg), getattr(gmap, "pos", a_pos)
            try:
                gmap.segment = a_seg
                gmap.pos = a_pos
                cut_items_c = cuttable_obstacle_info(gmap, local_kinds=after_kinds, blocked_moves=seg_blocked, segment=a_seg)
            except Exception:  # noqa: BLE001
                cut_items_c = []
            finally:
                gmap.segment = prev_seg_c
                gmap.pos = prev_pos_c
            for c_it in cut_items_c:
                c_pos = c_it.get("pos")
                ba = c_it.get("best_approach") or {}
                a_cell = ba.get("cell")
                if c_pos is None or a_cell is None:
                    continue
                cdx, cdy = c_pos[0] - a_pos[0], c_pos[1] - a_pos[1]
                adx, ady = a_cell[0] - a_pos[0], a_cell[1] - a_pos[1]
                p_steps_c = ba.get("path_steps")
                c_prio = 0 if c_it.get("unlocked_doors") else 1
                if (adx, ady) == (0, 0) or (
                    in_bounds((cdx, cdy))
                    and in_bounds((adx, ady))
                    and after_kinds.get((adx, ady)) == WALKABLE
                    and shortest_path(after_kinds, (0, 0), [(adx, ady)], people=after_people) is not None
                ):
                    best_reached_priority = min(best_reached_priority, c_prio)
                    continue
                n_leg_c = ba.get("next_leg") or ""
                if n_leg_c.startswith("MoveOff(") and p_steps_c is not None:
                    candidates.append((c_prio, int(p_steps_c), n_leg_c[len("MoveOff("):-1]))

        cur_is_portal_sg = self._is_portal_entry_subgoal(active_sg_str)
        wants_walkway_crossing = bool(
            re.search(
                r"\b(?:walkway|invisible|dark|pit|floor|path|route|zigzag|platform|gym\s+leader|leader|back\s+of|across|entrance|exit|statues?)\b",
                subgoal_and_task or combined,
                re.IGNORECASE,
            )
        )
        if wants_walkway_crossing and 0 <= a_seg < len(gmap.segments):
            prev_seg, prev_pos = getattr(gmap, "segment", a_seg), getattr(gmap, "pos", a_pos)
            try:
                gmap.segment = a_seg
                gmap.pos = a_pos
                walkway_items = traversed_walkway_info(gmap, local_kinds=after_kinds, blocked_moves=seg_blocked)
            except Exception:  # noqa: BLE001
                walkway_items = []
            finally:
                gmap.segment = prev_seg
                gmap.pos = prev_pos
            for w_it in walkway_items:
                target_c = w_it.get("target")
                pe = w_it.get("entry")
                if target_c is None:
                    continue
                dx, dy = int(w_it.get("dx", target_c[0] - a_pos[0])), int(w_it.get("dy", target_c[1] - a_pos[1]))
                p_steps = int(w_it.get("path_steps") or 0)
                rel_start_w = (
                    (target_c[0] - start_pos[0], target_c[1] - start_pos[1])
                    if (start_seg == a_seg and start_pos is not None)
                    else None
                )
                if (
                    (dx, dy) in avoided_coords
                    or target_c in avoided_coords
                    or (rel_start_w is not None and rel_start_w in avoided_coords)
                ):
                    continue
                if b_pos is not None:
                    if (
                        abs(target_c[0] - b_pos[0]) + abs(target_c[1] - b_pos[1]) <= 2
                        and abs(dx) + abs(dy) > abs(target_c[0] - b_pos[0]) + abs(target_c[1] - b_pos[1])
                    ):
                        continue
                    found_b = path_in_segment(gmap, a_seg, b_pos, target_c, walked, blocked_moves=seg_blocked)
                    if found_b is not None and p_steps >= len(found_b[1]):
                        continue
                elif (
                    len(walkway_items) > 1
                    and start_seg == a_seg
                    and start_pos is not None
                    and abs(target_c[0] - start_pos[0]) + abs(target_c[1] - start_pos[1]) <= 2
                    and abs(a_pos[0] - start_pos[0]) + abs(a_pos[1] - start_pos[1]) > 2
                ):
                    continue
                w_coord_matched = (
                    (dx, dy) in mentioned_coords
                    or (rel_start_w is not None and rel_start_w in mentioned_coords)
                    or (target_c != (0, 0) and target_c in mentioned_coords)
                    or (pe is not None and pe != (0, 0) and pe in mentioned_coords)
                    or any(
                        (target_c[0] + ox - a_pos[0], target_c[1] + oy - a_pos[1]) in mentioned_coords
                        or (
                            start_seg == a_seg
                            and start_pos is not None
                            and (target_c[0] + ox - start_pos[0], target_c[1] + oy - start_pos[1]) in mentioned_coords
                        )
                        or ((target_c[0] + ox, target_c[1] + oy) != (0, 0) and (target_c[0] + ox, target_c[1] + oy) in mentioned_coords)
                        for ox, oy in DIRECTIONS.values()
                    )
                )
                w_prio = 0 if w_coord_matched else 1
                if (dx, dy) == (0, 0):
                    if not cur_is_portal_sg:
                        best_reached_priority = min(best_reached_priority, w_prio)
                    continue
                if in_bounds((dx, dy)):
                    w_goals = self._walk_goals(after_kinds, (dx, dy), self._identified, after_people)
                    sp_walkway = shortest_path(after_kinds, (0, 0), w_goals, people=after_people) if w_goals else None
                    if w_goals and ((0, 0) in w_goals or sp_walkway is not None):
                        if not cur_is_portal_sg:
                            best_reached_priority = min(best_reached_priority, w_prio)
                            reached_walkway_candidates.append(
                                (w_prio, 0 if (0, 0) in w_goals else len(sp_walkway), (dx, dy))
                            )
                        continue
                n_leg_w = w_it.get("next_leg") or ""
                if n_leg_w.startswith("MoveOff("):
                    candidates.append((w_prio, p_steps, n_leg_w[len("MoveOff("):-1]))

        candidates.sort(key=lambda item: (item[0], item[1]))
        target_reached_on_screen = best_reached_priority <= 1 and (
            not candidates or candidates[0][0] >= best_reached_priority
        )
        if target_reached_on_screen:
            if reached_door_candidates:
                reached_door_candidates.sort(key=lambda item: (item[0], item[1]))
                top_doors = [item for item in reached_door_candidates if item[0] == reached_door_candidates[0][0]]
                if len(top_doors) == 1:
                    self._last_reached_on_screen_door_rel = top_doors[0][2]
            if reached_walkway_candidates:
                reached_walkway_candidates.sort(key=lambda item: (item[0], item[1]))
                top_walkways = [item for item in reached_walkway_candidates if item[0] == reached_walkway_candidates[0][0]]
                if len(top_walkways) == 1:
                    self._last_reached_on_screen_walkway_rel = top_walkways[0][2]
            return None, 0, True
        if not candidates:
            return None, 4, False
        if len(candidates) > 1 and candidates[0][0] == candidates[1][0] and candidates[0][2] != candidates[1][2]:
            return None, candidates[0][0], False
        return candidates[0][2], candidates[0][0], False

    def _try_deterministic_corridor_waypoint_door_continuation(
        self,
        *,
        gmap,
        subgoal: str,
        subgoal_index: int,
        task: str,
        b_seg: int,
        b_pos: Tuple[int, int],
        a_seg: int,
        a_pos: Tuple[int, int],
    ) -> Optional[Tuple[str, Optional[Tuple[str, str]], str]]:
        if b_seg != a_seg or a_pos == b_pos or not self.plan or subgoal_index + 1 >= len(self.plan):
            return None
        if not self._is_pure_movement_subgoal(subgoal):
            return None
        next_sg = self.plan[subgoal_index + 1] or ""
        if not re.search(
            r"\b(?:enter(?:ed|ing)?|step(?:ped|ping)?\s+(?:into|through)|into\s+the\s+(?:cabin|room|building|house|door(?:way)?))\b",
            next_sg,
            re.IGNORECASE,
        ) or not re.search(
            r"\b(?:door(?:way)?|cabin|room|entrance|building|house)\b",
            next_sg,
            re.IGNORECASE,
        ):
            return None
        after_frame = self._current_frame()
        if self._effective_state(after_frame) != AgentState.FREE_ROAM or self._is_in_dialogue(after_frame):
            return None
        self._perceive(after_frame)
        after_identified = self._identified
        after_people = self._last_perceived_people
        after_kinds = self._last_perceived_kinds or {}
        if self._unreached_explicit_coordinate_subgoal_note(
            subgoal,
            after_kinds,
            subgoal_index=subgoal_index,
            reached_index=subgoal_index,
        ) is not None:
            return None
        start_seg, start_pos = self._resolved_start(gmap)
        next_coords = set(parse_all_cells(next_sg))
        adj_unentered_doors: List[Tuple[int, Tuple[int, int], Tuple[int, int]]] = []
        for door in gmap.reachable_door_list(a_seg) or ():
            if door.get("leads_to") is not None or not door.get("cells"):
                continue
            goal_cell = min(door["cells"], key=lambda g: abs(g[0] - a_pos[0]) + abs(g[1] - a_pos[1]))
            rel_door = (goal_cell[0] - a_pos[0], goal_cell[1] - a_pos[1])
            if abs(rel_door[0]) + abs(rel_door[1]) != 1:
                continue
            rel_start = (
                (goal_cell[0] - start_pos[0], goal_cell[1] - start_pos[1])
                if (start_seg == a_seg and start_pos is not None)
                else None
            )
            coord_matched = (
                rel_door in next_coords
                or goal_cell in next_coords
                or (rel_start is not None and rel_start in next_coords)
            )
            adj_unentered_doors.append((0 if coord_matched else 1, rel_door, goal_cell))
        if not adj_unentered_doors:
            return None
        adj_unentered_doors.sort(key=lambda item: item[0])
        if len(adj_unentered_doors) > 1 and adj_unentered_doors[0][0] == adj_unentered_doors[1][0]:
            return None
        best_prio, rel_door, goal_cell = adj_unentered_doors[0]
        if next_coords and best_prio != 0:
            return None
        door_goals = self._walk_goals(after_kinds, rel_door, after_identified, after_people)
        if not door_goals and not any(
            getattr(after_identified.get((rel_door[0], rel_door[1], q)), "tag", None)
            in ("door", "entrance", "exit", "staircase")
            for q in ("top_left", "top_right", "bottom_left", "bottom_right")
        ):
            return None
        summary = (
            f"{self._walked_clause(b_pos, a_pos, task)}, reaching the doorway approach tile adjacent to "
            f"the unentered door at {rel_door} (area coordinate {goal_cell})."
        )
        next_reasoning = (
            f"The player has reached {a_pos} directly adjacent to the target unentered doorway "
            f"at {rel_door}; stepping into {rel_door} will enter the room."
        )
        return summary, ("MoveTo", f"{rel_door}"), next_reasoning

    def _try_deterministic_corridor_continuation(
        self,
        *,
        subgoal: str,
        subgoal_index: int,
        action: str,
        task: str,
        request: str,
        result: Dict[str, Any],
        before_place: Optional[Tuple[int, Tuple[int, int]]],
        after_place: Optional[Tuple[int, Tuple[int, int]]],
        move_tag: str,
        made_progress: bool,
        chain_count: int = 0,
    ) -> Optional[Tuple[str, Optional[Tuple[str, str]], str]]:
        if (
            not result.get("succeeded")
            or chain_count >= self.MAX_DETERMINISTIC_CORRIDOR_CHAIN
            or self._out_of_calls()
            or max(0, self._max_steps - self._calls) < 1
        ):
            return None
        if self._agent_state() != AgentState.FREE_ROAM or self._is_in_dialogue():
            return None
        if self._last_seen_battle_hp is not None:
            cur_hp, max_hp = self._last_seen_battle_hp
            if max_hp > 0 and cur_hp * 2 <= max_hp and not self._healing_bag_empty:
                return None
        gmap = self._global_map()
        if gmap is None or before_place is None or after_place is None:
            return None
        b_seg, b_pos = gmap.resolve(before_place[0], before_place[1])
        a_seg, a_pos = gmap.resolve(after_place[0], after_place[1])
        if b_seg != a_seg:
            return None
        if action == "MoveTo" and result.get("reason") == "arrived":
            return self._try_deterministic_corridor_waypoint_door_continuation(
                gmap=gmap,
                subgoal=subgoal,
                subgoal_index=subgoal_index,
                task=task,
                b_seg=b_seg,
                b_pos=b_pos,
                a_seg=a_seg,
                a_pos=a_pos,
            )
        if action != "MoveOff" or result.get("reason") != "left_screen":
            return None
        notes_str = str(result.get("notes") or "")
        if "further movement" in notes_str.lower() and "blocked" in notes_str.lower():
            return None
        move_dir = parse_edge_direction(task)
        if move_dir not in DIRECTIONS:
            return None
        opposite_dir = {"up": "down", "down": "up", "left": "right", "right": "left"}[move_dir]

        after_frame = self._current_frame()
        if self._effective_state(after_frame) != AgentState.FREE_ROAM or self._is_in_dialogue(after_frame):
            return None
        self._perceive(after_frame)
        after_identified = self._identified
        after_people = self._last_perceived_people
        after_kinds = self._last_perceived_kinds
        movement_window_text, eff_start_idx, movement_window_end, eff_subgoal = self._forward_movement_subgoal_window(
            subgoal, subgoal_index
        )
        self._last_corridor_continuation_subgoal_index = eff_start_idx
        combined_goal_text = f"{self._task or ''} {movement_window_text or ''}"
        wants_item_pickup = bool(
            re.search(
                r"\b(?:item|poke\s*ball|pick\s+up|collect|ether|potion|antidote|tm\d*|hm\d*)\b",
                combined_goal_text,
                re.IGNORECASE,
            )
        )
        seg_map = gmap.segments[a_seg] if 0 <= a_seg < len(gmap.segments) else {}
        for (lx, ly) in self._on_screen_item_cells(
            after_identified,
            gmap=gmap,
            seg=a_seg,
            pos=a_pos,
            people=after_people,
        ):
            dist_item = abs(lx) + abs(ly)
            if dist_item <= 2:
                return None
            if dist_item <= 6 and wants_item_pickup:
                return None
            if dist_item <= 4:
                sp_item = shortest_path(after_kinds, (0, 0), [(lx, ly)], people=after_people)
                if sp_item is not None:
                    crosses_grass = any(
                        "tall grass" in getattr(seg_map.get((a_pos[0] + px_s, a_pos[1] + py_s)), "tags", ())
                        for _, _, (px_s, py_s) in sp_item
                    )
                    if not crosses_grass:
                        return None

        self._last_chained_portal_move_to = False
        is_corridor_reveal_sg = self._is_corridor_reveal_subgoal(eff_subgoal)
        door_arg, door_priority, target_reached_on_screen = self._projected_route_destination_info(
            gmap,
            a_seg,
            a_pos,
            after_kinds,
            after_people,
            movement_window_text,
            b_pos=b_pos,
            subgoal_index=eff_start_idx,
        )
        if target_reached_on_screen:
            next_sg = (
                self.plan[movement_window_end + 1]
                if (self.plan and movement_window_end + 1 < len(self.plan))
                else ""
            )
            cur_is_portal = self._is_portal_entry_subgoal(eff_subgoal)
            next_is_portal = bool(
                not cur_is_portal
                and not is_corridor_reveal_sg
                and self._is_pure_movement_subgoal(eff_subgoal)
                and self._is_portal_entry_subgoal(next_sg)
            )
            if cur_is_portal or next_is_portal:
                rel_portal = getattr(self, "_last_reached_on_screen_door_rel", None)
                if (
                    rel_portal is None
                    and gmap.info(a_seg).kind not in ("outdoors", "cave")
                    and re.search(
                        r"\b(?:exited|left\s+the\s+(?:building|gatehouse|hall|room|cabin|house|shop|kitchen|mart|center|gym)|stepped\s+(?:out|through)|outside)\b",
                        f"{eff_subgoal or ''} {next_sg if next_is_portal else ''}",
                        re.IGNORECASE,
                    )
                ):
                    doors_here = list(gmap.reachable_door_list(a_seg) or [])
                    outgoing_doors = [
                        d for d in doors_here
                        if d.get("cells")
                        and (
                            b_pos is None
                            or min(abs(c[0] - b_pos[0]) + abs(c[1] - b_pos[1]) for c in d["cells"]) > 2
                        )
                    ]
                    if len(outgoing_doors) == 1:
                        out_cells = outgoing_doors[0]["cells"]
                        best_c = min(out_cells, key=lambda c: abs(c[0] - a_pos[0]) + abs(c[1] - a_pos[1]))
                        cand_rel = (best_c[0] - a_pos[0], best_c[1] - a_pos[1])
                        if boundary_exit_direction(
                            after_kinds, after_identified, cand_rel, preferred=move_dir, global_map=gmap
                        ) is not None:
                            rel_portal = cand_rel
                if rel_portal is not None and rel_portal != (0, 0) and in_bounds(rel_portal):
                    portal_goals = self._walk_goals(after_kinds, rel_portal, after_identified, after_people)
                    later_sgs_text = " ".join(self.plan[eff_start_idx + 1:]) if self.plan else ""
                    wants_untalked_before_portal = bool(
                        re.search(
                            r"\b(?:talk(?:ed|ing)?\s+to|speak(?:ing)?\s+(?:to|with)|spoke\s+(?:to|with)|interact(?:ed|ing)?\s+with)\b",
                            f"{self._task or ''} {eff_subgoal or ''} {later_sgs_text}",
                            re.IGNORECASE,
                        )
                    )
                    has_untalked_person_on_screen = False
                    if wants_untalked_before_portal and after_people:
                        for p_cell, p_label in after_people.items():
                            if p_cell == (0, 0) or not in_bounds(p_cell) or str(p_label or "").startswith("sign:"):
                                continue
                            lower_p_lbl = str(p_label or "").lower()
                            if "talked to here" in lower_p_lbl and "not talked to here" not in lower_p_lbl:
                                continue
                            p_goals = approach_cells(after_kinds, p_cell, identified=after_identified, people=after_people)
                            if p_goals and shortest_path(after_kinds, (0, 0), p_goals, people=after_people) is not None:
                                has_untalked_person_on_screen = True
                                break
                    if (
                        not has_untalked_person_on_screen
                        and portal_goals
                        and (
                            (0, 0) in portal_goals
                            or shortest_path(after_kinds, (0, 0), portal_goals, people=after_people) is not None
                        )
                    ):
                        self._last_chained_portal_move_to = True
                        self._last_corridor_continuation_subgoal_index = (
                            movement_window_end + 1 if next_is_portal else eff_start_idx
                        )
                        summary = (
                            f"{self._walked_clause(b_pos, a_pos, task, move_dir)}, "
                            f"bringing the target doorway/staircase at {rel_portal} into view."
                        )
                        next_reasoning = (
                            f"The player advanced to {a_pos} and the target doorway/staircase is now visible on screen "
                            f"at {rel_portal} with an unobstructed path."
                        )
                        return summary, ("MoveTo", f"{rel_portal}"), next_reasoning
            rel_walkway = getattr(self, "_last_reached_on_screen_walkway_rel", None)
            if (
                not cur_is_portal
                and not is_corridor_reveal_sg
                and rel_walkway is not None
                and rel_walkway != (0, 0)
                and in_bounds(rel_walkway)
            ):
                walkway_goals = self._walk_goals(after_kinds, rel_walkway, after_identified, after_people)
                if (
                    walkway_goals
                    and (0, 0) not in walkway_goals
                    and shortest_path(after_kinds, (0, 0), walkway_goals, people=after_people) is not None
                ):
                    self._last_chained_portal_move_to = False
                    target_abs = (a_pos[0] + rel_walkway[0], a_pos[1] + rel_walkway[1])
                    summary = (
                        f"{self._walked_clause(b_pos, a_pos, task, move_dir)}, "
                        f"reaching the end of the walkway with the destination platform "
                        f"at {rel_walkway} (area coordinate {target_abs}) in view."
                    )
                    next_reasoning = (
                        f"The player advanced to {a_pos} at the edge of the walkway and the destination platform square "
                        f"is now visible on screen at {rel_walkway} (area coordinate {target_abs}) with an unobstructed path."
                    )
                    return summary, ("MoveTo", f"{rel_walkway}"), next_reasoning
            return None
        has_explicit_offscreen_target = door_arg is not None and door_priority in (0, 1)

        if not has_explicit_offscreen_target and not is_corridor_reveal_sg:
            is_outdoor_seg = gmap.info(a_seg).kind == "outdoors"
            start_seg, start_pos = self._resolved_start(gmap)
            entered_door_cells = set()
            for door in gmap.reachable_door_list(a_seg):
                if door.get("leads_to") is not None:
                    for gx, gy in door.get("cells", ()):
                        entered_door_cells.add((gx, gy))
                else:
                    for gx, gy in door.get("cells", ()):
                        rel = (gx - a_pos[0], gy - a_pos[1])
                        if not in_bounds(rel) or rel == (0, 0):
                            continue
                        if abs(gx - b_pos[0]) + abs(gy - b_pos[1]) <= 2:
                            continue
                        if start_seg == a_seg and start_pos is not None and abs(gx - start_pos[0]) + abs(gy - start_pos[1]) <= 2:
                            continue
                        if is_outdoor_seg and in_bounds((gx - b_pos[0], gy - b_pos[1])):
                            continue
                        return None
            for key, info in (after_identified or {}).items():
                if not isinstance(key, tuple) or len(key) < 2:
                    continue
                lx, ly = key[0], key[1]
                if (lx, ly) == (0, 0):
                    continue
                tag = getattr(info, "tag", None)
                tags = (tag,) if tag else (info if isinstance(info, (set, list, tuple)) else getattr(info, "tags", ()))
                if any(t in ("door", "staircase", "entrance", "exit") for t in (tags or ())):
                    abs_c = (a_pos[0] + lx, a_pos[1] + ly)
                    if abs(abs_c[0] - b_pos[0]) + abs(abs_c[1] - b_pos[1]) <= 2:
                        continue
                    if start_seg == a_seg and start_pos is not None and abs(abs_c[0] - start_pos[0]) + abs(abs_c[1] - start_pos[1]) <= 2:
                        continue
                    if (
                        abs_c in entered_door_cells
                        or any(abs(abs_c[0] - ed[0]) + abs(abs_c[1] - ed[1]) <= 1 for ed in entered_door_cells)
                        or (is_outdoor_seg and in_bounds((abs_c[0] - b_pos[0], abs_c[1] - b_pos[1])))
                    ):
                        continue
                    if shortest_path(after_kinds, (0, 0), [(lx, ly)], people=after_people) is not None:
                        return None
        targets_specific_person = bool(
            re.search(
                r"\b(?:gym\s+leader|leader|nurse|clerk|receptionist|captain|professor|elder|guide)\b",
                subgoal or "",
                re.IGNORECASE,
            )
            or (
                re.search(
                    r"\b(?:reach|talk(?:ed)?\s+to|speak\s+(?:to|with)|interact(?:ed)?\s+with|challenge[ds]?)\b",
                    subgoal or "",
                    re.IGNORECASE,
                )
                and not re.search(r"\b(?:any\s+(?:undefeated\s+)?(?:subordinate\s+)?(?:gym\s+)?trainers?|along\s+the\s+way)\b", subgoal or "", re.IGNORECASE)
            )
        )
        later_subgoals_text = " ".join(self.plan[subgoal_index + 1:]) if self.plan else ""
        stops_for_untalked_person = bool(
            not has_explicit_offscreen_target
            and (
                re.search(
                    r"\buntil\b[^.]*\b(?:person|people|npc|trainer|clerk|anyone|someone)\b[^.]*\b(?:in\s+view|visible|on\s+screen)\b",
                    subgoal or "",
                    re.IGNORECASE,
                )
                or re.search(
                    r"\b(?:talk(?:ed|ing)?\s+to|speak(?:ing)?\s+(?:to|with)|spoke\s+(?:to|with)|interact(?:ed|ing)?\s+with)\b",
                    f"{self._task or ''} {subgoal or ''} {later_subgoals_text}",
                    re.IGNORECASE,
                )
            )
        )
        if (targets_specific_person or stops_for_untalked_person) and after_people:
            for p_cell, p_label in after_people.items():
                if p_cell == (0, 0) or not in_bounds(p_cell) or str(p_label or "").startswith("sign:"):
                    continue
                lower_p_lbl = str(p_label or "").lower()
                is_already_talked = "talked to here" in lower_p_lbl and "not talked to here" not in lower_p_lbl
                if is_already_talked and (not targets_specific_person or has_explicit_offscreen_target):
                    continue
                p_goals = approach_cells(after_kinds, p_cell, identified=after_identified, people=after_people)
                if p_goals and shortest_path(after_kinds, (0, 0), p_goals, people=after_people) is not None:
                    return None

        dir_aliases = {
            "north": "up", "up": "up", "top": "up",
            "south": "down", "down": "down", "bottom": "down",
            "west": "left", "left": "left",
            "east": "right", "right": "right",
            "northeast": ("up", "right"), "north-east": ("up", "right"),
            "northwest": ("up", "left"), "north-west": ("up", "left"),
            "southeast": ("down", "right"), "south-east": ("down", "right"),
            "southwest": ("down", "left"), "south-west": ("down", "left"),
        }
        subgoal_dirs: List[str] = []
        for m in re.finditer(
            r"\b(north-?east|north-?west|south-?east|south-?west|north|south|east|west|up|down|left|right|top|bottom)\b",
            movement_window_text or "",
            re.IGNORECASE,
        ):
            mapped_d = dir_aliases[m.group(1).lower()]
            for d in (mapped_d if isinstance(mapped_d, tuple) else (mapped_d,)):
                if d not in subgoal_dirs:
                    subgoal_dirs.append(d)
        if (
            not has_explicit_offscreen_target
            and len(subgoal_dirs) == 1
            and subgoal_dirs[0] == opposite_dir
        ):
            return None
        is_corridor_subgoal = bool(
            has_explicit_offscreen_target
            or re.search(
                r"\b(?:corridor|path|route|bridge|tunnel|hallway|passage|lane|street|road|forest|cave|gym"
                r"|continue[ds]?|follow(?:ed|ing)?|deeper|along|through|around|toward|until|past|winding)\b",
                movement_window_text or "",
                re.IGNORECASE,
            )
        )
        if not subgoal_dirs and not is_corridor_subgoal:
            return None

        single_step_only = bool(
            movement_window_end == subgoal_index
            and not has_explicit_offscreen_target
            and re.search(
                r"\b(?:walked|stepped|moved)\s+(?:north|south|east|west|up|down|left|right)\s+off\s+the\s+"
                r"(?:top|bottom|left|right|up|down|upper|lower)\s+(?:screen\s+)?edge\b",
                subgoal or "",
                re.IGNORECASE,
            )
            and not re.search(
                r"\b(?:continue[ds]?|all\s+the\s+way|along|middle|end|toward|until|past|through|corridor|bridge|route|around|bend|corner|turn|visible|in\s+view)\b",
                subgoal or "",
                re.IGNORECASE,
            )
        )
        if single_step_only:
            return None

        if not has_explicit_offscreen_target and re.search(
            r"\b(?:bend|corner|turn(?:s|ed|ing)?|junction|intersection)\b",
            subgoal or "",
            re.IGNORECASE,
        ) and not re.search(
            r"\b(?:around\s+the\s+(?:bend|corner|pond|wall|trees)|past\s+the\s+(?:bend|corner))\b",
            subgoal or "",
            re.IGNORECASE,
        ):
            check_cells = edge_cells(after_kinds, move_dir)
            check_runs = edge_runs(check_cells, move_dir) if check_cells else []
            if not any(self._run_pocket_bounds(move_dir, r) is None for r in check_runs):
                return None

        open_runs_by_dir: Dict[str, List[List[Tuple[int, int]]]] = {}
        for d_cand in DIRECTIONS:
            d_cells = edge_cells(after_kinds, d_cand)
            if not d_cells:
                continue
            d_runs = edge_runs(d_cells, d_cand)
            d_open = [r for r in d_runs if self._run_pocket_bounds(d_cand, r) is None]
            if d_open:
                open_runs_by_dir[d_cand] = d_open

        if not open_runs_by_dir:
            return None
        if not made_progress:
            if a_pos == b_pos or opposite_dir in open_runs_by_dir or move_dir not in open_runs_by_dir:
                return None

        open_edge_cell_set = {
            c
            for d_cand, d_runs in open_runs_by_dir.items()
            if d_cand != opposite_dir
            for r in d_runs
            for c in r
        }
        targets, _ = frontier_targets(gmap, after_kinds, blocked_moves=self._current_segment_blocked_moves())
        if not has_explicit_offscreen_target and any(
            t.get("on_screen")
            and (t.get("path_steps") or t.get("steps") or 0) <= 4
            and (t.get("dx"), t.get("dy")) not in open_edge_cell_set
            for t in targets
        ):
            return None

        next_dir: Optional[str] = None
        mapped_next_arg: Optional[str] = None

        wants_frontier_exploration = bool(
            re.search(r"\b(?:explore|reveal|sweep|unexplored)\b", combined_goal_text, re.IGNORECASE)
        )
        if not has_explicit_offscreen_target and not is_corridor_reveal_sg:
            if subgoal_dirs and move_dir not in subgoal_dirs:
                return None
            if (
                not wants_frontier_exploration
                and re.search(r"\baround\s+the\b", subgoal or "", re.IGNORECASE)
            ):
                return None

        is_1d_corridor_screen = set(open_runs_by_dir.keys()) <= {move_dir, opposite_dir}
        dx_walked, dy_walked = a_pos[0] - b_pos[0], a_pos[1] - b_pos[1]

        def _turn_reverses_walked_axis(cand_d: Optional[str], cand_arg_str: Optional[str]) -> bool:
            if has_explicit_offscreen_target or cand_d == move_dir or not cand_arg_str:
                return False
            c_exit = parse_cell(cand_arg_str)
            if c_exit is None:
                return False
            opp_dx_c, opp_dy_c = DIRECTIONS[opposite_dir]
            return bool(
                (opp_dx_c > 0 and c_exit[0] > 0)
                or (opp_dx_c < 0 and c_exit[0] < 0)
                or (opp_dy_c > 0 and c_exit[1] > 0)
                or (opp_dy_c < 0 and c_exit[1] < 0)
                or (dx_walked > 0 and c_exit[0] < 0)
                or (dx_walked < 0 and c_exit[0] > 0)
                or (dy_walked > 0 and c_exit[1] < 0)
                or (dy_walked < 0 and c_exit[1] > 0)
            )

        effective_subgoal_dirs = list(subgoal_dirs)
        if (
            len(effective_subgoal_dirs) > 1
            and move_dir in open_runs_by_dir
            and move_dir in effective_subgoal_dirs
            and effective_subgoal_dirs[-1] == move_dir
        ):
            effective_subgoal_dirs = [move_dir]

        if door_arg is not None and (not wants_frontier_exploration or door_priority in (0, 1)):
            cand_dir = parse_edge_direction(door_arg)
            if (
                (cand_dir in open_runs_by_dir or (door_priority in (0, 1) and bool(edge_cells(after_kinds, cand_dir))))
                and cand_dir != opposite_dir
                and (not effective_subgoal_dirs or cand_dir in effective_subgoal_dirs or door_priority in (0, 1))
                and not _turn_reverses_walked_axis(cand_dir, door_arg)
            ):
                next_dir = cand_dir
                mapped_next_arg = door_arg
            elif has_explicit_offscreen_target:
                return None

        if mapped_next_arg is None and (wants_frontier_exploration or is_corridor_reveal_sg or is_1d_corridor_screen):
            for t in targets:
                n_leg = t.get("next_leg") or ""
                if n_leg.startswith("MoveOff(") and not t.get("on_screen"):
                    cand_arg = n_leg[len("MoveOff("):-1]
                    cand_dir = parse_edge_direction(cand_arg)
                elif t.get("on_screen") and (t.get("dx"), t.get("dy")) in open_edge_cell_set:
                    t_cell = (t.get("dx"), t.get("dy"))
                    cand_dir = next(
                        (
                            d_cand
                            for d_cand, d_runs in open_runs_by_dir.items()
                            if d_cand != opposite_dir and any(t_cell in r for r in d_runs)
                        ),
                        None,
                    )
                    best_t = self._best_open_edge_target(cand_dir, after_kinds) if cand_dir else None
                    cand_arg = f"{cand_dir} via {best_t or t_cell}" if cand_dir else ""
                else:
                    continue
                if (
                    cand_dir in open_runs_by_dir
                    and cand_dir != opposite_dir
                    and (not effective_subgoal_dirs or cand_dir in effective_subgoal_dirs)
                    and not _turn_reverses_walked_axis(cand_dir, cand_arg)
                ):
                    next_dir = cand_dir
                    mapped_next_arg = cand_arg
                    break

        if mapped_next_arg is None and door_arg is not None:
            cand_dir = parse_edge_direction(door_arg)
            if (
                cand_dir in open_runs_by_dir
                and cand_dir != opposite_dir
                and (not effective_subgoal_dirs or cand_dir in effective_subgoal_dirs or door_priority in (0, 1))
                and not _turn_reverses_walked_axis(cand_dir, door_arg)
            ):
                next_dir = cand_dir
                mapped_next_arg = door_arg

        if mapped_next_arg is None and move_dir in open_runs_by_dir:
            open_runs = open_runs_by_dir[move_dir]
            if (
                (not subgoal_dirs or move_dir in subgoal_dirs)
                and (wants_frontier_exploration or is_corridor_reveal_sg or is_1d_corridor_screen)
                and (len(open_runs) == 1 or (bool(targets) and (wants_frontier_exploration or is_corridor_reveal_sg)))
            ):
                best_target = self._best_open_edge_target(move_dir, after_kinds)
                if best_target is not None:
                    next_dir = move_dir
                    mapped_next_arg = f"{move_dir} via {best_target}"

        if mapped_next_arg is None and move_dir not in open_runs_by_dir:
            perp_open_dirs = [
                d_cand for d_cand in DIRECTIONS
                if d_cand not in (move_dir, opposite_dir) and d_cand in open_runs_by_dir
            ]
            if len(perp_open_dirs) == 1:
                turn_dir = perp_open_dirs[0]
                turn_runs = open_runs_by_dir[turn_dir]
                if (not subgoal_dirs or turn_dir in subgoal_dirs) and len(turn_runs) == 1:
                    best_target = self._best_open_edge_target(turn_dir, after_kinds)
                    if best_target is not None:
                        cand_turn_arg = f"{turn_dir} via {best_target}"
                        if not _turn_reverses_walked_axis(turn_dir, cand_turn_arg):
                            next_dir = turn_dir
                            mapped_next_arg = cand_turn_arg

        if mapped_next_arg is None or next_dir is None:
            return None

        avoids_tall_grass = bool(
            re.search(
                r"\b(?:avoid(?:ing)?[^.]*\b(?:tall\s+)?grass|without\s+(?:cutting\s+through|stepping\s+in(?:to)?)[^.]*\b(?:tall\s+)?grass"
                r"|rather\s+than\s+(?:cutting\s+through\s+)?(?:the\s+)?(?:\w+\s+)?(?:tall\s+)?grass"
                r"|stay(?:ing)?\s+(?:on\s+the\s+(?:outer\s+)?(?:paved\s+)?(?:walkways?|paths?)|out\s+of\s+(?:the\s+)?(?:tall\s+)?grass))\b",
                f"{self._task or ''} {self._guidance or ''} {movement_window_text or ''}",
                re.IGNORECASE,
            )
        )
        if avoids_tall_grass:
            exit_c = parse_cell(mapped_next_arg)
            if exit_c is not None and in_bounds(exit_c):
                path_to_exit = shortest_path(
                    after_kinds,
                    (0, 0),
                    [exit_c],
                    people=after_people,
                    grass_cells=tall_grass_cells(identified=after_identified, global_map=gmap),
                )
                if path_to_exit is not None:
                    dx_n, dy_n = DIRECTIONS[next_dir]
                    beyond_c = (a_pos[0] + exit_c[0] + dx_n, a_pos[1] + exit_c[1] + dy_n)
                    crosses_mapped_grass = any(
                        "tall grass" in getattr(seg_map.get((a_pos[0] + px_s, a_pos[1] + py_s)), "tags", ())
                        for _, _, (px_s, py_s) in path_to_exit
                    ) or ("tall grass" in getattr(seg_map.get(beyond_c), "tags", ()))
                    if crosses_mapped_grass:
                        return None

        if next_dir == move_dir:
            cont_clause = f"the {move_dir} corridor continues open via {mapped_next_arg}"
        else:
            cont_clause = f"the corridor turns {next_dir} via {mapped_next_arg}"
        summary = f"{self._walked_clause(b_pos, a_pos, task, move_dir)}; {cont_clause}."
        next_reasoning = (
            f"The player advanced to {a_pos} in free roam and {cont_clause} "
            f"toward the subgoal destination."
        )
        return summary, ("MoveOff", mapped_next_arg), next_reasoning

    @staticmethod
    def _is_compact_room_exploration_subgoal(sg: Optional[str]) -> bool:
        if not sg:
            return False
        if re.search(
            r"\b(?:open(?:ed)?\s+the\s+(?:start\s+)?menu|teach|taught|learn(?:ed)?|use\s+a\s+potion"
            r"|buy|purchase|sell|heal|nurse|pc|computer|trade|catch|capture)\b",
            sg,
            re.IGNORECASE,
        ):
            return False
        return bool(
            re.search(
                r"\b(?:talk(?:ed|ing)?|speak(?:ing)?|spoke|interact(?:ed|ing)?|battle[ds]?|defeat(?:ed)?"
                r"|person|people|occupants?|npcs?|trainers?|everyone|anyone|residents?"
                r"|collect(?:ed|ing)?|pick(?:ed|ing)?\s+up|item(?:\s+ball)?|explore[ds]?)\b",
                sg,
                re.IGNORECASE,
            )
        )

    @staticmethod
    def _is_pure_item_collection_subgoal(sg: Optional[str]) -> bool:
        if not sg:
            return False
        if re.search(
            r"\b(?:talk(?:ed|ing)?|speak(?:ing)?|spoke|battle[ds]?|defeat(?:ed)?|person|people|occupants?|npcs?|trainers?|everyone|anyone|exit(?:ed)?|leave)\b",
            sg,
            re.IGNORECASE,
        ):
            return False
        return bool(
            re.search(
                r"\b(?:collect(?:ed|ing)?|pick(?:ed|ing)?\s+up|obtain(?:ed)?|item(?:\s+ball)?|poke\s*ball)\b",
                sg,
                re.IGNORECASE,
            )
        )

    def _try_deterministic_compact_room_continuation(
        self,
        *,
        subgoal: str,
        subgoal_index: int,
        action: str,
        task: str,
        request: str,
        result: Dict[str, Any],
        before_place: Optional[Tuple[int, Tuple[int, int]]],
        after_place: Optional[Tuple[int, Tuple[int, int]]],
        from_interruption: bool = False,
        interruption_state: Optional[str] = None,
        chain_count: int = 0,
    ) -> Optional[Tuple[str, Optional[Tuple[str, str]], str, int, bool]]:
        if (
            not result.get("succeeded")
            or chain_count >= self.MAX_DETERMINISTIC_COMPACT_ROOM_CHAIN
            or self._out_of_calls()
            or max(0, self._max_steps - self._calls) < 1
        ):
            return None
        if action not in ("MoveTo", "Interact"):
            return None
        if self._agent_state() != AgentState.FREE_ROAM or self._is_in_dialogue():
            return None
        if self._last_seen_battle_hp is not None:
            cur_hp, max_hp = self._last_seen_battle_hp
            if max_hp > 0 and cur_hp * 2 <= max_hp and not self._healing_bag_empty:
                return None
        raw_context = f"{self._task or ''} {self._guidance or ''} {subgoal or ''}"
        if re.search(
            r"\b(?:heal|nurse|pc|computer|deposit|withdraw|trade|teach|taught|learn)\b",
            raw_context,
            re.IGNORECASE,
        ):
            return None
        is_shop_context = bool(
            re.search(r"\b(?:buy|purchase|sell|shop|mart)\b", raw_context, re.IGNORECASE)
        )
        gmap = self._global_map()
        if gmap is None or before_place is None or after_place is None or self._start_place is None:
            return None
        b_seg, b_pos = gmap.resolve(before_place[0], before_place[1])
        a_seg, a_pos = gmap.resolve(after_place[0], after_place[1])
        s_seg, _ = gmap.resolve(self._start_place[0], self._start_place[1])
        if a_seg == s_seg:
            return None
        if not hasattr(gmap, "is_compact_enclosed_room") or not gmap.is_compact_enclosed_room(a_seg):
            return None
        doors_here = list(gmap.reachable_door_list(a_seg) or [])
        if not doors_here:
            return None
        sole_door = None
        if len(doors_here) == 1 and doors_here[0].get("cells"):
            d0 = doors_here[0]
            if d0.get("leads_to") is not None and gmap.resolve(d0["leads_to"], (0, 0))[0] == s_seg:
                sole_door = d0
            elif (
                d0.get("leads_to") is None
                and hasattr(gmap, "is_perimeter_exit_mat_door")
                and gmap.is_perimeter_exit_mat_door(d0, segment=a_seg)
            ):
                sole_door = d0
        elif len(doors_here) == 2 and all(d.get("cells") for d in doors_here):
            unentered_d = [d for d in doors_here if d.get("leads_to") is None]
            entered_from_start_d = [
                d for d in doors_here
                if d.get("leads_to") is not None and gmap.resolve(d["leads_to"], (0, 0))[0] == s_seg
            ]
            if (
                len(unentered_d) == 1
                and len(entered_from_start_d) == 1
                and hasattr(gmap, "is_perimeter_exit_mat_door")
                and gmap.is_perimeter_exit_mat_door(unentered_d[0], segment=a_seg)
            ):
                sole_door = unentered_d[0]
        if sole_door is None:
            return None
        if action == "MoveTo" and b_seg == a_seg:
            return None
        if action == "Interact" and b_seg != a_seg:
            return None
        if is_shop_context and not (action == "MoveTo" and b_seg != a_seg):
            return None

        after_frame = self._current_frame()
        if self._effective_state(after_frame) != AgentState.FREE_ROAM or self._is_in_dialogue(after_frame):
            return None
        self._perceive(after_frame)
        after_identified = self._identified
        after_people = self._last_perceived_people or {}
        after_kinds = self._last_perceived_kinds or {}
        diag_text = str(result.get("dialogue") or result.get("notes") or "")
        if not from_interruption and re.search(
            r"\b(?:received\s+(?:tm|hm)\d+|received\s+[a-z0-9]|obtained\s+(?:tm|hm)\d+|gave\s+(?:the\s+player\s+)?(?:tm|hm)\d+)\b",
            diag_text,
            re.IGNORECASE,
        ):
            return None

        new_idx = subgoal_index
        if action == "MoveTo" and b_seg != a_seg:
            if not re.search(
                r"\b(?:enter(?:ed|ing)?|step(?:ped|ping)?\s+(?:into|through|inside)|inside\s+the\s+(?:cabin|room|building|house|shop|mart)|door(?:way)?)\b",
                subgoal or "",
                re.IGNORECASE,
            ):
                return None
            if not self.plan or subgoal_index + 1 >= len(self.plan):
                return None
            next_sg = self.plan[subgoal_index + 1] or ""
            if is_shop_context or re.search(r"\b(?:clerk|counter|shop\s+menu)\b", next_sg, re.IGNORECASE):
                if not re.search(
                    r"\b(?:talk(?:ed|ing)?|speak(?:ing)?|spoke|interact(?:ed|ing)?|clerk|counter|open(?:ed)?\s+the\s+shop\s+menu)\b",
                    next_sg,
                    re.IGNORECASE,
                ):
                    return None
                new_idx = subgoal_index + 1
                clerk_candidates: List[Tuple[int, int, Tuple[int, int]]] = []
                npc_screen_cells: set = {
                    c for c, lbl in after_people.items()
                    if c != (0, 0) and in_bounds(c) and not str(lbl or "").startswith("sign:")
                }
                for (ix, iy, _), tile in (after_identified or {}).items():
                    if (ix, iy) != (0, 0) and in_bounds((ix, iy)) and getattr(tile, "tag", None) == "npc":
                        npc_screen_cells.add((ix, iy))
                for p_cell in sorted(npc_screen_cells):
                    p_goals = approach_cells(after_kinds, p_cell, identified=after_identified, people=after_people)
                    if not p_goals:
                        continue
                    across_counter = int(
                        any(abs(g[0] - p_cell[0]) + abs(g[1] - p_cell[1]) == 2 for g in p_goals)
                    )
                    desc_blob = " ".join(
                        str(getattr((after_identified or {}).get((p_cell[0], p_cell[1], q)), "description", "") or "")
                        for q in ("top_left", "top_right", "bottom_left", "bottom_right")
                    ).lower()
                    is_clerk_desc = int("clerk" in desc_blob or "counter" in desc_blob)
                    if not across_counter and not is_clerk_desc:
                        continue
                    if (0, 0) in p_goals:
                        path_len = 0
                    else:
                        sp_c = shortest_path(after_kinds, (0, 0), p_goals, people=after_people)
                        if sp_c is None:
                            continue
                        path_len = len(sp_c)
                    clerk_candidates.append((-(across_counter + is_clerk_desc), path_len, p_cell))
                if not clerk_candidates:
                    return None
                clerk_candidates.sort()
                _, _, rel_clerk = clerk_candidates[0]
                summary = (
                    f"The player stepped through the doorway into the compact shop room (area #{a_seg} at {a_pos}); "
                    f"the shop clerk behind the counter is visible at {rel_clerk}."
                )
                next_reasoning = (
                    f"Inside the shop at {a_pos}, the counter clerk is visible and reachable at {rel_clerk}; "
                    f"interacting with the clerk will walk up to the counter and open the shop menu."
                )
                return summary, ("Interact", f"shop clerk behind the counter at {rel_clerk}"), next_reasoning, new_idx, False
            if not self._is_compact_room_exploration_subgoal(next_sg):
                return None
            new_idx = subgoal_index + 1
        else:
            if not self._is_compact_room_exploration_subgoal(subgoal):
                return None

        interacted_here: set = set()
        for p_seg, p_pos in getattr(self, "_interacted_places", ()):
            try:
                r_seg, r_pos = gmap.resolve(p_seg, p_pos)
                if r_seg == a_seg:
                    interacted_here.add(r_pos)
            except Exception:  # noqa: BLE001
                pass

        item_candidates: List[Tuple[int, Tuple[int, int]]] = []
        for (lx, ly) in sorted(
            self._on_screen_item_cells(
                after_identified,
                gmap=gmap,
                seg=a_seg,
                pos=a_pos,
                people=after_people,
                interacted_here=interacted_here,
            )
        ):
            item_goals = approach_cells(after_kinds, (lx, ly), identified=after_identified, people=after_people)
            if not item_goals:
                continue
            if (0, 0) in item_goals:
                item_candidates.append((0, (lx, ly)))
            else:
                sp = shortest_path(after_kinds, (0, 0), item_goals, people=after_people)
                if sp is not None:
                    item_candidates.append((len(sp), (lx, ly)))
        item_candidates.sort(key=lambda item: (item[0], abs(item[1][0]) + abs(item[1][1])))

        if (
            not item_candidates
            and self.plan
            and new_idx < len(self.plan)
            and self._is_pure_item_collection_subgoal(self.plan[new_idx])
            and new_idx + 1 < len(self.plan)
            and self._is_compact_room_exploration_subgoal(self.plan[new_idx + 1])
        ):
            new_idx += 1

        npc_reg = getattr(gmap, "_npcs", None) or getattr(self._env, "_npcs", None)
        marks = []
        if npc_reg is not None and hasattr(npc_reg, "map_people"):
            try:
                marks = list(npc_reg.map_people(gmap, a_seg))
            except Exception:  # noqa: BLE001
                marks = []
        talked_squares = {m.square for m in marks if getattr(m, "talked", "no") != "no"} | interacted_here
        for m in marks:
            if getattr(m, "talked", "no") != "no":
                for esq in (getattr(m, "earlier", None) or ()):
                    talked_squares.add(esq)

        from execution.perception.pokemon import sprites as S

        live_npc_cells = set(S.find_npc_cells(after_identified or {}, min_quarters=3))
        bg_squares = (
            {sq for seg_b, sq in npc_reg.background_squares(gmap) if seg_b == a_seg}
            if (npc_reg is not None and hasattr(npc_reg, "background_squares"))
            else set()
        )
        seg_cells = gmap.segments[a_seg] if 0 <= a_seg < len(gmap.segments) else {}
        candidate_people: Dict[Tuple[int, int], str] = dict(after_people)
        for p_cell in sorted(live_npc_cells):
            if p_cell == (0, 0) or not in_bounds(p_cell) or p_cell in candidate_people:
                continue
            abs_sq = (a_pos[0] + p_cell[0], a_pos[1] + p_cell[1])
            if abs_sq in bg_squares:
                continue
            mc = seg_cells.get(abs_sq)
            if mc is not None and bool(set(mc.tags or ()) & {"unknown", "obstacle", "item"}):
                continue
            candidate_people[p_cell] = "person (not talked to here)"

        def _is_talked_or_vacated_neighbor(abs_sq: Tuple[int, int]) -> bool:
            if abs_sq in talked_squares:
                return True
            for ts in talked_squares:
                if abs(abs_sq[0] - ts[0]) + abs(abs_sq[1] - ts[1]) == 1:
                    rel_ts = (ts[0] - a_pos[0], ts[1] - a_pos[1])
                    ts_occupied_now = (
                        (rel_ts in after_people and not str(after_people.get(rel_ts) or "").startswith("sign:"))
                        or rel_ts in live_npc_cells
                    )
                    if not ts_occupied_now:
                        return True
            return False

        untalked_on_screen: List[Tuple[int, Tuple[int, int]]] = []
        for p_cell, p_label in candidate_people.items():
            if p_cell == (0, 0) or not in_bounds(p_cell) or str(p_label or "").startswith("sign:"):
                continue
            lower_lbl = str(p_label or "").lower()
            if "talked to here" in lower_lbl and "not talked to here" not in lower_lbl:
                continue
            abs_sq = (a_pos[0] + p_cell[0], a_pos[1] + p_cell[1])
            if _is_talked_or_vacated_neighbor(abs_sq):
                continue
            p_goals = approach_cells(after_kinds, p_cell, identified=after_identified, people=after_people)
            if not p_goals:
                continue
            if (0, 0) in p_goals:
                untalked_on_screen.append((0, p_cell))
            else:
                sp = shortest_path(after_kinds, (0, 0), p_goals, people=after_people)
                if sp is not None:
                    untalked_on_screen.append((len(sp), p_cell))
        untalked_on_screen.sort(key=lambda item: (item[0], abs(item[1][0]) + abs(item[1][1])))

        if action == "MoveTo" and b_seg != a_seg:
            action_summary = f"The player stepped through the doorway into the compact room (area #{a_seg} at {a_pos})"
        elif from_interruption:
            action_summary = (
                f"The player completed {request} and cleared the resulting {interruption_state or 'battle'} "
                f"inside the compact room (now in free roam at {a_pos})"
            )
        else:
            action_summary = f"The player completed {request} inside the compact room at {a_pos}"

        pure_item_sg = bool(
            self.plan and 0 <= new_idx < len(self.plan) and self._is_pure_item_collection_subgoal(self.plan[new_idx])
        )
        item_first = bool(
            item_candidates and (pure_item_sg or not untalked_on_screen or item_candidates[0][0] == 0)
        )
        if item_first:
            _, rel_item = item_candidates[0]
            summary = f"{action_summary}; an uncollected item ball is visible on screen at {rel_item}."
            next_reasoning = (
                f"Inside the compact room at {a_pos}, an item ball is visible and reachable at {rel_item}; "
                f"interacting with it will pick it up."
            )
            return summary, ("Interact", f"item at {rel_item}"), next_reasoning, new_idx, False

        if untalked_on_screen:
            _, rel_person = untalked_on_screen[0]
            summary = f"{action_summary}; the next untalked-to person in the room is visible at {rel_person}."
            next_reasoning = (
                f"Inside the compact room at {a_pos}, an untalked-to person is reachable on screen at {rel_person}; "
                f"interacting with them will talk to or battle them."
            )
            return summary, ("Interact", f"person at {rel_person}"), next_reasoning, new_idx, False

        if item_candidates:
            _, rel_item = item_candidates[0]
            summary = f"{action_summary}; an uncollected item ball is visible on screen at {rel_item}."
            next_reasoning = (
                f"Inside the compact room at {a_pos}, an item ball is visible and reachable at {rel_item}; "
                f"interacting with it will pick it up."
            )
            return summary, ("Interact", f"item at {rel_item}"), next_reasoning, new_idx, False

        untalked_n = (
            gmap._unexplored_indoor_people_count(a_seg)
            if hasattr(gmap, "_unexplored_indoor_people_count")
            else 0
        )
        uncollected_items_n = (
            gmap._uncollected_indoor_items_count(a_seg, exclude_squares=interacted_here)
            if hasattr(gmap, "_uncollected_indoor_items_count")
            else 0
        )
        has_uninteracted_mark = any(
            getattr(m, "talked", "no") == "no"
            and not _is_talked_or_vacated_neighbor(m.square)
            for m in marks
        )
        frontiers = gmap.frontier(a_seg)
        if untalked_n > 0 or uncollected_items_n > 0 or has_uninteracted_mark or frontiers:
            return None

        exit_idx = None
        if self.plan:
            for idx_cand in range(new_idx + 1, len(self.plan)):
                if self._is_returning_exit_subgoal(self.plan[idx_cand]):
                    exit_idx = idx_cand
                    break
                if not self._is_compact_room_exploration_subgoal(self.plan[idx_cand]):
                    break
        if exit_idx is not None:
            door_warp_cells = [
                c for c in sole_door["cells"]
                if (mc := seg_cells.get(c)) is not None and bool(set(mc.tags or ()) & {"entrance", "staircase", "elevator"})
            ]
            cand_exit_cells = [c for c in (door_warp_cells or sole_door["cells"]) if c != a_pos] or [
                c for c in sole_door["cells"] if c != a_pos
            ] or (door_warp_cells or sole_door["cells"])
            exit_cell = min(
                cand_exit_cells,
                key=lambda c: abs(c[0] - a_pos[0]) + abs(c[1] - a_pos[1]),
            )
            rel_exit = (exit_cell[0] - a_pos[0], exit_cell[1] - a_pos[1])
            exit_goals = (
                [rel_exit]
                if after_kinds.get(rel_exit) == WALKABLE
                else approach_cells(after_kinds, rel_exit, identified=after_identified, people=after_people)
            )
            if (
                rel_exit != (0, 0)
                and in_bounds(rel_exit)
                and exit_goals
                and shortest_path(after_kinds, (0, 0), exit_goals, people=after_people) is not None
            ):
                summary = (
                    f"{action_summary}, finishing all occupants and items in this compact room "
                    f"(0 untalked-to people, 0 items, and 0 unexplored edges remaining); "
                    f"advancing to exit via the exit mat at {rel_exit}."
                )
                next_reasoning = (
                    f"All occupants and items in this compact room have been handled and the sole exit mat "
                    f"is visible on screen at {rel_exit} with an unobstructed path."
                )
                return summary, ("MoveTo", f"exit mat at {rel_exit}"), next_reasoning, exit_idx, False
            return (
                f"{action_summary}, finishing all occupants and items in this compact room.",
                None,
                "",
                exit_idx - 1,
                True,
            )

        summary = (
            f"{action_summary}, completing the exploration of this compact room "
            f"(0 untalked-to people, 0 items, and 0 unexplored edges remaining)."
        )
        return summary, None, "", new_idx, True

    def _try_deterministic_post_field_move_continuation(
        self,
        *,
        subgoal: str,
        subgoal_index: int,
        action: str,
        task: str,
        request: str,
        result: Dict[str, Any],
        after_place: Optional[Tuple[int, Tuple[int, int]]],
        chain_count: int = 0,
    ) -> Optional[Tuple[str, Tuple[str, str], str, int]]:
        if (
            not result.get("succeeded")
            or action not in ("Menu", "Interact", "Free")
            or chain_count >= self.MAX_DETERMINISTIC_CORRIDOR_CHAIN
            or self._out_of_calls()
            or max(0, self._max_steps - self._calls) < 1
        ):
            return None
        if self._agent_state() != AgentState.FREE_ROAM or self._is_in_dialogue():
            return None
        diag_blob = f"{result.get('dialogue') or ''}\n{result.get('notes') or ''}"
        if not re.search(
            r"\b(?:hacked\s+away\s+with\s+cut|cut\s+down\s+the|used\s+cut)\b",
            diag_blob,
            re.IGNORECASE,
        ):
            return None
        if "[Field move failed in menu:" in diag_blob or re.search(
            r"there\s+isn't\s+anything\s+to\s+cut|nothing\s+to\s+cut|can't\s+use\s+that\s+here",
            diag_blob,
            re.IGNORECASE,
        ):
            return None
        gmap = self._global_map()
        if gmap is None or after_place is None:
            return None
        a_seg, a_pos = gmap.resolve(after_place[0], after_place[1])
        after_frame = self._current_frame()
        if self._effective_state(after_frame) != AgentState.FREE_ROAM or self._is_in_dialogue(after_frame):
            return None
        self._perceive(after_frame)
        after_identified = self._identified
        after_people = self._last_perceived_people
        after_kinds = self._last_perceived_kinds or {}

        next_idx = subgoal_index
        target_sg = subgoal or ""
        if self.plan and subgoal_index + 1 < len(self.plan):
            for cand_idx in range(subgoal_index + 1, len(self.plan)):
                cand_sg = self.plan[cand_idx] or ""
                if self._is_pure_movement_subgoal(cand_sg) or self._is_portal_entry_subgoal(cand_sg):
                    next_idx = cand_idx
                    target_sg = cand_sg
                    break

        rel_door: Optional[Tuple[int, int]] = None
        goal_cell: Optional[Tuple[int, int]] = None
        _, _, target_reached_on_screen = self._projected_route_destination_info(
            gmap,
            a_seg,
            a_pos,
            after_kinds,
            after_people,
            target_sg,
            b_pos=a_pos,
            subgoal_index=next_idx,
        )
        if target_reached_on_screen:
            cand_rel = getattr(self, "_last_reached_on_screen_door_rel", None)
            if cand_rel is not None and cand_rel != (0, 0) and in_bounds(cand_rel):
                rel_door = cand_rel
                goal_cell = (a_pos[0] + cand_rel[0], a_pos[1] + cand_rel[1])

        if rel_door is None:
            unentered_on_screen: List[Tuple[int, Tuple[int, int], Tuple[int, int]]] = []
            for door in gmap.reachable_door_list(a_seg) or ():
                if door.get("leads_to") is not None or not door.get("cells"):
                    continue
                d_cell = min(door["cells"], key=lambda g: abs(g[0] - a_pos[0]) + abs(g[1] - a_pos[1]))
                d_rel = (d_cell[0] - a_pos[0], d_cell[1] - a_pos[1])
                if d_rel == (0, 0) or not in_bounds(d_rel) or abs(d_rel[0]) + abs(d_rel[1]) > 8:
                    continue
                d_goals = self._walk_goals(after_kinds, d_rel, after_identified, after_people)
                sp_d = shortest_path(after_kinds, (0, 0), d_goals, people=after_people) if d_goals else None
                if sp_d is not None:
                    unentered_on_screen.append((len(sp_d), d_rel, d_cell))
            if len(unentered_on_screen) == 1:
                _, rel_door, goal_cell = unentered_on_screen[0]

        if rel_door is None or goal_cell is None:
            return None

        door_goals = self._walk_goals(after_kinds, rel_door, after_identified, after_people)
        if not door_goals or shortest_path(after_kinds, (0, 0), door_goals, people=after_people) is None:
            return None

        if (
            self.plan
            and next_idx == subgoal_index
            and subgoal_index == len(self.plan) - 1
            and not self._is_portal_entry_subgoal(subgoal)
            and not re.search(
                r"\bdo\s+not\s+enter\b",
                f"{self._task or ''} {self._guidance or ''}",
                re.IGNORECASE,
            )
        ):
            appended_sg = (
                f"The player has walked through the cleared path and entered the doorway "
                f"at {rel_door} (area coordinate {goal_cell})."
            )
            self.plan.append(appended_sg)
            next_idx = len(self.plan) - 1

        summary = (
            f"The player used CUT at {a_pos} to clear the small tree/bush blocking the path, "
            f"opening a direct on-screen path to the doorway at {rel_door} (area coordinate {goal_cell})."
        )
        next_reasoning = (
            f"The small tree/bush at {a_pos} has been cleared with CUT and the target doorway "
            f"is now reachable on screen at {rel_door} (area coordinate {goal_cell}) with an unobstructed path."
        )
        return summary, ("MoveTo", f"{rel_door}"), next_reasoning, next_idx

    def _pursue(self, subgoal: str, subgoal_index: int = 0) -> Tuple[str, List[str], int]:
        self._active_subgoal = subgoal
        self._last_judge_completed_final_subgoal = False
        attempts: List[str] = []
        stop_exit_note = self._should_stop_before_returning_exit_subgoal(subgoal, subgoal_index)
        if stop_exit_note is not None:
            self._note(stop_exit_note)
            attempts.append(stop_exit_note)
            return "complete", attempts, len(self.plan) - 1
        if self._total_calls > 0 and self._is_satisfied_room_reveal_subgoal(subgoal):
            place = self._current_map_place()
            pos_str = f" at area coordinate {place[1]}" if place is not None else ""
            note = (
                f"All reachable map edges in this room are already revealed{pos_str} "
                f"(0 unexplored edge squares remaining), completing: {subgoal}"
            )
            self._note(note)
            attempts.append(note)
            return "complete", attempts, subgoal_index
        subgoal_places: List[Tuple[int, Tuple[int, int]]] = []
        start_subgoal_place = self._current_map_place()
        if start_subgoal_place is not None:
            subgoal_places.append(start_subgoal_place)
        failed_attempts = 0
        iterations = 0
        det_chain_count = 0
        queued_decision: Optional[Tuple[Tuple[str, Optional[str]], str]] = None
        while failed_attempts < self.MAX_SUBGOAL_ATTEMPTS and iterations < self.MAX_SUBGOAL_ITERATIONS:
            if self._env_done():
                return "env_done", attempts, subgoal_index
            if self._out_of_calls():
                return "out_of_calls", attempts, subgoal_index
            if self._total_calls > 0:
                self._settle_free_roam()
            self._sync_dialogue_failure_state()
            in_dialogue_now = self._is_in_dialogue()
            if (in_dialogue_now and not self._dialogue_clear_failed) or (
                not in_dialogue_now and self._effective_state() != AgentState.FREE_ROAM
            ):
                queued_decision = None
                before = self._current_frame()
                self._perceive(before)
                if self._is_in_dialogue(before):
                    handled = self._clear_pending_dialogue(attempts)
                    request_label = "Dialogue(clear open dialogue)"
                else:
                    state_chain, handled = self._handle_interruption()
                    prefix = "Cleared" if handled.get("succeeded") else "Could not clear"
                    note = f"{prefix} pending {state_chain} ({handled['reason']}){self._dialogue_snippet(handled)}"
                    self._note(note)
                    attempts.append(note)
                    request_label = f"Interrupt({state_chain})"
                if self._battles_lost():
                    self._note("the player lost a battle and blacked out")
                    return "lost_battle", attempts, subgoal_index
                if self._env_done():
                    return "env_done", attempts, subgoal_index
                if handled and handled.get("succeeded"):
                    complete, summary, reached, replan_needed = self._judge(
                        subgoal, request_label, handled, subgoal_index)
                    self._note(summary)
                    attempts.append(f"Dialogue(): {summary}")
                    if complete:
                        return "complete", attempts, reached
                    if replan_needed:
                        return "stuck", attempts, subgoal_index
                if self._out_of_calls():
                    return "out_of_calls", attempts, subgoal_index
            iterations += 1
            frame = self._current_frame()
            self._perceive(frame)
            before_effective_state = self._effective_state(frame)
            before_place = self._current_map_place()
            self._track_place(subgoal_places, before_place)
            prior_stops = list(self._leg_stops)
            if queued_decision is not None:
                decision, decision_reasoning = queued_decision
                queued_decision = None
            else:
                decision, decision_reasoning = self._decide(subgoal, attempts, frame)
            if decision is None:
                attempts.append("the reply could not be read, so nothing was done")
                failed_attempts += 1
                continue
            action, argument = decision
            is_move_action = ACTIONS[action][0] in MOVE_TAGS
            leg_initial_state = None
            result, task = self._run_action(action, argument, frame)
            if action == "Free" and result.get("reason") == "move_interrupted":
                is_move_action = True
            if "report" in result and getattr(result["report"], "initial_state", None) is not None:
                leg_initial_state = result["report"].initial_state
            after_place = self._record_map_stop()
            move_tag = self._format_leg_movement(before_place, after_place, prior_stops, is_move_action=is_move_action)
            request = f"{action}({task})"
            exec_blocked = self._record_leg_blocked_moves(request)
            ended = self._leg_end_status(request, attempts)
            if ended is not None:
                return ended, attempts, subgoal_index

            wild_resumes = 0
            leg_start_place = before_place
            current_task = task
            current_argument = argument if action == "Free" else task
            while (
                is_move_action
                and not result["succeeded"]
                and (
                    (self._is_in_dialogue() and not self._dialogue_clear_failed)
                    or (not self._is_in_dialogue() and self._effective_state() != AgentState.FREE_ROAM)
                )
                and wild_resumes < self.MAX_WILD_MOVE_RESUMES
                and not self._env_done()
                and not self._battles_lost()
                and self._total_calls < self._max_total_calls
            ):
                if self._calls > 0:
                    self._calls -= 1
                interrupt_frame = self._current_frame()
                was_top_box_interrupt = (
                    self._agent_state() == AgentState.IN_MENU
                    and has_top_dialogue_box(interrupt_frame)
                    and not has_menu_cursor(interrupt_frame)
                )
                seed_crops = getattr(self.last_executor, "dialogue_crops", None)
                state, handled = self._handle_interruption(
                    initial_dialogue_crops=seed_crops,
                    from_move_interruption=True,
                )
                if leg_initial_state is not None:
                    handled["report"].initial_state = leg_initial_state
                after_place = self._record_map_stop()
                move_tag = self._format_leg_movement(
                    before_place, after_place, prior_stops, is_move_action=is_move_action)
                ended = self._note_interrupted_leg(request, state, handled, move_tag, attempts)
                if ended is not None:
                    return ended, attempts, subgoal_index
                self._track_place(subgoal_places, after_place)
                can_resume, resumed_task, already_completed = self._prepare_wild_move_resume(
                    action,
                    current_task,
                    leg_start_place,
                    after_place,
                    state,
                    handled,
                    allow_async_dialogue=bool(
                        not exec_blocked
                        and (was_top_box_interrupt or (action == "Free" and result.get("reason") == "move_interrupted"))
                    ),
                    current_argument=current_argument,
                )
                if already_completed:
                    handled["succeeded"] = True
                    result = handled
                    break
                if not can_resume or resumed_task is None:
                    result = {"_interruption_handled": (state, handled)}
                    break
                wild_resumes += 1
                leg_start_place = after_place
                current_task = resumed_task
                resume_frame = self._current_frame()
                self._perceive(resume_frame)
                if action == "Free":
                    current_argument = resumed_task
                    result, current_task = self._run_action(action, current_argument, resume_frame)
                else:
                    move_tag_name = ACTIONS[action][0]
                    result = self._move(move_tag_name, current_task, counted=True)
                if leg_initial_state is not None and "report" in result:
                    result["report"].initial_state = leg_initial_state
                if handled.get("dialogue"):
                    combined_diag = "\n".join(filter(None, [handled.get("dialogue"), result.get("dialogue")]))
                    if combined_diag:
                        result["dialogue"] = combined_diag
                after_place = self._record_map_stop()
                move_tag = self._format_leg_movement(
                    before_place, after_place, prior_stops, is_move_action=is_move_action)
                exec_blocked.update(self._record_leg_blocked_moves(request))
                ended = self._leg_end_status(request, attempts)
                if ended is not None:
                    return ended, attempts, subgoal_index

            if "_interruption_handled" in result:
                state, handled = result["_interruption_handled"]
                if handled.get("succeeded"):
                    complete, summary, reached, replan_needed = self._judge(
                        subgoal, f"{request} (cleared {state})", handled, subgoal_index,
                        move_tag=move_tag, decision_reasoning=decision_reasoning)
                    self._note_leg_summary(request, summary, move_tag, attempts)
                    if complete:
                        return "complete", attempts, reached
                    if replan_needed:
                        return "stuck", attempts, subgoal_index
                if not is_move_action or not handled.get("succeeded"):
                    failed_attempts += 1
                continue

            if result["succeeded"] and self._effective_state() == AgentState.FREE_ROAM and not self._env_done():
                step_before_settle = getattr(getattr(self._env, "_emulator", None), "step_count", None)
                self._settle_free_roam()
                step_after_settle = getattr(getattr(self._env, "_emulator", None), "step_count", None)
                if step_after_settle != step_before_settle:
                    result["report"].final_state = self._env.get_info()
                    after_place = self._record_map_stop()
                    move_tag = self._format_leg_movement(
                        before_place, after_place, prior_stops, is_move_action=is_move_action)
                if self._env_done():
                    note = f"{request} used up the last of the environment's steps"
                    self._note(note)
                    attempts.append(note)
                    return "env_done", attempts, subgoal_index

            if (result["succeeded"]
                    and (self._is_in_dialogue() or self._effective_state() != AgentState.FREE_ROAM)
                    and not self._env_done()
                    and self._total_calls < self._max_total_calls):
                _, follow_up = self._handle_interruption(
                    dialogue_task="clear the dialogue that followed the action")
                combined_text = "\n".join(filter(None, [result.get("dialogue"), follow_up.get("dialogue")]))
                if combined_text:
                    result["dialogue"] = combined_text
                result["report"].final_state = follow_up["report"].final_state
                if result["tag"] == "menu":
                    follow_up["report"].initial_state = result["report"].initial_state
                    combined_notes = "\n".join(filter(None, [result.get("notes"), follow_up.get("notes")]))
                    if combined_notes:
                        follow_up["notes"] = combined_notes
                        follow_up["report"].notes = combined_notes
                    if combined_text:
                        follow_up["dialogue"] = combined_text
                    result = follow_up
                ended = self._leg_end_status(request, attempts)
                if ended is not None:
                    return ended, attempts, subgoal_index
                after_place = self._record_map_stop()
                move_tag = self._format_leg_movement(
                    before_place, after_place, prior_stops, is_move_action=is_move_action)

            after_in_dialogue = self._is_in_dialogue()
            should_handle_interruption = (
                not result["succeeded"]
                and (self._effective_state() != AgentState.FREE_ROAM or after_in_dialogue)
                and self._total_calls < self._max_total_calls
                and not (
                    after_in_dialogue
                    and (
                        action == "Dialogue"
                        or before_effective_state == AgentState.IN_DIALOGUE
                        or self._dialogue_clear_failed
                    )
                )
            )
            if should_handle_interruption:
                if is_move_action and self._calls > 0:
                    self._calls -= 1
                seed_crops = getattr(self.last_executor, "dialogue_crops", None) if is_move_action else None
                seed_battle_instructions = task if (action == "Battle" and result.get("reason") == "left_battle_to_menu") else None
                state, handled = self._handle_interruption(
                    initial_dialogue_crops=seed_crops,
                    initial_battle_instructions=seed_battle_instructions,
                    from_move_interruption=bool(is_move_action),
                )
                combined_text = "\n".join(filter(None, [result.get("dialogue"), handled.get("dialogue")]))
                if combined_text:
                    handled["dialogue"] = combined_text
                combined_notes = "\n".join(filter(None, [result.get("notes"), handled.get("notes")]))
                if combined_notes:
                    handled["notes"] = combined_notes
                    handled["report"].notes = combined_notes
                if leg_initial_state is not None:
                    handled["report"].initial_state = leg_initial_state
                after_place = self._record_map_stop()
                move_tag = self._format_leg_movement(
                    before_place, after_place, prior_stops, is_move_action=is_move_action)
                ended = self._note_interrupted_leg(request, state, handled, move_tag, attempts)
                if ended is not None:
                    return ended, attempts, subgoal_index
                if handled.get("succeeded"):
                    if action == "Interact" and (result.get("dialogue") or handled.get("dialogue") or handled.get("succeeded")):
                        self._record_interacted_target_places(
                            task,
                            before_place,
                            after_place,
                            from_battle_interruption=("battle" in str(state or "").lower()),
                        )
                    compact_cont = (
                        self._try_deterministic_compact_room_continuation(
                            subgoal=subgoal,
                            subgoal_index=subgoal_index,
                            action=action,
                            task=task,
                            request=request,
                            result=handled,
                            before_place=before_place,
                            after_place=after_place,
                            from_interruption=True,
                            interruption_state=state,
                            chain_count=det_chain_count,
                        )
                        if action == "Interact"
                        else None
                    )
                    if compact_cont is not None:
                        det_chain_count += 1
                        summary, next_decision, next_reasoning, new_idx, room_complete = compact_cont
                        if new_idx != subgoal_index and self.plan and 0 <= new_idx < len(self.plan):
                            subgoal_index = new_idx
                            subgoal = self.plan[subgoal_index]
                            self._active_subgoal = subgoal
                        self._note_leg_summary(request, summary, move_tag, attempts)
                        self._track_place(subgoal_places, after_place)
                        if room_complete:
                            return "complete", attempts, subgoal_index
                        if next_decision is not None:
                            queued_decision = (next_decision, next_reasoning)
                        continue
                    complete, summary, reached, replan_needed = self._judge(
                        subgoal, f"{request} (cleared {state})", handled, subgoal_index,
                        move_tag=move_tag, decision_reasoning=decision_reasoning)
                    self._note_leg_summary(request, summary, move_tag, attempts)
                    if complete:
                        return "complete", attempts, reached
                    if replan_needed:
                        return "stuck", attempts, subgoal_index
                self._track_place(subgoal_places, after_place)
                if not is_move_action or not handled.get("succeeded"):
                    failed_attempts += 1
                if self._is_dialogue_unrecoverable():
                    return "stuck", attempts, subgoal_index
                continue

            if (
                not result["succeeded"]
                and is_move_action
                and before_place is not None
                and after_place is not None
                and before_place[0] != after_place[0]
            ):
                result["succeeded"] = True
                result["reason"] = "arrived"

            if is_move_action and before_place is not None and after_place is not None and before_place != after_place:
                self._leg_departures.append((before_place, request, after_place))

            if not result["succeeded"]:
                if is_move_action and not result["report"].steps and self._calls > 0:
                    self._calls -= 1
                if (
                    result["reason"] in ("move_blocked", "out_of_steps")
                    and before_effective_state == AgentState.FREE_ROAM
                    and not after_in_dialogue
                    and self._agent_state() == AgentState.FREE_ROAM
                ):
                    if not exec_blocked:
                        move_dir = None
                        if result.get("notes"):
                            m_dir = re.search(
                                r"(?:Blocked|Stopped|Could not finish).*moving\s+(up|down|left|right)",
                                str(result.get("notes")),
                                re.IGNORECASE,
                            )
                            if m_dir:
                                move_dir = m_dir.group(1).lower()
                        if move_dir is None and action == "MoveOff":
                            move_dir = parse_edge_direction(task)
                        if move_dir is None and action == "Free":
                            m_dir = re.search(r"\b(up|down|left|right|north|south|west|east)\b", task, re.IGNORECASE)
                            if m_dir:
                                aliases = {"north": "up", "south": "down", "west": "left", "east": "right"}
                                move_dir = aliases.get(m_dir.group(1).lower(), m_dir.group(1).lower())
                        if move_dir:
                            recorded = None
                            recorder = getattr(self._env, "record_blocked_step", None)
                            if callable(recorder):
                                try:
                                    recorded = recorder(direction=move_dir)
                                except Exception:  # noqa: BLE001
                                    recorded = None
                            if recorded is not None:
                                detail = f"{request} -> {result['reason']}"
                                target_places = [after_place] if after_place is not None else [before_place]
                                for place_key in (p for p in target_places if p is not None):
                                    dir_list = self._blocked_moves.setdefault(place_key, {}).setdefault(move_dir, [])
                                    if detail not in dir_list:
                                        dir_list.append(detail)
                note_detail = " ".join(str(result.get("notes") or "").split())
                note = f"{request} did not work: {result['reason']}" + (
                    f" ({note_detail[:160]})" if note_detail else "")
                if move_tag:
                    note = f"{move_tag} {note}"
                self._note(note)
                attempts.append(note)
                failed_attempts += 1
                if self._is_dialogue_unrecoverable():
                    return "stuck", attempts, subgoal_index
                if (
                    result["reason"] == "move_blocked"
                    and is_move_action
                    and self._should_replan_blocked_subgoal_for_task_fallback(subgoal, subgoal_index)
                ):
                    return "stuck", attempts, subgoal_index
                continue

            made_progress = is_move_action and self._made_new_subgoal_progress(before_place, after_place, subgoal_places)
            field_move_cont = (
                self._try_deterministic_post_field_move_continuation(
                    subgoal=subgoal,
                    subgoal_index=subgoal_index,
                    action=action,
                    task=task,
                    request=request,
                    result=result,
                    after_place=after_place,
                    chain_count=det_chain_count,
                )
                if action in ("Menu", "Interact", "Free")
                else None
            )
            if field_move_cont is not None:
                det_chain_count += 1
                summary, next_decision, next_reasoning, new_idx = field_move_cont
                if new_idx != subgoal_index and self.plan and 0 <= new_idx < len(self.plan):
                    subgoal_index = new_idx
                    subgoal = self.plan[subgoal_index]
                    self._active_subgoal = subgoal
                self._note_leg_summary(request, summary, move_tag, attempts)
                self._track_place(subgoal_places, after_place)
                queued_decision = (next_decision, next_reasoning)
                continue
            compact_cont = (
                self._try_deterministic_compact_room_continuation(
                    subgoal=subgoal,
                    subgoal_index=subgoal_index,
                    action=action,
                    task=task,
                    request=request,
                    result=result,
                    before_place=before_place,
                    after_place=after_place,
                    from_interruption=False,
                    chain_count=det_chain_count,
                )
                if action in ("MoveTo", "Interact")
                else None
            )
            if compact_cont is not None:
                det_chain_count += 1
                summary, next_decision, next_reasoning, new_idx, room_complete = compact_cont
                if new_idx != subgoal_index and self.plan and 0 <= new_idx < len(self.plan):
                    subgoal_index = new_idx
                    subgoal = self.plan[subgoal_index]
                    self._active_subgoal = subgoal
                self._note_leg_summary(request, summary, move_tag, attempts)
                self._track_place(subgoal_places, after_place)
                if room_complete:
                    return "complete", attempts, subgoal_index
                if next_decision is not None:
                    queued_decision = (next_decision, next_reasoning)
                continue
            warp_comp = (
                self._try_deterministic_warp_completion(
                    subgoal=subgoal,
                    subgoal_index=subgoal_index,
                    action=action,
                    request=request,
                    result=result,
                    before_place=before_place,
                    after_place=after_place,
                )
                if (is_move_action or action == "Free")
                else None
            )
            if warp_comp is not None:
                summary, reached_idx = warp_comp
                self._note_leg_summary(request, summary, move_tag, attempts)
                if self.plan and reached_idx >= len(self.plan) - 1:
                    self._last_judge_completed_final_subgoal = True
                return "complete", attempts, reached_idx
            det_cont = (
                self._try_deterministic_corridor_continuation(
                    subgoal=subgoal,
                    subgoal_index=subgoal_index,
                    action=action,
                    task=task,
                    request=request,
                    result=result,
                    before_place=before_place,
                    after_place=after_place,
                    move_tag=move_tag,
                    made_progress=made_progress,
                    chain_count=det_chain_count,
                )
                if is_move_action
                else None
            )
            if det_cont is not None:
                det_chain_count += 1
                summary, next_decision, next_reasoning = det_cont
                target_sg_idx = getattr(self, "_last_corridor_continuation_subgoal_index", None)
                if (
                    self.plan
                    and target_sg_idx is not None
                    and target_sg_idx > subgoal_index
                    and 0 <= target_sg_idx < len(self.plan)
                ):
                    subgoal_index = target_sg_idx
                    subgoal = self.plan[subgoal_index]
                    self._active_subgoal = subgoal
                elif (
                    self.plan
                    and subgoal_index + 1 < len(self.plan)
                    and (
                        action == "MoveTo"
                        or (
                            next_decision is not None
                            and next_decision[0] == "MoveTo"
                            and getattr(self, "_last_chained_portal_move_to", False)
                            and not self._is_portal_entry_subgoal(subgoal)
                            and self._is_portal_entry_subgoal(self.plan[subgoal_index + 1])
                        )
                    )
                ):
                    subgoal_index += 1
                    subgoal = self.plan[subgoal_index]
                    self._active_subgoal = subgoal
                self._note_leg_summary(request, summary, move_tag, attempts)
                self._track_place(subgoal_places, after_place)
                if next_decision is not None:
                    queued_decision = (next_decision, next_reasoning)
                continue

            chained_legs = det_chain_count
            det_chain_count = 0
            complete, summary, reached, replan_needed = self._judge(
                subgoal, request, result, subgoal_index, move_tag=move_tag,
                decision_reasoning=decision_reasoning)
            if complete and chained_legs > 0:
                _, movement_window_end = self._movement_subgoal_window(subgoal, subgoal_index)
                is_until_visible_sg = bool(
                    re.search(
                        r"\buntil\b[^.]*\b(?:visible|in\s+view|on\s+screen|comes?\s+into\s+view)\b",
                        subgoal or "",
                        re.IGNORECASE,
                    )
                )
                if (
                    movement_window_end > subgoal_index
                    and reached < movement_window_end
                    and not (is_until_visible_sg and reached == subgoal_index)
                ):
                    target_bump = min(subgoal_index + chained_legs, movement_window_end)
                    bumped = reached
                    same_segment = (
                        before_place is not None
                        and after_place is not None
                        and before_place[0] == after_place[0]
                    )
                    for k_idx in range(reached + 1, target_bump + 1):
                        cand_sg = self.plan[k_idx] if (self.plan and 0 <= k_idx < len(self.plan)) else ""
                        if same_segment and self._is_portal_entry_subgoal(cand_sg):
                            break
                        if self._unreached_explicit_coordinate_subgoal_note(
                            cand_sg,
                            self._last_perceived_kinds,
                            subgoal_index=k_idx,
                            reached_index=k_idx,
                        ) is not None:
                            break
                        bumped = k_idx
                    if bumped != reached and bumped >= len(self.plan) - 1:
                        self._last_judge_completed_final_subgoal = False
                    reached = bumped
            self._note_leg_summary(request, summary, move_tag, attempts)
            if complete:
                return "complete", attempts, reached
            if replan_needed:
                return "stuck", attempts, subgoal_index
            self._track_place(subgoal_places, after_place)
            if not made_progress:
                failed_attempts += 1
        return "stuck", attempts, subgoal_index

    def _digest(self, status: str, reason: Optional[str], summary: Optional[str]) -> str:
        lines = [f"Task: {self._task}"]
        if self._guidance:
            lines.append(f"Guidance: {self._guidance}")
        lines.append(f"Outcome: {status}" + (f" ({reason})" if reason else ""))
        if summary:
            lines.append(f"Final check: {summary}")
        if self.plan:
            lines.append("Last plan:")
            lines += [f"{n + 1}. {subgoal}" for n, subgoal in enumerate(self.plan)]
        lines.append("What happened, in order:")
        lines += [f"- {entry}" for entry in self.report.narrative] or ["- (nothing was recorded)"]
        texts = [report for report in self.report.executor_reports if report.notes and report.notes.strip()]
        if texts:
            lines.append("Text seen along the way, in order:")
            lines += [f"- while doing \"{report.task}\": {report.notes.strip()}" for report in texts]
        return "\n".join(lines)

    def _out_of_calls_reason(self) -> str:
        if self._calls >= self._max_steps:
            return f"Used all {self._max_steps} executor calls."
        return f"Used all {self._max_total_calls} total executor calls."

    def _finish(self, status: str, reason: Optional[str] = None, summary: Optional[str] = None) -> dict:
        self.report.digest = self._digest(status, reason, summary)
        return {
            "status": status,
            "reason": reason,
            "summary": summary,
            "plan": list(self.plan),
            "narrative": list(self.report.narrative),
            "executor_calls": self._calls,
            "total_executor_calls": self._total_calls,
        }

    def _evaluate(self) -> Optional[dict]:
        self._opening_forced_warp_note: Optional[str] = None
        before_eval_place = self._current_map_place()
        self._settle_free_roam()
        after_settle_place = self._record_map_stop()
        if before_eval_place is not None and after_settle_place is not None and before_eval_place[0] != after_settle_place[0]:
            self._start_place = after_settle_place
            self._record_opening_script_forced_warp(before_eval_place, after_settle_place)
        self._clear_pending_interruption()
        after_clear_place = self._current_map_place()
        if after_clear_place is not None and self._start_place is not None and after_clear_place[0] != self._start_place[0]:
            self._start_place = after_clear_place
        if self._battles_lost():
            return self._finish("lost_battle", "The player lost a battle and blacked out.")
        frame = self._current_frame()
        self._perceive(frame)
        if self._is_inaccessible_opening_forced_warp_task():
            return self._finish("quit", self._opening_forced_warp_note)
        self.plan = self._plan_subgoals(frame)
        if not self.plan:
            return self._finish("no_plan", "The planner did not produce any subgoals.")

        replans = 0
        continuation_replans = 0
        calls_at_plan_start = self._calls
        all_subgoals_judged = True
        index = 0
        while index < len(self.plan):
            self._maybe_insert_untalked_room_npc_before_exit(index)
            subgoal = self.plan[index]
            outcome, attempts, reached_index = self._pursue(subgoal, index)

            if outcome == "complete":
                if reached_index > index:
                    all_subgoals_judged = False
                index = max(index, reached_index) + 1
                if index < len(self.plan):
                    if not self._out_of_calls() and not self._env_done():
                        continue
                    self._settle_free_roam()
                    frame = self._current_frame()
                    self._perceive(frame)
                    complete, summary = self._task_check(frame, can_continue=False)
                    if complete:
                        return self._finish("completed", None, summary)
                    if self._env_done():
                        return self._finish("env_done",
                                            "The environment ran out of steps before the plan was finished.",
                                            summary)
                    return self._finish("out_of_calls", self._out_of_calls_reason(), summary)
                self._settle_free_roam()
                self._clear_pending_interruption()
                if self._battles_lost():
                    return self._finish("lost_battle", "The player lost a battle and blacked out.")
                frame = self._current_frame()
                self._perceive(frame)
                auto_building_sg = self._auto_small_building_traversal_or_exit_subgoal()
                if auto_building_sg is not None:
                    self.plan.append(auto_building_sg)
                    all_subgoals_judged = True
                    continue
                can_continue = (
                    continuation_replans < self.MAX_CONTINUATION_REPLANS
                    and not self._out_of_calls()
                    and not self._env_done()
                    and self._calls > calls_at_plan_start
                )
                local_kinds = self._current_local_kinds()
                unfinished_note = self._continuation_unfinished_note(local_kinds, can_continue=can_continue)
                if (
                    unfinished_note is None
                    and (
                        len(self.plan) == 1
                        or all_subgoals_judged
                        or getattr(self, "_last_judge_completed_final_subgoal", False)
                    )
                    and self._effective_state(frame) == AgentState.FREE_ROAM
                    and not self._is_in_dialogue(frame)
                    and self.report.narrative
                ):
                    judge_summary = re.sub(
                        r"^\[Area coordinate:[^\]]*\]\s*",
                        "",
                        self.report.narrative[-1],
                    ).strip() or self.report.narrative[-1]
                    return self._finish("completed", None, judge_summary)
                complete, summary = self._task_check(frame, can_continue=can_continue)
                if complete:
                    return self._finish("completed", None, summary)
                if not can_continue:
                    return self._finish("plan_done_task_incomplete",
                                        "Worked through the plan without finishing the task.",
                                        summary)
                self._note(f"The plan was finished but the task is not done: {summary}")
                calls_at_plan_start = self._calls
                self.plan = self._plan_subgoals(frame)
                continuation_replans += 1
                all_subgoals_judged = True
                if not self.plan:
                    return self._finish("plan_done_task_incomplete",
                                        "Worked through the plan without finishing the task.",
                                        summary)
                index = 0
                continue

            if outcome == "env_done":
                frame = self._current_frame()
                self._perceive(frame)
                complete, summary = self._task_check(frame, can_continue=False)
                return self._finish("completed" if complete else "env_done",
                                    None if complete else "The environment ran out of steps "
                                                          "before the plan was finished.",
                                    summary)

            if outcome == "out_of_calls":
                summary = None
                if self.report.narrative and not self._env_done():
                    self._settle_free_roam()
                    frame = self._current_frame()
                    if self._agent_state() == AgentState.FREE_ROAM and not self._is_in_dialogue(frame):
                        self._perceive(frame)
                        complete, summary = self._task_check(frame, can_continue=False)
                        if complete:
                            return self._finish("completed", None, summary)
                return self._finish("out_of_calls", self._out_of_calls_reason(), summary)

            if outcome == "lost_battle":
                return self._finish("lost_battle", "The player lost a battle and blacked out.")

            if (
                replans >= self.MAX_REPLANS
                or self._is_dialogue_unrecoverable()
                or (
                    self._is_in_dialogue()
                    and self._dialogue_clear_failed
                    and self._is_dialogue_closing_subgoal(subgoal)
                )
            ):
                return self._finish("stuck", f"Could not achieve: {subgoal}")
            frame = self._current_frame()
            self._perceive(frame)
            decision, reason, subgoals = self._reconsider(subgoal, attempts, frame)
            replans += 1
            if decision == "quit":
                return self._finish("quit", reason)
            if (
                self._is_in_dialogue()
                and self._dialogue_clear_failed
                and self._is_dialogue_closing_subgoal(subgoal)
                and subgoals
                and self._is_dialogue_closing_subgoal(subgoals[0])
            ):
                return self._finish("stuck", f"Could not achieve: {subgoal}")
            calls_at_plan_start = self._calls
            self.plan = subgoals
            index = 0

        return self._finish("no_plan", "The plan became empty while working through it.")
