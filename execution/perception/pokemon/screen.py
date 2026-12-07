from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import numpy as np

from execution.game_api import AgentState
from execution.perception.pokemon import battle

CACHE_SIZE = 64
FADE = "fade"
CONFIRMATION = "confirmation"
CARD = "card"
BATTLE = "battle"
TOP_BOX = "top_box"
EVOLUTION = "evolution"
MODAL_PREVIEW = "modal_preview"
MENU = "menu"
DIALOGUE = "dialogue"
OVERWORLD = "overworld"
UNKNOWN = "unknown"
PRESS_KINDS = (UNKNOWN, CARD, TOP_BOX, DIALOGUE, MODAL_PREVIEW, EVOLUTION)
CHOICE_KINDS = (MENU, CONFIRMATION, BATTLE)


class ScreenState:
    def __init__(self, frame: np.ndarray, raw_state: Optional[AgentState] = None) -> None:
        self.frame = frame
        self.raw_state = raw_state
        self._seen = {}

    def _once(self, name: str, detector):
        if name not in self._seen:
            self._seen[name] = detector(self.frame)
        return self._seen[name]

    @property
    def bottom_box(self) -> bool:
        return self._once("bottom_box", battle.has_bottom_dialogue_box)

    @property
    def top_box(self) -> bool:
        return self._once("top_box", battle.has_top_dialogue_box)

    @property
    def menu_cursor(self) -> bool:
        return self._once("menu_cursor", battle.has_menu_cursor)

    @property
    def modal_preview(self) -> bool:
        return self._once("modal_preview", battle.has_modal_preview_box)

    @property
    def card(self) -> bool:
        return self._once("card", battle.is_pokedex_or_fullscreen_card_screen)

    @property
    def in_battle(self) -> bool:
        return self._once("in_battle", battle.is_battle_screen)

    @property
    def fade(self) -> bool:
        return self._once("fade", battle.is_blank_or_fade_frame)

    @property
    def evolution(self) -> bool:
        return self._once("evolution", battle.is_evolution_screen)

    @property
    def menu_ui(self) -> bool:
        return self._once("menu_ui", battle.is_overworld_menu_or_ui_screen)

    @property
    def tm_hm_prompt(self) -> bool:
        return self._once("tm_hm_prompt", battle.is_tm_hm_startup_dialogue_frame)

    @property
    def false_menu(self) -> bool:
        return self._once("false_menu", battle.is_false_overworld_menu_state)

    @property
    def confirmation(self):
        return self._once("confirmation", battle.read_overworld_confirmation_subbox_state)

    @property
    def fullscreen_card(self) -> bool:
        return self.card and not self.menu_cursor

    @property
    def top_box_dialogue(self) -> bool:
        return self.top_box and not self.card and not self.menu_cursor

    @property
    def kind(self) -> str:
        if "kind" not in self._seen:
            self._seen["kind"] = self._kind()
        return self._seen["kind"]

    def _kind(self) -> str:
        if self.fade:
            return FADE
        if self.confirmation is not None:
            return CONFIRMATION
        if self.fullscreen_card:
            return CARD
        if self.in_battle:
            return BATTLE
        if self.top_box_dialogue:
            return TOP_BOX
        if self.evolution:
            return EVOLUTION
        if self.modal_preview and not self.menu_cursor:
            return MODAL_PREVIEW
        if self.menu_ui or self.tm_hm_prompt or self.menu_cursor:
            return MENU
        if self.bottom_box:
            return DIALOGUE
        if self.raw_state in (None, AgentState.FREE_ROAM):
            return OVERWORLD
        if self.raw_state == AgentState.IN_MENU and self.false_menu:
            return OVERWORLD
        return UNKNOWN

    def remapped(self, raw_state: Optional[AgentState] = None) -> AgentState:
        raw = self.raw_state if raw_state is None else raw_state
        if raw == AgentState.IN_MENU and self.false_menu:
            return AgentState.FREE_ROAM
        if raw == AgentState.IN_DIALOGUE and (self.menu_ui or self.tm_hm_prompt) and not self.in_battle:
            return AgentState.IN_MENU
        return raw

    def effective(self, state: Optional[AgentState] = None) -> AgentState:
        state = self.remapped() if state is None else state
        if state == AgentState.IN_MENU:
            if not self.menu_cursor:
                if self.in_battle:
                    return AgentState.IN_BATTLE
                if self.top_box or self.evolution or self.card:
                    return AgentState.IN_DIALOGUE
                if self.false_menu:
                    return AgentState.FREE_ROAM
        elif state == AgentState.IN_DIALOGUE:
            if ((self.menu_ui or self.tm_hm_prompt) and not self.in_battle and not self.card
                    and not (self.top_box and not self.menu_cursor)):
                return AgentState.IN_MENU
        elif state == AgentState.FREE_ROAM:
            if self.bottom_box or self.modal_preview or self.card or (self.top_box and not self.menu_cursor):
                return AgentState.IN_DIALOGUE
        return state

    @property
    def waits_for_a_press(self) -> bool:
        return self.kind in PRESS_KINDS

    @property
    def has_choices(self) -> bool:
        return self.kind in CHOICE_KINDS


_cache: "OrderedDict[int, ScreenState]" = OrderedDict()


def screen_of(frame: np.ndarray, raw_state: Optional[AgentState] = None) -> ScreenState:
    key = id(frame)
    state = _cache.get(key)
    if state is None or state.frame is not frame:
        state = ScreenState(frame, raw_state)
        _cache[key] = state
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    else:
        _cache.move_to_end(key)
        if raw_state is not None and state.raw_state is None:
            state.raw_state = raw_state
            state._seen.pop("kind", None)
    return state
