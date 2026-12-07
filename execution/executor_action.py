from typing import Tuple, List, Dict, Any, Optional, Callable
from abc import ABC, abstractmethod


def coord_to_string(coord: Tuple[int, int]) -> str:
    x, y = coord
    parts = []
    if x > 0:
        parts.append(f"{x} steps to right from you")
    elif x < 0:
        parts.append(f"{-x} steps to left from you")
    if y > 0:
        parts.append(f"{y} steps up from you")
    elif y < 0:
        parts.append(f"{-y} steps down from you")
    return "(" + ", ".join(parts) + ")"


def coords_to_string(coords: List[Tuple[int, int]]) -> str:
    return "[" + ", ".join(coord_to_string(c) for c in coords) + "]"


class ExecutorAction(ABC):
    """Passive action an Executor calls to read the game state; never calls ``emulator.step``."""

    def __init__(self, vlm_call: Callable[..., Any], parameters: Dict[str, Any]) -> None:
        self._vlm_call = vlm_call
        self._parameters = parameters

    @abstractmethod
    def _execute(self, info: Dict[str, Dict[str, Any]], **kwargs) -> Tuple[Dict[str, Any], int]:
        raise NotImplementedError

    def is_valid(self, info: Dict[str, Dict[str, Any]], **kwargs) -> Tuple[bool, Optional[str]]:
        return True, None

    @classmethod
    @abstractmethod
    def verbalize(cls) -> str:
        # The invocation syntax must not contain ``:``; use ``=`` for arguments.
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def string_to_kwargs(cls, action_str: str) -> Dict[str, Any]:
        raise NotImplementedError

    def execute(self, info: Dict[str, Dict[str, Any]], **kwargs) -> Tuple[Optional[Dict[str, Any]], Optional[int]]:
        valid, reason = self.is_valid(info, **kwargs)
        if not valid:
            return {"invalid": reason or "invalid call"}, None
        return self._execute(info, **kwargs)
