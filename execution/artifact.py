from __future__ import annotations

import functools
import os
import pickle
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from utils import file_makedir, log_error, log_info

EPISODE_DIR_RE = re.compile(r"episode_(\d+)")


def episode_dirs(strategist_dir: str) -> Dict[int, str]:
    if not os.path.isdir(strategist_dir):
        return {}
    found = {}
    for entry in os.listdir(strategist_dir):
        match = EPISODE_DIR_RE.fullmatch(entry)
        if match:
            found[int(match.group(1))] = os.path.join(strategist_dir, entry)
    return found


def update(method):
    @functools.wraps(method)
    def wrapper(self, *args, episode_number: int, **kwargs):
        result = method(self, *args, **kwargs)
        if episode_number > 0 or self.last_written is None:
            self.last_written = episode_number
        self._dirty = True
        return result
    return wrapper


class StrategistArtifact(ABC):
    # Names of instance attributes that are not pickled.
    _TRANSIENT: Tuple[str, ...] = ()

    last_written: Optional[int] = None
    _dirty: bool = False

    @abstractmethod
    def diff(self, old: "StrategistArtifact") -> Dict[str, Any]:
        raise NotImplementedError

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        for name in self._TRANSIENT:
            state.pop(name, None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        for name in self._TRANSIENT:
            self.__dict__.setdefault(name, None)

    @classmethod
    def _filename(cls) -> str:
        return f"{cls.__name__.lower()}.pkl"

    @classmethod
    def _episode_path(cls, strategist_dir: str, episode_number: int) -> str:
        return os.path.join(strategist_dir, f"episode_{episode_number}", cls._filename())

    @classmethod
    def saved_episodes(cls, strategist_dir: str, upto: Optional[int] = None) -> List[int]:
        return sorted(n for n, path in episode_dirs(strategist_dir).items()
                      if (upto is None or n <= upto) and os.path.exists(os.path.join(path, cls._filename())))

    @classmethod
    def exists(cls, strategist_dir: str, upto: Optional[int] = None) -> bool:
        return bool(cls.saved_episodes(strategist_dir, upto))

    @classmethod
    def latest_path(cls, strategist_dir: str, upto: Optional[int] = None) -> Optional[str]:
        saved = cls.saved_episodes(strategist_dir, upto)
        return cls._episode_path(strategist_dir, saved[-1]) if saved else None

    def save(self, strategist_dir: str, episode_number: int, parameters: Optional[dict] = None) -> Optional[str]:
        path = self._episode_path(strategist_dir, episode_number)
        if not getattr(self, "_dirty", False) and self.last_written is not None and self.last_written != episode_number:
            if os.path.exists(path):
                return path
            if os.path.isdir(strategist_dir):
                prev_path = self.latest_path(strategist_dir, episode_number)
                if prev_path and os.path.exists(prev_path) and os.path.abspath(prev_path) != os.path.abspath(path):
                    file_makedir(path)
                    try:
                        os.link(prev_path, path)
                        return path
                    except OSError:
                        import shutil
                        try:
                            shutil.copy2(prev_path, path)
                            return path
                        except OSError:
                            pass
        if not os.path.isdir(strategist_dir):
            log_error(f"Cannot save {self.__class__.__name__} under {strategist_dir!r}, which "
                      "does not exist.", parameters)
        self.last_written = episode_number
        self._dirty = False
        file_makedir(path)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, strategist_dir: str, episode_number: Optional[int] = None,
             parameters: Optional[dict] = None) -> Any:
        if episode_number is None:
            episodes = cls.saved_episodes(strategist_dir)
            if not episodes:
                log_error(f"No saved {cls.__name__} found under {strategist_dir!r}.", parameters)
            episode_number = max(episodes)
            path = cls._episode_path(strategist_dir, episode_number)
            with open(path, "rb") as f:
                obj = pickle.load(f)
            log_info(f"Loaded {cls.__name__} from episode {episode_number} at {path}", parameters)
        else:
            path = cls._episode_path(strategist_dir, episode_number)
            if not os.path.exists(path):
                log_error(f"No saved {cls.__name__} for episode {episode_number} at {path}.", parameters)
            with open(path, "rb") as f:
                obj = pickle.load(f)
        obj.last_written = episode_number
        obj._dirty = False
        return obj
