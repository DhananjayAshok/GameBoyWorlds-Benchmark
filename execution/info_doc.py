from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import List, Optional

TASK_SECTION = "Task Understanding"
IMAGE_SECTION = "Image Understanding"


@dataclass
class Provenance:
    source: str = ""
    executor: Optional[str] = None
    controller_variant: Optional[str] = None
    model: Optional[str] = None
    trajectory_stem: Optional[str] = None
    built_at: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None

    @property
    def label(self) -> str:
        return self.source


@dataclass
class Entry:
    category: str
    description: str = ""
    examples: List[str] = field(default_factory=list)
    insights: List[str] = field(default_factory=list)
    frame: Optional[str] = None          # relative to the document's frames_root
    example_frames: List[str] = field(default_factory=list)
    init_states: List[str] = field(default_factory=list)
    source: Optional[str] = None

    # Absolute path to ``frame``, filled in by ``load_document``; not persisted.
    resolved_frame: Optional[str] = None

    def evidence_block(self, include_frame_note: bool = False) -> str:
        lines = [f"Category: {self.category}", f"Description: {self.description}"]
        if self.examples:
            lines.append("Examples:")
            lines.extend(f"- {e}" for e in self.examples)
        if include_frame_note and self.frame:
            lines.append("(a representative frame for this entry is shown as an image)")
        return "\n".join(lines)

    def insights_block(self) -> str:
        return "\n".join(f"- {i}" for i in self.insights)


@dataclass
class InfoDocument:
    game: str = ""
    task_entries: List[Entry] = field(default_factory=list)
    image_entries: List[Entry] = field(default_factory=list)
    provenance: Provenance = field(default_factory=Provenance)

    # Relative to ``storage_dir``; entry frame paths are relative to it.
    frames_root: str = ""

    @staticmethod
    def _check_section(section: str) -> None:
        if section not in (TASK_SECTION, IMAGE_SECTION):
            raise ValueError(
                f"Unknown info-document section {section!r}. "
                f"Expected {TASK_SECTION!r} or {IMAGE_SECTION!r}."
            )

    def entries(self, section: str) -> List[Entry]:
        self._check_section(section)
        return self.task_entries if section == TASK_SECTION else self.image_entries

    def copy(self) -> "InfoDocument":
        def copied(entries: List[Entry]) -> List[Entry]:
            return [replace(e, examples=list(e.examples), insights=list(e.insights),
                            example_frames=list(e.example_frames),
                            init_states=list(e.init_states))
                    for e in entries]

        return InfoDocument(
            game=self.game,
            task_entries=copied(self.task_entries),
            image_entries=copied(self.image_entries),
            provenance=replace(self.provenance),
            frames_root=self.frames_root,
        )
