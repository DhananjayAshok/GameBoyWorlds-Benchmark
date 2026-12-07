from __future__ import annotations

import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from execution.perception.pokemon.grid import cell_box, draw_box
from execution.strategist.pokemon.asking import field_values
from utils import log_warn
from utils.lm_inference import clean_value

# Per model call; the rest wait for the next episode end.
MAX_BATCH = 24
MAX_CANDIDATES = 8
# Unusable replies before the person or conversation is left as it is.
MAX_TRIES = 2

NPC_CARD_PROMPT = """You are looking at [GAME]. Image 1 is the game screen with one character outlined in red. Image 2 is that character enlarged. [CANDIDATES]Answer about the outlined character only.

Respond in exactly this format:
Kind: <person | trainer | pokemon | object>
Facing: <down | up | left | right>
Description: <one sentence on appearance and likely role, for example "bald man in a white coat, a scientist">
Same as: <the number of the matching earlier character, or None>
[STOP]

Kind: object means a statue, doll, machine or anything that is not a character. Facing is which way the character faces, as seen on the screen."""

NPC_CANDIDATES_BLOCK = """The images after those are characters already met; each is "[k] name: description, last seen in an area". The outlined character may be one of them seen from another side, or a different person who looks alike. Say "Same as: k" only if it is the same individual.
[LIST]
"""

NPC_JUDGE_PROMPT = """You are looking at [GAME]. Image 1 is the screen with one character outlined in red, now in [AREA]. The images after it are characters you met before who look exactly like it:
[LIST]
In this game many people share a look, so a look-alike in another place is usually a different person. Say it is the same person only if the story makes that likely (a rival, a professor, a character who travels).

Respond in exactly this format:
Same as: <number, or None>
Reason: <one short sentence>
[STOP]"""

NPC_SUMMARY_PROMPT = """In [GAME] the player just had this exchange [WITH] in [AREA]:
<<<[TEXT]>>>
[HINT]
Respond in exactly this format:
Summary: <one sentence: what was said and anything the player got or must do>
Speaker name: <the speaker's own name if the text gives it (for example "I'm PROF. HAZEL" or "HAZEL: ..."), else None>
Name type: <personal | class | None>
Outcome: <info | gift | battle | choice | other>
[STOP]

Name type: class means a trainer class such as YOUNGSTER or LASS rather than a personal name."""

KINDS = ("person", "trainer", "pokemon", "object")
OUTCOMES = ("info", "gift", "battle", "choice", "other")
NAME_TYPES = ("personal", "class")
TAG = re.compile(r"^\s*([A-Z][A-Z.' ]{1,12}):")
BATTLE_START_LINE_PATTERN = re.compile(
    r"^\s*(?:Wild\s+\S+.*?\s+appeared!|.+?\s+wants\s+to\s+(?:battle|fight)!|.+?\s+sent\s+out\s+\S+!)\s*$",
    re.IGNORECASE,
)
BATTLE_START_BLOCK_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:"
    r"Wild[ \t]+\S+(?:[ \t]+\S+)?(?:\r?\n[ \t]*|[ \t]+)appeared!"
    r"|[^\r\n!?]{1,25}?\bwants(?:\r?\n[ \t]*|[ \t]+)to(?:\r?\n[ \t]*|[ \t]+)(?:battle|fight)!"
    r"|[^\r\n!?]{1,25}?\bsent(?:\r?\n[ \t]*|[ \t]+)out(?:\r?\n[ \t]*|[ \t]+)\S+!"
    r"|Go!(?:\r?\n[ \t]*|[ \t]+)\S+!"
    r")[ \t]*$"
)
HEALING_SERVICE_PATTERN = re.compile(
    r"\b(?:Welcome\s+to\s+our\s+POK[eé]MON\s+CENTER|heal\s+your\s+POK[eé]MON\s+(?:back\s+)?to\s+perfect\s+health"
    r"|Your\s+POK[eé]MON\s+are\s+fighting\s+fit)\b",
    re.IGNORECASE,
)
SHOP_SERVICE_PATTERN = re.compile(
    r"(?:May\s+I\s+help\s+you\?|Is\s+there\s+anything\s+else\s+I\s+can\s+do\?"
    r"|That\s+will\s+be\s+[\s\S]*?OK\?|Here\s+you\s+are!\s*Thank\s+you!)",
    re.IGNORECASE,
)
ITEM_PICKUP_PATTERN = re.compile(
    r"^\s*(?!.*\b(?:KEY\s+POCKET|HM\s*0?\d)\b)"
    r"(?:[A-Za-z0-9.'♂♀\-]{1,12}\s+)?found\s+([A-Z0-9][A-Z0-9\s.'é\-]{1,22}?)!"
    r"(?:\s+(?:[A-Za-z0-9.'♂♀\-]{1,12}\s+)?put\s+the\s+[\s\S]{1,60}?\s+in\s+the\s+[A-Z0-9\s]+POCKET\.)?\s*$"
)
GIFT_OR_QUEST_PATTERN = re.compile(
    r"(?:(?i:\b(?:received|handed|delivered|gave\s+you|take\s+this|took\s+the|order\s+came\s+in)\b)"
    r"|\b[Gg]ot\s+(?:(?:a|an|the)\s+)?[A-Z0-9][A-Z0-9'é\-]*\b)"
)
NAMED_SPEAKER_INTRO_PATTERN = re.compile(
    r"(?:\b(?:I'm|I\s+am|My\s+name's|My\s+name\s+is)\s+(?!OK\b)(?:[A-Z]{2,}\b|\?{2,})|(?i:\b(?:GYM\s+LEADER|ELITE\s+FOUR|CHAMPION)\b))"
)
DECLINED_TRADE_PATTERN = re.compile(
    r"(?is)(?:"
    r"\b(?:want\s+to\s+trade|would\s+you\s+like\s+to\s+trade|looking\s+for\s+(?:a\s+|an\s+)?[A-Z0-9.'♂♀\-]+\s*[?!.]?\s*want\s+to\s+trade)\b"
    r".*\b(?:too\s+bad|don't\s+want\s+to|if\s+you\s+don't|you\s+don't\s+have)\b"
    r"|\bdo\s+you\s+have\s+(?:a\s+|an\s+)?[A-Z0-9.'♂♀\-]+\?\s*(?:want\s+to\s+trade[\s\S]*?)?(?:that's\s+too\s+bad|aw,?\s+too\s+bad|well,?\s+if\s+you\s+don't)"
    r")"
)
POKEMON_CRY_DIALOGUE_PATTERN = re.compile(
    r"^\s*([A-Z0-9♂♀.'\-]{2,12}):\s*([A-Za-z0-9!'’.,\-\s]{1,25}[!?.])\s*$"
)
EMPTY_CONTAINER_FLAVOR_PATTERN = re.compile(
    r"\b(?:only\s+trash(?:\s+here)?|nothing\s+in\s+here|nothing\s+inside|it's\s+empty|is\s+empty)\b",
    re.IGNORECASE,
)
HUMAN_SPEECH_TOKENS = frozenset({
    "hey", "wait", "hi", "hello", "yo", "what", "who", "where", "why", "how",
    "this", "that", "there", "here", "you", "me", "my", "we", "our", "your",
    "i", "i'm", "i'll", "it", "it's", "is", "are", "was", "were", "do", "don't",
    "can", "can't", "go", "come", "stop", "look", "see", "take", "one", "then",
    "gramps", "yes", "no", "ok", "okay", "thanks", "sorry", "please",
})
ACTIONABLE_DIALOGUE_PATTERN = re.compile(
    r"(?i)(?:"
    r"\b(?:received|handed|delivered|gave|gives|giving|obtained|found|recovered|got\s+(?:a|an|the|[A-Z0-9])|"
    r"take\s+this|took\s+the|order\s+came\s+in|give\s+you\s+a\s+gift|here's\s+the|here\s+you\s+go|"
    r"flashed|checked\s+the\s+player's|welcomes\s+them\s+aboard)\b"
    r"|\b(?:hm\s*0?\d|tm\s*0?\d\d?|badge|gym|leader|elite\s+four|champion|key\s+pocket|voucher|ticket|parcel|"
    r"old\s+rod|good\s+rod|super\s+rod|bike\s+shop|"
    r"pok[eé]gear|mystery\s+egg|pok[eé]mon\s+egg|fossil|scope|flute|card\s+key|lift\s+key|secret\s+key|"
    r"itemfinder|squirtbottle|water\s+bottle|medicine|secretpotion|machine\s+part|pass|mail|exp\.?\s*share|coin\s+case|tea)\b"
    r"|\b(?:cut\s+(?:down|trees|bushes|through)|use\s+(?:cut|surf|strength|flash|fly|whirlpool|waterfall|rock\s+smash)\s+(?:outside|any\s*time|to\s+clear)|"
    r"can\s+cut\s+down\s+trees|cuts\s+trees)\b"
    r"|\b(?:tunnel|cave|road|bridge|tower|slowpoke\s+well|into\s+the\s+well|down\s+the\s+well|well\s+is|island|forest|dock|harbor|teleporter|hideout|warehouse|basement|underground\s+path)\b"
    r"|\b(?:route\s+\d+)\b"
    r"|\b(?:goes\s+right\s+to|leads\s+(?:directly\s+)?to|connects|next\s+city\s+over|beyond\s+[A-Z])\b"
    r"|\b(?:block(?:ed|ing|s)?\s+(?:the\s+)?(?:road|path|way|door|entrance|cave|route|stairs|tree)|off[-\s]+limits|cannot\s+pass|can't\s+pass|can't\s+afford|need\s+a|requires?|"
    r"absent|missing|stole|stolen|robbed|taken\s+away|disguise|wriggles|weird\s+tree|strange\s+tree|wiggly\s+tree|jiggly\s+tree|cuttable|thirsty)\b"
    r")"
)


def _clean_dialogue_lines(text: str) -> List[str]:
    return [ln.strip() for ln in (text or "").splitlines() if ln.strip() and not ln.strip().startswith("```")]


def strip_battle_start_lines(text: str) -> str:
    if not text:
        return ""
    lines = [ln.strip() for ln in (text or "").splitlines()
             if ln.strip() and not ln.strip().startswith("```") and BATTLE_START_LINE_PATTERN.match(ln.strip()) is None]
    cleaned = "\n".join(lines).strip()
    if not cleaned:
        return ""
    stripped = BATTLE_START_BLOCK_PATTERN.sub("", cleaned)
    return "\n".join(ln.strip() for ln in stripped.splitlines() if ln.strip()).strip()


def is_battle_start_text(text: str) -> bool:
    lines = _clean_dialogue_lines(text)
    if not lines:
        return False
    return strip_battle_start_lines(text) == ""


def _match_item_pickup(text: str) -> Optional[re.Match[str]]:
    lines = _clean_dialogue_lines(text)
    if not lines:
        return None
    return ITEM_PICKUP_PATTERN.match(" ".join(lines))


def _match_declined_trade_summary(text: str) -> Optional[Tuple[str, str]]:
    if not text or not text.strip():
        return None
    if GIFT_OR_QUEST_PATTERN.search(text):
        return None
    joined = " ".join(_clean_dialogue_lines(text))
    if not DECLINED_TRADE_PATTERN.search(joined):
        return None
    m_pair = re.search(
        r"\b(?:trade\s+(?:it|your\s+([A-Z0-9.'♂♀\-]+))\s+for\s+(?:my\s+|a\s+|an\s+)?([A-Z0-9.'♂♀\-]+)"
        r"|have\s+(?:a\s+|an\s+)?([A-Z0-9.'♂♀\-]+)\?\s*want\s+to\s+trade\s+it\s+for\s+(?:my\s+|a\s+|an\s+)?([A-Z0-9.'♂♀\-]+))",
        joined,
        re.IGNORECASE,
    )
    if m_pair:
        want_mon = m_pair.group(1) or m_pair.group(3)
        offer_mon = m_pair.group(2) or m_pair.group(4)
        if want_mon and offer_mon:
            return (
                f"The speaker offered an in-game Pokémon trade ({offer_mon} for {want_mon}), which was not completed.",
                "choice",
            )
    m_have = re.search(r"\bdo\s+you\s+have\s+(?:a\s+|an\s+)?([A-Z0-9.'♂♀\-]+)\?", joined, re.IGNORECASE)
    if m_have:
        want_mon = m_have.group(1)
        return (
            f"The speaker asked if the player had {want_mon} for an in-game trade, which was not completed.",
            "choice",
        )
    return ("The speaker offered an in-game Pokémon trade, which was not completed.", "choice")


def _match_pokemon_cry_summary(text: str) -> Optional[Tuple[str, str]]:
    if not text or not text.strip():
        return None
    if GIFT_OR_QUEST_PATTERN.search(text) or ACTIONABLE_DIALOGUE_PATTERN.search(text):
        return None
    lines = _clean_dialogue_lines(text)
    if not (1 <= len(lines) <= 2):
        return None
    joined = " ".join(lines)
    if len(joined) > 40 or "?" in joined:
        return None
    m = POKEMON_CRY_DIALOGUE_PATTERN.match(joined)
    if not m:
        return None
    mon_name = m.group(1).strip()
    cry_body = m.group(2).strip()
    words = [w.strip("!'’.,-") for w in cry_body.split() if w.strip("!'’.,-")]
    if not (1 <= len(words) <= 3):
        return None
    if any(w.casefold() in HUMAN_SPEECH_TOKENS for w in words):
        return None
    return (f'{mon_name} makes its cry ("{cry_body}").', "other")


def _match_empty_container_summary(text: str) -> Optional[Tuple[str, str]]:
    if not text or not text.strip():
        return None
    if GIFT_OR_QUEST_PATTERN.search(text) or ACTIONABLE_DIALOGUE_PATTERN.search(text):
        return None
    joined = " ".join(_clean_dialogue_lines(text))
    if not EMPTY_CONTAINER_FLAVOR_PATTERN.search(joined):
        return None
    return (f'The player checked a container and found nothing useful ("{joined[:120]}").', "info")


def is_routine_service_text(text: str) -> bool:
    if not text or not text.strip():
        return False
    if GIFT_OR_QUEST_PATTERN.search(text):
        return False
    if (
        _match_item_pickup(text) is not None
        or _match_declined_trade_summary(text) is not None
        or _match_pokemon_cry_summary(text) is not None
        or _match_empty_container_summary(text) is not None
    ):
        return True
    return bool(HEALING_SERVICE_PATTERN.search(text) or SHOP_SERVICE_PATTERN.search(text))


def routine_service_summary(text: str) -> Optional[Tuple[str, str]]:
    if not is_routine_service_text(text):
        return None
    item_match = _match_item_pickup(text)
    if item_match is not None:
        item_name = " ".join(item_match.group(1).split())
        return (f"The player found {item_name}.", "gift")
    trade_summary = _match_declined_trade_summary(text)
    if trade_summary is not None:
        return trade_summary
    cry_summary = _match_pokemon_cry_summary(text)
    if cry_summary is not None:
        return cry_summary
    empty_summary = _match_empty_container_summary(text)
    if empty_summary is not None:
        return empty_summary
    if HEALING_SERVICE_PATTERN.search(text):
        return ("The Pokémon Center nurse welcomed the player and healed their Pokémon to full health.", "other")
    if SHOP_SERVICE_PATTERN.search(text):
        return ("The Poké Mart clerk greeted the player and served them at the shop counter.", "other")
    return None


def _is_routine_trainer_npc(reg: Any, npc_id: Optional[str]) -> bool:
    if not npc_id or npc_id not in getattr(reg, "npcs", {}):
        return False
    npc = reg.get(npc_id)
    if npc.real_name and npc.name_type == "personal":
        return False
    convs = getattr(reg, "conversations", {})
    return any(
        cid in convs and (convs[cid].led_to == "battle" or convs[cid].outcome == "battle")
        for cid in getattr(npc, "conversations", ())
    )


def routine_trainer_challenge_summary(reg: Any, conv: Any) -> Optional[Tuple[str, str]]:
    if getattr(conv, "trigger", None) not in ("npc_started", "a_press"):
        return None
    text = (getattr(conv, "text", None) or "").strip()
    if not text or not is_routine_conversation(reg, conv):
        return None
    if is_battle_start_text(text) or is_routine_service_text(text):
        return None
    first = " ".join(_clean_dialogue_lines(text))[:120]
    if getattr(conv, "led_to", None) == "battle" or getattr(conv, "outcome", None) == "battle":
        return (f'A trainer challenged the player to a battle: "{first}"', "battle")
    if _is_routine_trainer_npc(reg, getattr(conv, "npc", None)):
        return (f'A defeated trainer remarked: "{first}"', "other")
    return None


def is_routine_conversation(reg: Any, conv: Any) -> bool:
    if getattr(conv, "trigger", None) == "battle_start":
        return True
    text = (getattr(conv, "text", None) or "").strip()
    if not text:
        return True
    if is_battle_start_text(text) or is_routine_service_text(text):
        return True
    is_battle_conv = getattr(conv, "led_to", None) == "battle" or getattr(conv, "outcome", None) == "battle"
    is_post_battle_trainer = (
        getattr(conv, "trigger", None) == "a_press"
        and _is_routine_trainer_npc(reg, getattr(conv, "npc", None))
        and not ACTIONABLE_DIALOGUE_PATTERN.search(text)
    )
    if getattr(conv, "trigger", None) in ("npc_started", "a_press") and (is_battle_conv or is_post_battle_trainer):
        if GIFT_OR_QUEST_PATTERN.search(text) or NAMED_SPEAKER_INTRO_PATTERN.search(text):
            return False
        if getattr(conv, "trigger", None) == "a_press":
            if any(TAG.match(ln) for ln in text.splitlines()):
                return False
            if getattr(conv, "name_type", None) == "personal":
                return False
            npc_id = getattr(conv, "npc", None)
            if npc_id in getattr(reg, "npcs", {}):
                npc = reg.get(npc_id)
                if npc.real_name and npc.name_type == "personal":
                    return False
        return True
    return False


def is_actionable_conversation(reg: Any, conv: Any) -> bool:
    if is_routine_conversation(reg, conv):
        return False
    text = (getattr(conv, "text", None) or "").strip()
    if not text:
        return False
    if getattr(conv, "sign", None) is not None:
        return True
    if getattr(conv, "outcome", None) in ("gift", "choice"):
        return True
    if getattr(conv, "speaker_name", None) and getattr(conv, "name_type", None) == "personal":
        return True
    npc_id = getattr(conv, "npc", None)
    if npc_id in getattr(reg, "npcs", {}):
        npc = reg.get(npc_id)
        if npc.real_name and npc.name_type == "personal":
            return True
    if GIFT_OR_QUEST_PATTERN.search(text) or NAMED_SPEAKER_INTRO_PATTERN.search(text):
        return True
    return bool(ACTIONABLE_DIALOGUE_PATTERN.search(text))


def _grey(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame)
    return frame[:, :, 0] if frame.ndim == 3 and frame.shape[2] == 1 else frame


def screen_with_box(frame: np.ndarray, cell: Tuple[int, int]):
    return draw_box(_grey(frame), *cell_box(*cell))


def sprite_x4(view) -> np.ndarray:
    return cv2.resize(np.asarray(view.pixels, dtype=np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)


def look_sheet(look, max_views: int = 4) -> np.ndarray:
    return np.concatenate([sprite_x4(v) for v in look.views[:max_views]], axis=1)


def display_name(npc) -> str:
    return npc.real_name or npc.name


def _area(reg, gmap, segment: int, pos: Optional[Tuple[int, int]] = None) -> str:
    try:
        if hasattr(gmap, "area_label"):
            lbl = gmap.area_label(segment, pos)
            if lbl and not lbl.startswith("area #"):
                return lbl
        return gmap.info(segment).name or "an area you have not named"
    except Exception:
        return "an unknown area"


def _last_summary(reg, npc) -> str:
    for cid in reversed(npc.conversations):
        c = reg.conversations.get(cid)
        if c is not None and (c.summary or c.text):
            return c.summary or c.text[:120].replace("\n", " ")
    return ""


def _describe(reg, gmap, npc, number: int, met: bool = False) -> str:
    seen = reg.last_seen(gmap, npc)
    where = _area(reg, gmap, seen[0], seen[1]) if seen else "an unknown area"
    text = f"[{number}] {display_name(npc)}: {npc.description or 'no description yet'}, "
    text += f"met in {where}" if met else f"last seen in {where}"
    said = _last_summary(reg, npc) if met else ""
    return text + (f', said: "{said[:120]}"' if said else "")


def _resolved_sightings_by_segment(reg, npc, gmap=None) -> Dict[int, List[Tuple[int, int]]]:
    g = gmap if gmap is not None else getattr(reg, "_gmap", None)
    by_seg: Dict[int, List[Tuple[int, int]]] = {}
    for s in getattr(npc, "sightings", ()):
        seg, sq = g.resolve(s.segment, s.square) if g is not None else (s.segment, s.square)
        by_seg.setdefault(seg, []).append(sq)
    return by_seg


def _candidates(reg, npc, gmap=None) -> List[Any]:
    out, seen = [], {npc.id}
    if frozenset() in getattr(reg, "covisible", ()):
        pass
    npc_by_seg = _resolved_sightings_by_segment(reg, npc, gmap)
    npc_has_personal_name = bool(npc.real_name and npc.name_type == "personal")
    for cid in npc.candidates:
        if cid not in reg.npcs:
            continue
        other = reg.get(cid)
        if other.id in seen or other.merged_into is not None:
            continue
        if frozenset((npc.id, other.id)) in getattr(reg, "covisible", set()):
            continue
        if hasattr(reg, "can_merge_npcs") and not reg.can_merge_npcs(other, npc, gmap):
            continue
        other_by_seg = _resolved_sightings_by_segment(reg, other, gmap)
        shared_segs = set(npc_by_seg) & set(other_by_seg)
        same_local_place = False
        if shared_segs:
            for seg in shared_segs:
                min_dist = min(
                    abs(a[0] - b[0]) + abs(a[1] - b[1])
                    for a in npc_by_seg[seg]
                    for b in other_by_seg[seg]
                )
                if min_dist <= 4:
                    same_local_place = True
                    break
        has_personal_name = bool(other.real_name and other.name_type == "personal")
        if npc_has_personal_name and has_personal_name and npc.real_name.casefold() != other.real_name.casefold():
            continue
        has_story_talk = bool(not shared_segs and other.description and _interacted_with(reg, other) and has_personal_name)
        if not (same_local_place or has_personal_name or has_story_talk):
            continue
        seen.add(other.id)
        out.append(other)
    return out[:MAX_CANDIDATES]


def _word(output: str, key: str, allowed: Tuple[str, ...]) -> Tuple[Optional[str], Optional[str]]:
    values = field_values(output, key)
    if len(values) != 1:
        return None, f"exactly one {key} line is needed, found {len(values)}"
    value = values[0].lower().strip(" .\"'*<>")
    for word in allowed:
        if value == word or value.startswith(word + " ") or value.startswith(word + ","):
            return word, None
    return None, f"{key} must be one of {', '.join(allowed)}"


def _same_as(output: str, limit: int) -> Tuple[Optional[int], Optional[str]]:
    values = field_values(output, "Same as")
    if len(values) != 1:
        return None, f"exactly one Same as line is needed, found {len(values)}"
    value = clean_value(values[0])
    if value is None:
        return 0, None
    match = re.match(r"^\[?(\d+)\]?\b", value.strip(" <>"))
    if not match or not 1 <= int(match.group(1)) <= limit:
        return None, f"Same as must be None or a number from 1 to {limit}"
    return int(match.group(1)), None


def parse_card(output: str, n_candidates: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    kind, problem = _word(output, "Kind", KINDS)
    if problem:
        return None, problem
    facing, problem = _word(output, "Facing", ("down", "up", "left", "right"))
    if problem:
        facing = None  # a missing facing is not worth a retry
    same, problem = _same_as(output, n_candidates) if n_candidates else (0, None)
    if problem:
        return None, problem
    description = clean_value((field_values(output, "Description") or [""])[0])
    return {"kind": kind, "facing": facing, "description": (description or "")[:200], "same": same}, None


def parse_judge(output: str, n_candidates: int) -> Tuple[Optional[int], Optional[str]]:
    return _same_as(output, n_candidates)


def parse_summary(output: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    summary = clean_value((field_values(output, "Summary") or [""])[0])
    if not summary:
        return None, "a Summary line is needed"
    name = clean_value((field_values(output, "Speaker name") or [""])[0])
    kind = (field_values(output, "Name type") or [""])[0].lower().strip(" .\"'*")
    outcome = (field_values(output, "Outcome") or [""])[0].lower().strip(" .\"'*")
    return {"summary": summary[:300], "name": name[:40] if name else None,
            "name_type": kind if kind in NAME_TYPES else None,
            "outcome": outcome if outcome in OUTCOMES else "other"}, None


def _replies(out: Any, n: int) -> List[str]:
    # A thinking model's answer is only what follows the last "Response:".
    out = out if isinstance(out, list) else [out]
    out = [str(x).rsplit("Response:", 1)[1] if "Response:" in str(x) else str(x) for x in out]
    return [x.strip() for x in out] + [""] * (n - len(out))


def try_merge(reg, keep, drop) -> bool:
    keep, drop = reg.get(keep.id), reg.get(drop.id)
    if keep.id == drop.id or frozenset((keep.id, drop.id)) in reg.covisible:
        return False
    if hasattr(reg, "can_merge_npcs") and not reg.can_merge_npcs(keep, drop):
        return False
    keep_look, drop_look = reg.look_of(keep), reg.look_of(drop)
    if keep_look.id != drop_look.id:
        others = [n for n in reg.live_npcs() if n.id != drop.id and reg.look_of(n).id == drop_look.id]
        if others:  # the drop look is shared: sightings would point wrong
            return False
        reg.merge_looks(keep_look.id, drop_look.id)
    if keep.kind == "unknown" and drop.kind != "unknown":
        keep.kind = drop.kind
    if not keep.description and drop.description:
        keep.description = drop.description
    reg.merge_npcs(keep, drop)
    keep.needs = None
    return True


def _interacted_with(reg, npc) -> bool:
    for cid in npc.conversations:
        conv = reg.conversations.get(cid)
        if (conv is not None and conv.trigger != "battle_start"
                and (conv.text or conv.crops or conv.trigger == "a_press" or conv.complete)
                and not is_routine_conversation(reg, conv)):
            return True
    return False


OBJECT_DESC_PATTERN = re.compile(
    r"\b(?:ride\s+car|statue|doll|machine|boulder|rock|sign(?:post)?|tree|plant|cushion|pillow|table|chair|stool)\b",
    re.IGNORECASE,
)


def _has_character_conversation(reg, npc) -> bool:
    look = reg.look_of(npc)
    peers = [n for n in reg.live_npcs() if reg.look_of(n).id == look.id]
    for peer in peers:
        if peer.kind in ("trainer", "person", "pokemon"):
            if peer.kind == "trainer" or (peer.real_name and peer.name_type == "personal"):
                return True
        for cid in peer.conversations:
            c = reg.conversations.get(cid)
            if c is None or c.trigger == "battle_start" or c.sign:
                continue
            if (
                c.led_to == "battle"
                or c.outcome in ("battle", "gift")
                or (c.speaker_name and c.name_type == "personal")
                or (c.text and c.text.strip())
            ):
                return True
    return False


def sanitize_character_looks(reg) -> None:
    for npc in reg.live_npcs():
        convs = [reg.conversations[cid] for cid in npc.conversations
                 if cid in reg.conversations and reg.conversations[cid].trigger != "battle_start"]
        if convs:
            for c in convs:
                if is_routine_service_text(c.text) and c.led_to == "battle":
                    c.led_to = "free_roam"
                if _match_pokemon_cry_summary(c.text) is not None:
                    c.speaker_name, c.name_type = None, None
            if all(_match_pokemon_cry_summary(c.text) is not None for c in convs if (c.text or "").strip()):
                npc.kind = "pokemon"
                if npc.real_name and any(
                    (c.text or "").lstrip().upper().startswith(npc.real_name.upper() + ":")
                    for c in convs
                ):
                    npc.real_name, npc.name_type = None, None
            elif any(is_routine_service_text(c.text) for c in convs) and not any(c.outcome == "battle" for c in convs):
                if npc.kind in ("unknown", "object", "trainer"):
                    npc.kind = "person"
            elif any(c.led_to == "battle" or c.outcome == "battle" for c in convs):
                if npc.kind in ("unknown", "person", "object"):
                    npc.kind = "trainer"
        if _has_character_conversation(reg, npc):
            look = reg.look_of(npc)
            if look.kind_hint == "object":
                look.kind_hint = None
            if npc.kind == "object":
                npc.kind = (
                    "trainer"
                    if any(
                        reg.conversations[cid].led_to == "battle" or reg.conversations[cid].outcome == "battle"
                        for cid in npc.conversations
                        if cid in reg.conversations
                    )
                    else "person"
                )
            if npc.description and OBJECT_DESC_PATTERN.search(npc.description):
                npc.description = None


def _adopt_peer_description(reg, npc) -> None:
    peers = [
        n for n in reg.live_npcs()
        if n.id != npc.id and reg.look_of(n).id == reg.look_of(npc).id and n.description
    ]
    if peers and not npc.description:
        best_kind, best_desc = Counter((p.kind, p.description) for p in peers).most_common(1)[0][0]
        if npc.kind == "unknown" and best_kind != "unknown":
            npc.kind = best_kind
        npc.description = best_desc


def _settle_routine_npc_needs(reg, gmap=None) -> None:
    sanitize_character_looks(reg)
    for npc in reg.live_npcs():
        convs = [reg.conversations[cid] for cid in npc.conversations
                 if cid in reg.conversations and reg.conversations[cid].trigger != "battle_start"]
        if convs and all(is_routine_conversation(reg, c) for c in convs):
            if npc.needs == "judge":
                _adopt_peer_description(reg, npc)
            npc.needs = None
            continue
        if (
            convs
            and all(getattr(c, "summarised", False) or not (getattr(c, "text", "") or "").strip() for c in convs)
            and all(not is_actionable_conversation(reg, c) for c in convs)
        ):
            _adopt_peer_description(reg, npc)
            if npc.kind == "unknown":
                npc.kind = "person"
            npc.needs = None
            continue
        if npc.needs == "judge" and _interacted_with(reg, npc):
            cands = _candidates(reg, npc, gmap)
            if not cands:
                _adopt_peer_description(reg, npc)
                npc.needs = None


def run_model(reg, vlm_card: Callable[..., Any], vlm_judge: Callable[..., Any], game: str, gmap) -> None:
    _settle_routine_npc_needs(reg, gmap)
    cards = [n for n in reg.live_npcs() if n.needs == "card" and _interacted_with(reg, n)][:MAX_BATCH]
    judges = [
        n for n in reg.live_npcs()
        if n.needs == "judge" and _interacted_with(reg, n) and bool(_candidates(reg, n, gmap))
    ][:MAX_BATCH]
    if cards:
        _cards(reg, cards, vlm_card, game, gmap)
    if judges:
        _judges(reg, judges, vlm_judge, game, gmap)


def _failed(reg, npc) -> None:
    npc.tries += 1
    if npc.tries >= MAX_TRIES:
        npc.needs = None
        reg.stats["model_gave_up"] += 1


def _cards(reg, people, vlm_call, game: str, gmap) -> None:
    prompts, images, cands = [], [], []
    for npc in people:
        others = _candidates(reg, npc, gmap)
        cands.append(others)
        block = ""
        if others:
            lines = "\n".join(_describe(reg, gmap, o, k + 1) for k, o in enumerate(others))
            block = NPC_CANDIDATES_BLOCK.replace("[LIST]", lines)
        said = _last_summary(reg, npc)
        if said:
            who = f' (named "{npc.real_name}")' if npc.real_name else ""
            block += f'When spoken to, this character{who} said: "{said[:160]}"\n'
        prompts.append(NPC_CARD_PROMPT.replace("[GAME]", game).replace("[CANDIDATES]", block))
        look = reg.look_of(npc)
        first = npc.sightings[0].view if npc.sightings else 0
        view = look.views[min(first, len(look.views) - 1)]
        pics = ([screen_with_box(npc.context, npc.context_cell)] if npc.context is not None and npc.context_cell
                else [])
        pics += [sprite_x4(view)] + [look_sheet(reg.look_of(o)) for o in others]
        images.append(pics)
    out = _replies(vlm_call(texts=prompts, images=images, max_new_tokens=2500), len(people))
    for npc, others, reply in zip(people, cands, out):
        card, problem = parse_card(reply, len(others))
        if card is None:
            log_warn(f"NPC card for {npc.name} unusable: {problem}")
            _failed(reg, npc)
            continue
        reg.stats["cards"] += 1
        if card["same"] and try_merge(reg, others[card["same"] - 1], npc):
            reg.stats["merged_by_model"] += 1
            continue
        _apply_card(reg, npc, card)


def _apply_card(reg, npc, card: Dict[str, Any]) -> None:
    look = reg.look_of(npc)
    has_char_conv = _has_character_conversation(reg, npc)
    if card["kind"] == "object":
        if not has_char_conv:
            look.kind_hint = "object"
            if npc.kind in ("unknown", "person"):
                npc.kind = "object"
            if card["description"]:
                npc.description = card["description"]
        else:
            if look.kind_hint == "object":
                look.kind_hint = None
            if npc.kind == "unknown":
                npc.kind = "person"
    else:
        if look.kind_hint == "object" and has_char_conv:
            look.kind_hint = None
        if npc.kind in ("unknown", "person", "object") or card["kind"] == "pokemon":
            if not (npc.kind == "trainer" and card["kind"] == "person"):
                npc.kind = card["kind"]
        if card["description"] and not (has_char_conv and OBJECT_DESC_PATTERN.search(card["description"])):
            npc.description = card["description"]
    if card["facing"] and npc.sightings:
        from execution.perception.pokemon import sprites as S
        view = look.views[min(npc.sightings[0].view, len(look.views) - 1)]
        view.facing = card["facing"]
        auto = reg._p.get("auto", 12) if hasattr(reg, "_p") else 12
        for other_view in look.views:
            if other_view is view or other_view.partial or other_view.facing is not None:
                continue
            dist, flipped = S.mask_distance(other_view.key, view.key)
            if dist <= auto:
                if flipped and view.facing in ("left", "right"):
                    other_view.facing = "left" if view.facing == "right" else "right"
                else:
                    other_view.facing = view.facing
    npc.needs = None


def _judges(reg, people, vlm_call, game: str, gmap) -> None:
    active_people = []
    prompts, images, cands = [], [], []
    for npc in people:
        others = _candidates(reg, npc, gmap)
        if not others:
            _adopt_peer_description(reg, npc)
            npc.needs = None
            continue
        active_people.append(npc)
        cands.append(others)
        seen = reg.last_seen(gmap, npc)
        lines = "\n".join(_describe(reg, gmap, o, k + 1, met=True) for k, o in enumerate(others))
        prompts.append(NPC_JUDGE_PROMPT.replace("[GAME]", game).replace("[LIST]", lines)
                       .replace("[AREA]", _area(reg, gmap, seen[0], seen[1]) if seen else "an unknown area"))
        pics = ([screen_with_box(npc.context, npc.context_cell)] if npc.context is not None and npc.context_cell
                else [sprite_x4(reg.look_of(npc).views[0])])
        images.append(pics + [look_sheet(reg.look_of(o)) for o in others[:1]])
    if not active_people:
        return
    out = _replies(vlm_call(texts=prompts, images=images, max_new_tokens=1500), len(active_people))
    for npc, others, reply in zip(active_people, cands, out):
        if not others:
            npc.needs = None
            continue
        same, problem = parse_judge(reply, len(others))
        if same is None:
            log_warn(f"NPC judge for {npc.name} unusable: {problem}")
            _failed(reg, npc)
            continue
        reg.stats["judged"] += 1
        if same and try_merge(reg, others[same - 1], npc):
            reg.stats["merged_by_model"] += 1
            continue
        peers = [n for n in reg.live_npcs() if n.id != npc.id and reg.look_of(n).id == reg.look_of(npc).id
                 and n.description]
        if peers and not npc.description:
            best = Counter((p.kind, p.description) for p in peers).most_common(1)[0][0]
            npc.kind, npc.description = best
        npc.needs = None


def _same_text(text: str) -> str:
    return re.sub(r"[\s▼▶]+", " ", text).strip().casefold()


def _is_short_cry_or_repeat_suffix(conv: Any, other: Any) -> bool:
    norm_c = _same_text(getattr(conv, "text", "") or "")
    norm_o = _same_text(getattr(other, "text", "") or "")
    if not norm_c or not norm_o:
        return False
    if norm_c == norm_o:
        return True
    lines_c = _clean_dialogue_lines(getattr(conv, "text", "") or "")
    if len(lines_c) > 2 or len(norm_c) > 48:
        return False
    same_npc = bool(getattr(conv, "npc", None) and getattr(conv, "npc", None) == getattr(other, "npc", None))
    tag_c = TAG.match(lines_c[0]) if lines_c else None
    same_tag = bool(
        tag_c
        and any(
            (m := TAG.match(ln)) and m.group(1).strip().casefold() == tag_c.group(1).strip().casefold()
            for ln in _clean_dialogue_lines(getattr(other, "text", "") or "")
        )
    )
    if not (same_npc or same_tag):
        return False
    if norm_o.endswith(norm_c):
        return True
    other_lines_norm = {_same_text(ln) for ln in _clean_dialogue_lines(getattr(other, "text", "") or "")}
    return norm_c in other_lines_norm


def find_summary_twin(reg: Any, conv: Any) -> Optional[Any]:
    norm = _same_text(getattr(conv, "text", "") or "")
    if not norm:
        return None
    for other in reg.conversations.values():
        if other is conv or not other.summary or other.trigger == "battle_start":
            continue
        if _same_text(other.text) == norm:
            return other
    for other in reg.conversations.values():
        if other is conv or not other.summary or other.trigger == "battle_start":
            continue
        if _is_short_cry_or_repeat_suffix(conv, other):
            return other
    return None


def is_repeat_conversation(reg: Any, conv: Any, before_episode: Optional[int] = None) -> bool:
    norm = _same_text(getattr(conv, "text", "") or "")
    if not norm:
        return True
    conv_ep = getattr(conv, "episode", 0)
    max_ep = conv_ep if before_episode is None else before_episode
    conv_step = getattr(conv, "map_step_start", 0)
    for other in getattr(reg, "conversations", {}).values():
        if other is conv or other.trigger == "battle_start" or not (other.text or "").strip():
            continue
        other_ep = getattr(other, "episode", 0)
        other_step = getattr(other, "map_step_start", 0)
        if not (other_ep < max_ep or (before_episode is None and other_ep == conv_ep and other_step < conv_step)):
            continue
        if _same_text(other.text) == norm or _is_short_cry_or_repeat_suffix(conv, other):
            return True
    return False


def _fast_flavor_dialogue_summary(reg: Any, conv: Any) -> Optional[Tuple[str, str]]:
    if getattr(conv, "trigger", None) != "a_press" or getattr(conv, "led_to", None) == "battle":
        return None
    if getattr(conv, "sign", None) is not None:
        return None
    text = (getattr(conv, "text", None) or "").strip()
    if not text:
        return None
    if (
        GIFT_OR_QUEST_PATTERN.search(text)
        or NAMED_SPEAKER_INTRO_PATTERN.search(text)
        or ACTIONABLE_DIALOGUE_PATTERN.search(text)
    ):
        return None
    if any(TAG.match(ln) for ln in text.splitlines()):
        return None
    npc_id = getattr(conv, "npc", None)
    if npc_id in getattr(reg, "npcs", {}):
        npc = reg.get(npc_id)
        if npc.real_name and npc.name_type == "personal":
            return None
    first = " ".join(_clean_dialogue_lines(text))[:140]
    if not first:
        return None
    return (f'A person remarked: "{first}"', "info")


def run_summaries(reg, vlm_call: Callable[..., Any], game: str, gmap, only=None) -> None:
    todo = [c for c in (only if only is not None else reg.conversations.values())
            if c.trigger != "battle_start" and c.text.strip() and not c.summarised][:MAX_BATCH]
    for c in list(todo):
        if is_battle_start_text(c.text):
            if hasattr(reg, "_mark_battle_start"):
                reg._mark_battle_start(c)
            else:
                c.trigger, c.read, c.summarised = "battle_start", True, True
            todo.remove(c)
            continue
        service = (
            routine_service_summary(c.text)
            or routine_trainer_challenge_summary(reg, c)
            or _fast_flavor_dialogue_summary(reg, c)
        )
        if service is not None:
            c.summary, c.outcome, c.summarised = service[0], service[1], True
            if is_routine_service_text(c.text) and c.led_to == "battle":
                c.led_to = "free_roam"
            if _match_pokemon_cry_summary(c.text) is not None:
                c.speaker_name, c.name_type = None, None
                if c.npc in reg.npcs:
                    reg.get(c.npc).kind = "pokemon"
            elif c.outcome == "battle":
                tag = TAG.match(c.text)
                if tag and not c.speaker_name:
                    c.speaker_name, c.name_type = tag.group(1).strip()[:40], "personal"
                if c.npc in reg.npcs and reg.get(c.npc).kind in ("unknown", "person"):
                    reg.get(c.npc).kind = "trainer"
            todo.remove(c)
    for c in list(todo):
        twin = find_summary_twin(reg, c)
        if twin is not None and twin is not c:
            c.summary, c.speaker_name, c.name_type, c.summarised = (twin.summary, twin.speaker_name,
                                                                    twin.name_type, True)
            c.outcome = "battle" if c.led_to == "battle" else twin.outcome
            todo.remove(c)
    if not todo:
        return
    unique_todo: List[Any] = []
    batch_dups: Dict[int, List[Any]] = {}
    for c in todo:
        matched_head = None
        for head in unique_todo:
            if _same_text(c.text) == _same_text(head.text) or _is_short_cry_or_repeat_suffix(c, head):
                matched_head = head
                break
        if matched_head is not None:
            batch_dups.setdefault(id(matched_head), []).append(c)
        else:
            unique_todo.append(c)
    prompts = []
    for c in unique_todo:
        # a label is not a name the game knows: only a name the person gave is passed on
        real = reg.get(c.npc).real_name if c.npc in reg.npcs else None
        with_whom = (f"with {real}" if real else "with a person" if c.npc in reg.npcs
                     else "with a sign" if c.sign else "with someone")
        tag = TAG.match(c.text)
        hint = f'The text shows the tag "{tag.group(1)}:" before the speech.\n' if tag else ""
        rseg_c, rsq_c = gmap.resolve(c.segment, c.target if c.target is not None else c.square)
        prompts.append(NPC_SUMMARY_PROMPT.replace("[GAME]", game).replace("[WITH]", with_whom)
                       .replace("[AREA]", _area(reg, gmap, rseg_c, rsq_c))
                       .replace("[TEXT]", c.text[:1500]).replace("[HINT]", hint))
    out = _replies(vlm_call(texts=prompts, max_new_tokens=1500), len(unique_todo))
    for c, reply in zip(unique_todo, out):
        parsed, problem = parse_summary(reply)
        if parsed is None:
            log_warn(f"NPC summary of {c.id} unusable: {problem}")
            for item in [c, *batch_dups.get(id(c), ())]:
                item.tries += 1
                if item.tries >= MAX_TRIES:
                    item.summarised = True
            continue
        for item in [c, *batch_dups.get(id(c), ())]:
            item.summary, item.speaker_name, item.name_type, item.summarised = (
                parsed["summary"],
                parsed["name"],
                parsed["name_type"],
                True,
            )
            item.outcome = "battle" if item.led_to == "battle" else parsed["outcome"]
            if item.outcome == "battle" and item.npc in reg.npcs and reg.get(item.npc).kind in ("unknown", "person"):
                reg.get(item.npc).kind = "trainer"
        reg.stats["summaries"] += 1


def apply_real_names(reg) -> None:
    by_name = {n.real_name.casefold(): n for n in reg.live_npcs() if n.real_name}
    for npc in list(reg.live_npcs()):
        if npc.merged_into is not None or npc.real_name:
            continue
        names = Counter((c.speaker_name, c.name_type) for c in
                        (reg.conversations[i] for i in npc.conversations if i in reg.conversations)
                        if c.speaker_name)
        for (name, kind), _ in names.most_common():
            if kind != "personal":
                continue
            key = name.casefold()
            existing = by_name.get(key)
            if existing is not None:
                existing = reg.get(existing.id)
                if (existing.id != npc.id
                        and (reg.look_of(existing).id == reg.look_of(npc).id
                             or existing.id in npc.candidates
                             or npc.id in existing.candidates)
                        and try_merge(reg, existing, npc)):
                    reg.stats["merged_by_model"] += 1
                    break
                continue
            npc.real_name, npc.name_type = name, kind
            by_name[key] = npc
            reg.stats["real_names"] += 1
            break
