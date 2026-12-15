"""Decide whether a user turn needs camera frames at all.

Images dominate the prompt (a hosted VLM charges ~300-1 800 tokens per frame), but questions
about the conversation itself ("what did I ask you before?") or small talk ("thanks") need
none. Skipping frames for those saves tokens and time to first token.

The rule is deliberately conservative: frames are skipped only when the utterance matches a
known non-visual pattern AND contains no word that could refer to the scene. Anything
ambiguous keeps its frames, so visual-verbal accuracy cannot drop.
"""
from __future__ import annotations

import re

_NON_VISUAL = [re.compile(p) for p in (
    r"\bwhat (did|do|have) i (just |first |last )?(ask|asked|say|said|tell|told)\b",
    r"\bwhat (was|were) my (last |previous |first )?questions?\b",
    r"\bmy (last|previous|first) question\b",
    r"\bwhat (did|do) you (just )?(say|said)\b",
    r"\bsay (it|that) again\b",
    r"^(hi|hello|hey|thanks|thank you|okay|ok|good ?bye|bye)\b[\s.!?]*$",
    r"\bhow are you\b",
    r"\b(who|what) are you\b",
    r"\bwhat('s| is) your name\b",
)]

# any of these may refer to what the camera shows -> keep the frames
_VISUAL = re.compile(
    r"\b(see|saw|seen|seeing|look|looking|looks|watch|show|showing|shown|camera|picture|image|"
    r"photo|frame|view|visible|colou?r|shape|hold|holding|held|wear|wearing|this|that|these|those|"
    r"here|there|left|right|front|behind|count|many|object|thing|things|item|describe|room|"
    r"background|scene|screen|face|hand|person|read|written|text)\b")


_PAST = re.compile(r"\b(before|earlier|previous(ly)?|last time|ago|used to|first thing|had|was|were|"
                   r"changed?|different|anymore|still|again)\b")


def refers_to_past(text: str) -> bool:
    """Does the request need earlier camera views ("what did you see before?")? Conservative:
    when unsure, the earlier views are kept."""
    return bool(_PAST.search(text.lower()))


def needs_vision(text: str) -> bool:
    t = text.lower().strip()
    if not t or _VISUAL.search(t):
        return True
    return not any(p.search(t) for p in _NON_VISUAL)
