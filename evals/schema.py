"""golden.jsonl schema. One JSON object per line.

{
  "id": "g1-0001",                 # unique
  "category": "G1"|"G2"|"G3"|"G4"|"G5",
  "question": str,
  "answerable": bool,              # False only for G5
  "gold": [{"set_id": str, "section": "<LOINC>", "version": str|null}],   # [] for G5
  "drugs": [str],                  # drug names the question mentions
  "answer_hint": str|null,         # source sentence the answer should come from
  "source": "generated"|"hand",
  "reviewed": bool                 # set True after a human spot-check
}
A retrieved chunk is relevant when its (set_id, section) matches any gold entry
(version is ignored unless set; G4 lists both versions).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

CATEGORIES = ("G1", "G2", "G3", "G4", "G5")


@dataclass
class GoldItem:
    id: str
    category: str
    question: str
    answerable: bool = True
    gold: list[dict] = field(default_factory=list)
    drugs: list[str] = field(default_factory=list)
    answer_hint: str | None = None
    source: str = "generated"
    reviewed: bool = False

    def validate(self) -> "GoldItem":
        if self.category not in CATEGORIES:
            raise ValueError(f"{self.id}: bad category {self.category}")
        if not self.question.strip():
            raise ValueError(f"{self.id}: empty question")
        if self.category == "G5":
            if self.answerable or self.gold:
                raise ValueError(f"{self.id}: G5 must be unanswerable with no gold")
        elif not self.gold or not self.answerable:
            raise ValueError(f"{self.id}: answerable items need gold")
        for g in self.gold:
            if not g.get("set_id") or not g.get("section"):
                raise ValueError(f"{self.id}: gold needs set_id and section")
        return self


def load_golden(path: str | Path) -> list[GoldItem]:
    out, seen = [], set()
    for ln, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        it = GoldItem(**d).validate()
        if it.id in seen:
            raise ValueError(f"line {ln}: duplicate id {it.id}")
        seen.add(it.id)
        out.append(it)
    return out


def save_golden(items: list[GoldItem], path: str | Path) -> None:
    Path(path).write_text("".join(json.dumps(asdict(i.validate())) + "\n" for i in items))
