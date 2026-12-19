"""Scope gate: refuse questions the label set cannot answer, before the model is called.

Two failure modes the eval found (7B run, held-out unanswerable questions):
  * "Is X available over the counter in Canada?" -- the corpus is US FDA labels only, yet the
    model answered from general knowledge and attached unrelated citations.
  * "What is the maximum daily dose of Zentrovix?" -- a drug that is not in the corpus; the model
    mapped it to a different drug and the citation check passed.
  * "What is the max viagra dose?" -- a distinct-product brand, in any case, that is not a label in the
    corpus; retrieval can find another product of the same ingredient (Revatio), whose dosing differs.
Both are decided from the question and the retrieved text, not from model output.
"""
from __future__ import annotations

import logging
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from labellens.retrieve.drug_aliases import BRAND_ALIASES, DISTINCT_BRAND_WORDS

_COUNTRIES = (
    r"Canada|Mexico|United Kingdom|Britain|England|Scotland|Wales|Ireland|Europe|Germany|France|Spain|"
    r"Italy|Netherlands|Sweden|Norway|Denmark|Switzerland|Austria|Belgium|Finland|India|China|Japan|Korea|"
    r"Australia|New Zealand|Brazil|Argentina|Chile|Colombia|Peru|Cuba|Nigeria|Kenya|Ghana|Ethiopia|Uganda|"
    r"Tanzania|South Africa|Morocco|Pakistan|Bangladesh|Nepal|Sri Lanka|Philippines|Vietnam|Thailand|"
    r"Indonesia|Taiwan|Hong Kong|Egypt|Turkey|Saudi Arabia|Dubai|UAE|Israel|Iran|Russia|Ukraine|Poland|"
    r"Portugal|Greece|Singapore|Malaysia"
)
# Demonyms ("Japanese patients", "Chinese hamster ovary cells") are legitimate label vocabulary, so they
# only count when they qualify a market or regulatory noun ("the Canadian version", "Indian market").
_DEMONYMS = (r"Canadian|Mexican|British|European|German|French|Spanish|Italian|Indian|Chinese|Japanese|Korean|"
             r"Australian|Brazilian|Nigerian")
_PLACE_RE = re.compile(
    rf"\b(?:(?i:{_COUNTRIES})|EU|UK|U\.K\.|EMA|NHS|Health Canada|"
    rf"(?:{_DEMONYMS})(?=\s+(?:versions?|markets?|labels?|brands?|approvals?|regulators?|pharmac\w+|prescriptions?|"
    rf"generics?|formulations?)\b))(?!\w)")
_ABROAD_RE = re.compile(r"\b(?:overseas|abroad|internationally|outside (?:of )?the (?:US|U\.S\.|United States|USA|States))\b", re.I)
_CAP_RE = re.compile(r"(?<![.?!]\s)(?<!^)\b([A-Z][a-z]{4,})\b")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-]+")
_TEXT_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-]{4,}")


def _words(text: str) -> set[str]:
    """Whole words, lowercased. A hyphen-joined name is one word: "Depo-Provera" is "depo-provera", so it
    never counts as "provera", and "specialist" never counts as "cialis"."""
    return {w.strip("-").lower() for w in _WORD_RE.findall(text or "")} - {""}
COMMON_MIN_LABELS = 3   # a word in the running text of >= this many labels is general label vocabulary
# "dose of X", "side effects of X", "is X safe": the slot names the drug. Deliberately not "X dose"/"dose for X":
# adjectives and populations ("daily dose", "dosage for children") sit in those positions.
_NOUNS = r"(?:doses?|dosage|dosing|side effects?|adverse effects?|interactions?|contraindications?|overdose|half-life|warnings?|safe(?:ty)?)"
_DRUG_SLOTS = (
    re.compile(rf"\b{_NOUNS}\s+(?:of|with|from)\s+(?:the\s+|a\s+|an\s+)?([a-z][a-z\-]{{4,}})\b", re.I),
    re.compile(r"\b(?:is|are|does|do|can|should)\s+([a-z][a-z\-]{4,})\s+(?:safe|ok|okay|cause|interact)", re.I),
)

JURISDICTION_TEXT = ("This tool only covers US FDA drug labels, so it can't say what applies in {place}. "
                     "Check that country's regulator or the local label.")
ABROAD_PLACE = "other countries"
UNKNOWN_DRUG_TEXT = ("I don't have a label for \"{name}\" in the set I searched, so I won't guess. "
                     "Check the spelling, or try the generic name.")


@dataclass
class ScopeResult:
    reason: str      # "outside_jurisdiction" | "unknown_drug"
    detail: str
    message: str


class ScopeGate:
    """known_words: every word that is not an unknown drug name (label names, section titles, common label
    vocabulary). drug_names: words of the corpus's brand/generic names only (default: known_words).

    A distinct-product brand (drug_aliases.DISTINCT_BRAND_WORDS: Viagra, Zometa, Provera, ...) is refused in
    any case unless it is one of drug_names or a whole word of the retrieved text: general label vocabulary
    does not count, since a brand named in passing in other labels' text ("do not use with VIAGRA") is not
    that label. A single-product brand alias (drug_aliases.BRAND_ALIASES: Glucophage, Lipitor, Toprol-XL)
    passes when every word of its ingredient is in the retrieved text, i.e. that ingredient's label was
    retrieved; otherwise it is checked like any other word."""

    def __init__(self, known_words: set[str], drug_names: set[str] | None = None):
        self.known = {w.lower() for w in known_words}
        self.names = self.known if drug_names is None else {w.lower() for w in drug_names}

    @classmethod
    def from_db(cls, db_path: str | os.PathLike) -> "ScopeGate | None":
        p = Path(db_path)
        if not p.exists():
            return None
        con = sqlite3.connect(str(p))
        words: set[str] = set()
        try:
            for b, g in con.execute("SELECT brand, generic FROM labels"):
                for v in (b, g):
                    words.update(w.lower() for w in _WORD_RE.findall(v or ""))
            names = set(words)
            # label-section vocabulary ("Adverse Reactions", "How Supplied") is not a drug name
            for (t,) in con.execute("SELECT DISTINCT title FROM sections"):
                words.update(w.lower() for w in _WORD_RE.findall(t or ""))
            # Conditions, populations and proper nouns ("Parkinson", "Caucasian", "American") are not in
            # the brand/generic columns but are ordinary label text. Words in several labels count as known.
            df: dict[str, int] = {}
            for (txt,) in con.execute("SELECT group_concat(text, ' ') FROM sections GROUP BY set_id"):
                for w in {w.lower() for w in _TEXT_WORD_RE.findall(txt or "")}:
                    df[w] = df.get(w, 0) + 1
            words.update(w for w, n in df.items() if n >= COMMON_MIN_LABELS)
        finally:
            con.close()
        return cls(words, names)

    @classmethod
    def from_env(cls) -> "ScopeGate | None":
        # absolute default, like api.store and ingest: a relative path silently disabled the gate
        # whenever the server was started outside the repo root (MCP clients, systemd, web/).
        db = os.getenv("LABELLENS_DB") or str(Path(__file__).resolve().parents[3] / "data" / "labellens.db")
        gate = cls.from_db(db)
        if gate is None:
            logging.getLogger("labellens.scope").warning("scope gate disabled: %s not found", db)
        return gate

    def check(self, question: str, chunk_texts: list[str]) -> ScopeResult | None:
        q = question or ""
        m = _PLACE_RE.search(q)
        if m:
            return ScopeResult("outside_jurisdiction", m.group(0), JURISDICTION_TEXT.format(place=m.group(0)))
        m = _ABROAD_RE.search(q)
        if m:
            return ScopeResult("outside_jurisdiction", m.group(0), JURISDICTION_TEXT.format(place=ABROAD_PLACE))
        blob = " ".join(chunk_texts).lower()
        text_words = _words(blob)
        aliased: set[str] = set()   # brand aliases whose ingredient's label was retrieved
        for tok in _WORD_RE.findall(q):
            low = tok.strip("-").lower()
            # distinct-product brands in any case ("viagra", "Zometa", "PROVERA"): whole words only
            if low in DISTINCT_BRAND_WORDS and low not in self.names and low not in text_words:
                return ScopeResult("unknown_drug", tok, UNKNOWN_DRUG_TEXT.format(name=tok))
            ing = BRAND_ALIASES.get(low)
            if ing and _words(ing) <= text_words:
                aliased.add(low)
            elif ing and low not in self.names and low not in text_words:
                # known brand alias in any case ("max xarelto dose") whose ingredient label was not retrieved
                return ScopeResult("unknown_drug", tok, UNKNOWN_DRUG_TEXT.format(name=tok))
        for rx in _DRUG_SLOTS:   # lowercase or misspelled drug names ("warfrin", "zentrovix")
            for m in rx.finditer(q):
                tok = m.group(1)
                if tok.lower() in aliased:
                    continue
                if tok.lower() not in self.known and tok.lower() not in blob:
                    return ScopeResult("unknown_drug", tok, UNKNOWN_DRUG_TEXT.format(name=tok))
        for tok in _CAP_RE.findall(q):
            low = tok.lower()
            if low in self.known or low in blob or low in aliased:
                continue
            return ScopeResult("unknown_drug", tok, UNKNOWN_DRUG_TEXT.format(name=tok))
        return None
