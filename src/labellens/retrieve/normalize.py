"""Deterministic drug-name normalization (RxNorm-lite), offline: no network, no model.

Maps what a question says ("Glucophage", "metformin HCl", "METFORMIN HYDROCHLORIDE") to a canonical
ingredient ("metformin") and to a filter key that `build_mask` can use. Built from the corpus's own
(brand, generic) pairs plus the curated table in `drug_aliases.py`. Spec: docs/spec-rxnorm-normalize.md.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping

from .drug_aliases import BRAND_ALIASES, SYNONYMS

# Dosage-form and release words: dropped from the end of a name ("METOPROLOL SUCCINATE ER TABLETS").
FORM_WORDS = frozenset("""
    injection injectable tablet tablets capsule capsules solution suspension syrup elixir oral topical
    ophthalmic otic nasal vaginal rectal transdermal cream ointment gel lotion rinse spray powder granules
    patch film usp nf er xr xl sr cr dr ec odt extended delayed release extended-release delayed-release
    chewable kit depot for light recombinant unspecified form preservative-free
""".split())
# Water of crystallization: always dropped from the end.
HYDRATE_WORDS = frozenset("monohydrate dihydrate trihydrate hemihydrate sesquihydrate anhydrous".split())
# Salt words: dropped from the end unless only ion/salt words would be left ("sodium chloride" stays).
SALT_WORDS = frozenset("""
    hydrochloride dihydrochloride hcl hydrobromide hbr sulfate bisulfate sulphate besylate besilate mesylate
    dimesylate maleate tartrate bitartrate succinate fumarate acetate diacetate phosphate citrate bromide
    chloride iodide gluconate hyclate propionate dipropionate valerate furoate acetonide medoxomil pamoate
    tromethamine edisylate benzoate carbonate bicarbonate lactate nitrate oxalate saccharate aspartate malate
    decanoate enanthate cypionate mononitrate xinafoate benzathine sodium disodium monosodium trisodium
    potassium dipotassium calcium magnesium
""".split())
ION_WORDS = frozenset("""
    sodium disodium monosodium trisodium potassium dipotassium calcium magnesium lithium zinc iron ferrous
    ferric aluminum aluminium ammonium barium silver cupric copper manganese bismuth strontium
""".split())
# Label names that are also ordinary words: never a drug on their own (whole phrases such as
# "nitrous oxide" or "sodium chloride" still are). Also used to refuse a brand's first word.
NON_DRUG_WORDS = frozenset("""
    air oxygen nitrogen dextrose glucose water saline alcohol sulfur phosphorus salt sugar vitamin light
    anticoagulant animal antigen blood dash drops plus extra maximum regular original children childrens
    infant infants junior adult daytime nighttime night cold allergy sinus pain relief health care complete
    sensitive advanced ultra super multi
""".split()) | FORM_WORDS | HYDRATE_WORDS | SALT_WORDS | ION_WORDS

_TOKEN = re.compile(r"[a-z](?:[a-z0-9\-]*[a-z])?")      # words; numbers and strengths are not tokens
_RUNS = re.compile(r"[a-z0-9]+")
_SPLIT = re.compile(r"\s*(?:[,;/]|\band\b|\bin\b|\bwith\b)\s*", re.I)
_FIRST_WORD = re.compile(r"[a-z][a-z\-]{3,}[a-z]")      # 5+ letters


def _saltish(words: list[str]) -> bool:
    return all(w in SALT_WORDS or w in ION_WORDS for w in words)


def canonical_ingredient(name: str | None) -> str:
    """Lowercase name without trailing dosage-form, hydrate and salt words; "" if nothing drug-like is left.

    The result is a slice of the lowercased input (in practice a prefix), so it is always a substring of
    the label name it came from: a valid `Filters.drug` value.
    """
    low = (name or "").lower()
    toks = list(_TOKEN.finditer(low))
    words = [t.group() for t in toks]
    n = len(words)
    while n:
        w = words[n - 1]
        if w in FORM_WORDS or (n > 1 and w in HYDRATE_WORDS):
            n -= 1
        elif n > 1 and w in SALT_WORDS and not _saltish(words[: n - 1]):
            n -= 1
        else:
            break
    kept = words[:n]
    if not kept or all(w in SALT_WORDS or w in ION_WORDS or w in FORM_WORDS or w in HYDRATE_WORDS for w in kept) \
            and not (len(kept) >= 2 and kept[0] in ION_WORDS):
        return ""
    return low[toks[0].start(): toks[n - 1].end()]


def _parts(name: str | None) -> list[str]:
    return [p.strip() for p in _SPLIT.split(name or "") if p and p.strip()]


def ingredients_of(name: str | None) -> tuple[str, ...]:
    """Canonical ingredients of a (generic) name, in order: "SITAGLIPTIN AND METFORMIN HCL" -> (sitagliptin, metformin)."""
    out: list[str] = []
    for p in _parts(name):
        c = canonical_ingredient(p)
        if c and c not in out:
            out.append(c)
    return tuple(out)


@dataclass(frozen=True)
class DrugMention:
    surface: str                    # the words as written in the question
    key: str                        # Filters.drug value: ingredient, or brand name for a brand mention
    kind: str                       # "ingredient" | "brand" | "alias" (synonym) | "brand_alias"
    ingredients: tuple[str, ...]    # canonical ingredient(s)
    start: int
    end: int


def _usable(surface: str) -> bool:
    """A surface can stand for a drug: has a 3-letter word and is not a lone common/salt word."""
    if not re.search(r"[a-z]{3}", surface):
        return False
    words = _TOKEN.findall(surface)
    return not (len(words) == 1 and words[0] in NON_DRUG_WORDS)


class DrugNormalizer:
    """Surface form -> (key, kind, ingredients), built from (brand, generic) pairs. Deterministic: the
    pairs are sorted first, so input order never changes the result.

    aliases: synonym -> target name, read like the ingredient (default: drug_aliases.SYNONYMS).
    brand_aliases: out-of-corpus brand -> target name, read like a brand (a product) when merging
    (default: drug_aliases.BRAND_ALIASES when `aliases` is also left out, else none). A target that is not
    a corpus name is skipped, and a corpus name always wins over an alias spelled the same.
    """

    def __init__(self, pairs: Iterable[tuple[str | None, str | None]], aliases: Mapping[str, str] | None = None,
                 brand_aliases: Mapping[str, str] | None = None):
        if brand_aliases is None:
            brand_aliases = BRAND_ALIASES if aliases is None else {}
        if aliases is None:
            aliases = SYNONYMS
        uniq = sorted({((b or "").strip(), (g or "").strip()) for b, g in pairs})
        self.ingredients: set[str] = set()
        self._entry: dict[str, tuple[str, str]] = {}          # surface -> (key, kind)
        self._ings: dict[tuple[str, str], tuple[str, ...]] = {}  # (key, kind) -> ingredients

        labels = []
        for brand, generic in uniq:
            if not generic:
                brand, generic = "", brand
            ings = ingredients_of(generic)
            if not ings:
                continue
            labels.append((brand, generic, ings))
            self.ingredients.update(ings)
            self._add_generic(generic)
        firsts: dict[str, set[str]] = {}
        for brand, _generic, ings in labels:
            if not brand:
                continue
            parts = ingredients_of(brand)
            if parts and set(parts) <= set(ings):       # "Metformin Hydrochloride" in the brand column
                self._add_generic(brand)
                continue
            key = canonical_ingredient(brand)
            if not key:
                continue
            old = self._ings.get((key, "brand"), ())
            self._ings[(key, "brand")] = old + tuple(i for i in ings if i not in old)
            for s in (brand.lower(), key):
                if _usable(s):
                    self._entry.setdefault(s, (key, "brand"))
            words = _TOKEN.findall(brand.lower())
            if len(words) > 1 and _FIRST_WORD.fullmatch(words[0]) and words[0] not in NON_DRUG_WORDS:
                firsts.setdefault(words[0], set()).add(key)
        for w, ks in sorted(firsts.items()):
            if len(ks) == 1 and w not in self._entry:        # ambiguous first words are not used
                self._entry[w] = (next(iter(ks)), "brand")
        for kind, table in (("alias", aliases), ("brand_alias", brand_aliases)):
            for alias, target in sorted(table.items()):
                alias, target = alias.lower().strip(), target.lower().strip()
                hit = self._entry.get(target)
                if alias in self._entry or hit is None or not _usable(alias):
                    continue
                self._entry[alias] = (hit[0], kind)
                self._ings[(hit[0], kind)] = self._ings[hit]
        # longest first, so "metformin hydrochloride" is taken before "metformin"
        self._order = sorted(self._entry, key=lambda s: (-len(s), s))
        self._runs = {s: frozenset(_RUNS.findall(s)) for s in self._order}
        self._rx: dict[str, re.Pattern] = {}

    def _add_generic(self, name: str) -> None:
        for p in _parts(name):
            c = canonical_ingredient(p)
            if not c:
                continue
            self._ings[(c, "ingredient")] = (c,)
            for s in (p.lower(), c):
                if _usable(s):
                    self._entry[s] = (c, "ingredient")   # an ingredient reading beats a brand reading

    @property
    def surfaces(self) -> dict[str, str]:
        """surface form -> filter key."""
        return {s: k for s, (k, _) in self._entry.items()}

    def normalize(self, name: str) -> tuple[str, ...]:
        """Canonical ingredient(s) of one name; () when the name is unknown."""
        low = (name or "").lower().strip()
        for s in (low, canonical_ingredient(low)):
            if s in self._entry:
                return self._ings[self._entry[s]]
        return ()

    def find(self, query: str) -> list[DrugMention]:
        """Drug mentions in query order: whole words, longest match first, no overlaps, merged."""
        ql = (query or "").lower()
        runs = set(_RUNS.findall(ql))
        cands = []
        for s in self._order:
            if not self._runs[s] <= runs:
                continue
            rx = self._rx.get(s)
            if rx is None:
                rx = self._rx[s] = re.compile(r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9])")
            cands += [(m.start(), m.end(), s) for m in rx.finditer(ql)]
        taken: list[tuple[int, int, str]] = []
        for a, b, s in sorted(cands, key=lambda c: (c[0] - c[1], c[0])):
            if all(b <= x or a >= y for x, y, _ in taken):
                taken.append((a, b, s))
        text = query if len(query or "") == len(ql) else ql
        mentions = []
        for a, b, s in sorted(taken):
            key, kind = self._entry[s]
            mentions.append(DrugMention(text[a:b], key, kind, self._ings[(key, kind)], a, b))
        return _merge(mentions)


PRODUCT_KINDS = frozenset({"brand", "brand_alias"})


def _merge(mentions: list[DrugMention]) -> list[DrugMention]:
    """One mention per key. A brand (corpus brand or brand alias) is dropped when the question also names
    every one of its ingredients: "Lopressor and metoprolol" -> metoprolol; "Entresto, sacubitril and
    valsartan" -> sacubitril, valsartan. Two brands never cancel each other ("Lopressor vs Toprol-XL" stays
    two drugs), and a combination brand stays when only some of its ingredients are named."""
    named = {i for m in mentions if m.kind not in PRODUCT_KINDS for i in m.ingredients}
    out, seen = [], set()
    for m in mentions:
        if m.key in seen or (m.kind in PRODUCT_KINDS and set(m.ingredients) <= named):
            continue
        seen.add(m.key)
        out.append(m)
    return out
