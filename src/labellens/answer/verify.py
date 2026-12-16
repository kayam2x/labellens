"""Citation support verifier.

Default is a fast lexical verifier: the Stage 1 rule layer (quantities, negation, direction, then
content-word overlap against the cited chunk). LABELLENS_VERIFIER=hybrid adds Stage 2, an NLI
entailment check (answer/nli.py), on sentences Stage 1 passes or finds ambiguous; =nli is NLI only.
"""
from __future__ import annotations
import os
import re
from dataclasses import dataclass, field
from typing import Protocol

from .chunks import Chunk

CITE = re.compile(r"\[(\d+)\]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])|(?<=\])\s+(?=[A-Z0-9(])|\n+")
_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUM = re.compile(r"\d+(?:\.\d+)?")
STOP = set("""a an the and or of to in on for with by is are was were be been as at it its this that these
those from may can not no than then there their which who whom whose when what why how should would could
does do did has have had if into also such other any all each per label drug patients patient use used""".split())


@dataclass
class SentenceCheck:
    text: str              # sentence without citation markers
    raw: str               # sentence as generated
    cited: list[int]
    supported: bool
    score: float
    best_n: int | None = None
    span: tuple[int, int] | None = None   # char offsets in best chunk text


@dataclass
class VerifyResult:
    sentences: list[SentenceCheck] = field(default_factory=list)

    @property
    def kept(self): return [s for s in self.sentences if s.supported]
    @property
    def dropped(self): return [s for s in self.sentences if not s.supported]
    @property
    def drop_rate(self):
        return len(self.dropped) / len(self.sentences) if self.sentences else 1.0


# "<drug>: not mentioned in the sources." is the prompt's sanctioned way to admit a gap in a
# multi-drug answer. It has no citation by design, so it is neither support nor a failure.
_GAP = re.compile(r"\bnot (?:mentioned|found|stated|discussed|addressed|described) in (?:the |any )?(?:provided )?(?:sources?|labels?)\b", re.I)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text.strip()) if s and s.strip()]


# ---- citation parsing -------------------------------------------------------
# Small models write citations many ways: "[1]", "[1][2]", "[1, 2]", "[1-3]", "[Source 1]",
# "(1)", "(1, 2)", "(Source 2)", and put them before the sentence ("[1][2] The label...")
# as often as after it. normalize_citations() rewrites all of these to "[n]" and
# parse_answer() attaches each marker group to the sentence it belongs to.
_NUMLIST = r"\d+(?:\s*(?:,|-|–|and)\s*\d+)*"
_BRACKET = re.compile(r"\[\s*(?:(?:sources?|src|ref|doc(?:ument)?)\s*)?(" + _NUMLIST + r")\s*\]", re.I)
_PAREN_SRC = re.compile(r"\(\s*(?:sources?|src|ref|doc(?:ument)?)\s*(" + _NUMLIST + r")\s*\)", re.I)
_PAREN = re.compile(r"\(\s*(\d{1,2}(?:\s*,\s*\d{1,2})*)\s*\)")
_PLACEHOLDER = re.compile(r"\[\s*n\s*\]", re.I)
_GROUP = re.compile(r"((?:\[\d+\][ \t]*)+)")
_ENUM = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*•])\s+")
_BOUND = re.compile(r"(?<=[.!?])[\"'”’)]*\s+")


def _expand(nums: str) -> list[int]:
    out: list[int] = []
    for part in re.split(r"\s*(?:,|and)\s*", nums.strip()):
        m = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", part)
        if m:
            a, b = int(m[1]), int(m[2])
            out += list(range(a, b + 1)) if 0 < b - a <= 20 else [a, b]
        elif part.isdigit():
            out.append(int(part))
    return out


# Inline enumerations "(1) nausea, (2) headache" are list labels, not citations: a run of
# "(1) word ... (2) word" on one line is stripped before parenthesised numbers are read.
_ENUM_PAREN = re.compile(r"\((\d)\)\s+(?=[A-Za-z])")


def _strip_inline_enums(text: str) -> str:
    def line(ln: str) -> str:
        nums = [int(m[1]) for m in _ENUM_PAREN.finditer(ln)]
        if len(nums) >= 2 and nums[:2] == [nums[0], nums[0] + 1] and nums[0] in (1, 2):
            return _ENUM_PAREN.sub("", ln)
        return ln
    return "\n".join(line(ln) for ln in text.split("\n"))


def normalize_citations(text: str) -> str:
    def rep(m): return "".join(f"[{n}]" for n in _expand(m[1]))
    # "[n]" is the model admitting it has no source: mark the sentence with the invalid
    # source 0 so it cannot inherit a neighbour's citation and is never supported
    text = _PLACEHOLDER.sub("[0]", text)
    text = _strip_inline_enums(text)
    text = _BRACKET.sub(rep, text)
    text = _PAREN_SRC.sub(rep, text)
    return _PAREN.sub(rep, text)


@dataclass
class ParsedSentence:
    raw: str             # sentence with canonical [n] markers at the end
    text: str            # sentence without markers
    cited: list[int]
    inherited: bool = False   # citations borrowed from a neighbour in the same paragraph


def parse_answer(answer: str) -> list[ParsedSentence]:
    """Split an answer into sentences, attaching leading or trailing citation groups."""
    text = normalize_citations(re.sub(r"^\s*answer\s*:\s*", "", answer.strip(), flags=re.I))
    leading = bool(re.match(r"\s*\[\d+\]", text))   # answer style: markers before sentences
    out: list[ParsedSentence] = []
    for para in re.split(r"\n+", text):
        para = _ENUM.sub("", para)
        sents: list[list] = []          # [text, cites]
        cur, cur_c, pending = "", [], []

        def close():
            nonlocal cur, cur_c, pending
            if cur.strip():
                sents.append([cur.strip(), cur_c + pending])
            elif cur_c and sents:
                sents[-1][1] += cur_c
            cur, cur_c, pending = "", [], []

        pieces = _GROUP.split(para)
        for i, piece in enumerate(pieces):
            if i % 2:   # marker group
                nums = [int(n) for n in CITE.findall(piece)]
                rest = "".join(pieces[i + 1:]).strip()
                if cur.strip():
                    cur_c += nums                      # "... exposure [1]." / "(1)," mid-sentence
                elif sents and (not leading or not rest or rest[0] in ".,;:"):
                    sents[-1][1] += nums               # "sentence. [1][2]" trailing style
                else:
                    pending += nums                    # "[1][2] The label..." leading style
                continue
            parts = _BOUND.split(piece)
            for j, part in enumerate(parts):
                if j < len(parts) - 1:
                    cur += part
                    close()
                else:
                    cur += part
                    if re.search(r"[.!?][\"'”’)]*\s*$", part) and part.strip():
                        close()
        close()
        # sentences ending with ":" are list headers, not claims
        sents = [s for s in sents if not s[0].rstrip().endswith(":")]
        # uncited sentences inherit from the nearest cited sentence in the paragraph
        # (forward for leading style, else the next cited one); the verifier still checks them
        inh = [False] * len(sents)
        for k, s in enumerate(sents):
            if s[1]:
                continue
            order = list(range(k - 1, -1, -1)) + list(range(k + 1, len(sents))) if leading \
                else list(range(k + 1, len(sents))) + list(range(k - 1, -1, -1))
            src = next((m for m in order if sents[m][1] and not inh[m]), None)
            if src is not None:
                s[1], inh[k] = list(sents[src][1]), True
        for (t, c), h in zip(sents, inh):
            clean = re.sub(r"\s*\[\d+\]", "", t).strip()
            clean = re.sub(r"\s+([.,;:!?])", r"\1", clean)
            if not clean:
                continue
            cited = list(dict.fromkeys(c))
            body = clean[:-1] if clean[-1:] in ".!?" else clean
            end = clean[-1] if clean[-1:] in ".!?" else "."
            raw = body + ("".join(f" [{n}]" for n in cited[:1]) + "".join(f"[{n}]" for n in cited[1:])) + end
            out.append(ParsedSentence(raw, clean, cited, h))
    return out


def has_citations(answer: str) -> bool:
    """True if at least one sentence with content words carries a citation."""
    return any(any(n >= 1 for n in p.cited) and content_words(p.text) for p in parse_answer(answer))


def content_words(s: str) -> set[str]:
    return {w for w in _WORD.findall(s.lower()) if w not in STOP and (len(w) > 2 or w.isdigit())}


def best_span(sentence: str, chunk_text: str) -> tuple[int, int]:
    """Char offsets of the chunk sentence that best overlaps `sentence`."""
    words = content_words(sentence)
    best, best_score, pos = (0, min(len(chunk_text), 200)), -1.0, 0
    for piece in split_sentences(chunk_text):
        start = chunk_text.find(piece, pos)
        if start < 0:
            continue
        pos = start + len(piece)
        sc = len(words & content_words(piece))
        if sc > best_score:
            best, best_score = (start, start + len(piece)), sc
    return best


class Scorer(Protocol):
    def __call__(self, claim: str, evidence: str) -> float: ...


# ---- rule layer: quantities, negation, direction (docs/spec-verifier-rules.md) ----------------
def _unit_table() -> dict[str, tuple[str, float]]:
    t: dict[str, tuple[str, float]] = {}
    def add(dim, factor, *names):
        for n in names:
            t[n] = (dim, factor)
    add("mass", 1e3, "kg", "kilogram", "kilograms")
    add("mass", 1.0, "g", "gram", "grams")
    add("mass", 1e-3, "mg", "milligram", "milligrams")
    add("mass", 1e-6, "mcg", "ug", "µg", "μg", "microgram", "micrograms")
    add("mass", 1e-9, "ng", "nanogram", "nanograms")
    add("vol", 1.0, "l", "liter", "liters", "litre", "litres")
    add("vol", 0.1, "dl", "deciliter", "deciliters")
    add("vol", 1e-3, "ml", "milliliter", "milliliters", "millilitre", "millilitres")
    add("vol", 1e-6, "ul", "µl", "μl", "microliter", "microliters")
    for name, alias in (("iu", ("iu",)), ("unit", ("unit", "units")), ("meq", ("meq",)),
                        ("mmol", ("mmol",)), ("mmhg", ("mmhg",)), ("pct", ("%", "percent"))):
        add(name, 1.0, *alias)
    return t


_UNITS = _unit_table()
_NUMTXT = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_UNIT_ALT = "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
_PER_WORDS = r"(?:kg|m2|ml|l|dl|min|hour|hr|h|day|d)\b"   # "per" counts only before these
_PER = rf"(?:/\s*(?:1\s*)?|\s+per\s+(?:1\s*)?(?={_PER_WORDS}))"   # "mg/kg", "mg/1 mL", "mg per kg"
_QTY = re.compile(rf"(?<![\w.])({_NUMTXT})(?:[\s-]*({_UNIT_ALT})(?![a-zµμ])(?:{_PER}([a-zµμ][a-z0-9µμ]*))?)?", re.I)
_RANGE_GAP = re.compile(r"\s*(?:to|-|–|—|or|and)\s*", re.I)
_DIGIT_LETTERS = str.maketrans("0123456789.-", "abcdefghijpn")


@dataclass
class _Q:
    raw: str     # the number as written, commas removed
    tok: str     # canonical digit-free token: dimension, denominator, value to 6 significant digits


def _canon(text: str) -> tuple[str, list[_Q]]:
    """`text` with every number+unit replaced by one canonical token (so 2 g and 2000 mg are the same
    word), plus the list of those quantities. Case is kept (the sentence splitter needs it); numbers
    without a unit are left as written."""
    text = re.sub(r"/\s?m\s?2\b", "/m2", text.replace("²", "2"))   # label text has "mg/m²" and "mg/m 2"
    ms = list(_QTY.finditer(text))
    units = [m.group(2) and m.group(2).lower() for m in ms]
    dens = [m.group(3) and m.group(3).lower() for m in ms]
    dens = [None if d in ("day", "d") else d for d in dens]   # "14 mg once daily" is "14 mg/day"
    for i in range(len(ms) - 2, -1, -1):   # "5 to 10 mg": the 5 takes the unit of the 10
        if units[i] is None and units[i + 1] and _RANGE_GAP.fullmatch(text[ms[i].end():ms[i + 1].start()]):
            units[i], dens[i] = units[i + 1], dens[i + 1]
    out, qs, last = [], [], 0
    for m, u, d in zip(ms, units, dens):
        out.append(text[last:m.start()])
        last = m.end()
        raw = m.group(1).replace(",", "")
        if u is None:
            out.append(m.group(0))
            continue
        dim, factor = _UNITS[u]
        key = re.sub(r"[^a-z0-9.\-]", "x", f"{dim}|{d or ''}|{float(raw) * factor:.6g}")
        tok = "qty" + key.translate(_DIGIT_LETTERS)
        qs.append(_Q(raw, tok))
        out.append(f" {tok} " if m.group(2) is not None else tok)
    out.append(text[last:])
    return "".join(out), qs


_NEG_IDIOM = re.compile(r"\b(?:not\s+(?:to\s+)?exceed|(?:no|not)\s+more\s+than|with\s+or\s+without|"
                        r"whether\s+or\s+not|or\s+not|not\s+only)\b")   # limits and "either way" phrases, not negation
_NEG = {"not", "no", "never", "without", "avoid", "avoids", "avoided", "avoiding",
        "cannot", "neither", "none", "nothing", "prohibited"}   # not "nor": chemical names (19-nor-...)
_TOK = re.compile(r"[a-z]+(?:['’]t)?")
_UP = re.compile(r"(?:increas|elevat|enhanc|potentiat|prolong)[a-z]*|rais(?:e|es|ed|ing)|higher|greater|"
                 r"ris(?:e|es|ing|en)|rose")
_DOWN = re.compile(r"(?:decreas|reduc|diminish|declin|shorten)[a-z]*|lower(?:s|ed|ing)?")
# words that make a claim assert something (a modal, a copula, or an imperative), so it can contradict
_FRAME = {"is", "are", "was", "were", "be", "can", "may", "might", "should", "must", "will", "would", "could",
          "shall", "take", "use", "give", "administer", "start", "continue", "stop", "discontinue"}
# claims about the label itself ("... in the Contraindications section", "X mentions Y") say nothing
# about what the label advises, so negation words in them are not compared
_META = re.compile(r"\b(?:sections?|headings?|subsections?|mention\w*)\b", re.I)
_LEAD, _TRAIL = 4, 3   # tokens kept before / after the words the claim and the source share ("Avoid concomitant use of X")


_UNKNOWN = re.compile(r"\b(?:(?:it\s+is\s+)?not\s+(?:known|established|clear)|unknown)\s+(?:whether|if)\b")


def _tokens(text: str) -> list[str]:
    """"It is not known whether X" becomes "not X": the cue then sits next to X."""
    return _TOK.findall(_NEG_IDIOM.sub(" ", _UNKNOWN.sub(" not ", text.lower())))


def _negated(toks: list[str], contra: bool = True) -> bool:
    """Any negation cue; the contraindicat* family counts as one more cue that cancels a plain cue
    ("not contraindicated" is permission). Presence, not a count: tables repeat words ("None None")."""
    cue = any(w in _NEG or w.endswith(("n't", "n’t")) for w in toks)
    return cue != (contra and any(w.startswith("contraindicat") for w in toks))


def _directions(toks: list[str]) -> set[str]:
    return {"up" for w in toks if _UP.fullmatch(w)} | {"down" for w in toks if _DOWN.fullmatch(w)}


def _near(text: str, cw: set[str]) -> list[str]:
    """The tokens of `text` around the words it shares with the claim: a cue far from them is about
    something else."""
    toks = _tokens(text)
    hit = [i for i, w in enumerate(toks) if w in cw]
    return toks[max(0, hit[0] - _LEAD): hit[-1] + _TRAIL + 1] if hit else toks


def _agrees(claim: str, cw: set[str], evidence: str) -> bool:
    """Polarity and direction of the claim against the evidence it overlaps most. Candidates are each
    sentence and each clause of it (split at , and ;), read only near the shared words. A list item also
    reads the header sentence above it ("... are contraindicated for:" then bullets). Any best candidate
    that agrees is enough. Polarity is skipped for gap statements and for claims about a section; for a
    fragment that asserts nothing the contraindicat* family is not compared (only plain cues are)."""
    ctoks = _tokens(claim)
    # a fragment under a Contraindications heading ("Hypersensitivity to X") need not say "contraindicated":
    # for claims with no modal, copula, imperative or contraindicat* word, only plain cues are compared
    contra = any(w in _FRAME or w.startswith("contraindicat") for w in ctoks)
    cneg, cdirs = _negated(ctoks, contra), _directions(ctoks)
    check_pol = not (_META.search(claim) or _GAP.search(claim))
    cands, prev = [], ""
    for sent in split_sentences(evidence):
        head = prev if prev.rstrip().endswith(":") else ""
        cands.append((sent, head))
        cands.extend((c, "") for c in re.split(r"[,;]", sent) if c.strip())
        prev = sent
    scored = [(len(cw & content_words(t)), t, h) for t, h in cands]
    top = max((n for n, _, _ in scored), default=0)
    if top == 0:
        return True   # nothing to compare against
    for n, t, h in scored:
        if n != top:
            continue
        etoks = _near(t, cw) + (_tokens(h) if h else [])
        if check_pol and _negated(etoks, contra) != cneg:
            continue
        edirs = _directions(etoks)
        if cdirs and edirs and not cdirs & edirs:
            continue
        return True
    return False


def lexical_score(claim: str, evidence: str) -> float:
    cc, cq = _canon(claim)
    cw = content_words(cc)
    if not cw:
        return 1.0
    ec, eq = _canon(evidence)
    have = {q.tok for q in eq}
    with_unit = {q.raw for q in eq}
    unitless = set(_NUM.findall(ec))
    for q in cq:   # a quantity that isn't in the source (same unit dimension, same amount) is never supported
        if q.tok not in have and not (q.raw in unitless and q.raw not in with_unit):
            return 0.0
    nums = set(_NUM.findall(cc))
    if nums and not nums <= set(_NUM.findall(evidence)):
        return 0.0   # a number that isn't in the source is never supported
    if not _agrees(cc, cw, ec):
        return 0.0   # the source says the opposite (negation or direction)
    return len(cw & content_words(ec)) / len(cw)


_SCORERS: dict = {}   # (mode, threshold, NLIConfig, fake) -> (scorer, t): one model per config, not per call


def get_scorer(name: str | None = None) -> tuple[Scorer, float]:
    """LABELLENS_VERIFIER: lexical (default, also when empty; the Stage 1 rule layer above), hybrid (Stage 1
    first, then Stage 2 NLI where Stage 1 passed or is unsure; answer/nli.py) or nli (NLI only). lexical and
    hybrid use LABELLENS_SUPPORT_THRESHOLD (0.6, the deployed default); nli keeps 0.5. Models load lazily."""
    name = (name or os.getenv("LABELLENS_VERIFIER") or "").strip().lower() or "lexical"
    threshold = float(os.getenv("LABELLENS_SUPPORT_THRESHOLD", "0.6"))
    if name == "lexical":
        return lexical_score, threshold
    from . import nli   # imported only when asked for: the default path never touches NLI code
    if name not in ("hybrid", "nli"):
        raise ValueError(f"LABELLENS_VERIFIER={name!r}: expected lexical, hybrid or nli")
    cfg = nli.NLIConfig.from_env()
    key = (name, threshold if name == "hybrid" else None, cfg, nli._fake_models())   # env changes get their own
    return _SCORERS.get(key) or _SCORERS.setdefault(key, (   # built only on a miss; models load on first use
        (nli.HybridScorer(nli.get_nli_backend(cfg), threshold, cfg), threshold) if name == "hybrid" else (nli.NLIScorer(cfg=cfg), 0.5)))

_SALT = {"hydrochloride", "sodium", "potassium", "calcium", "acetate", "sulfate", "phosphate",
         "tablets", "injection", "extended", "release", "and", "oral", "solution", "capsules"}


def _drug_terms(chunks: list[Chunk]) -> dict[str, set[int]]:
    """Distinctive drug-name words (>= 5 letters, not salts) -> indices of chunks they belong to."""
    out: dict[str, set[int]] = {}
    for i, c in enumerate(chunks, 1):
        for name in c.drug_names or []:
            for w in re.findall(r"[a-z]+", name.lower()):
                if len(w) >= 5 and w not in _SALT and w not in STOP:
                    out.setdefault(w, set()).add(i)
    return out


def wrong_drug(sentence: str, n: int, chunks: list[Chunk], terms: dict[str, set[int]]) -> bool:
    """True if the sentence names a drug from another retrieved label that chunk n neither
    belongs to nor mentions (e.g. a tamsulosin claim attached to a venlafaxine chunk)."""
    words = set(re.findall(r"[a-z]+", sentence.lower()))
    text = chunks[n - 1].text.lower()
    return any(n not in idx and w not in text for w, idx in terms.items() if w in words)


def verify(answer: str, chunks: list[Chunk], scorer: Scorer | None = None,
           threshold: float | None = None) -> VerifyResult:
    if scorer is None:
        scorer, default_t = get_scorer()
        threshold = default_t if threshold is None else threshold
    threshold = 0.6 if threshold is None else threshold
    res = VerifyResult()
    terms = _drug_terms(chunks)
    for p in parse_answer(answer):
        text = p.text
        if not content_words(text):
            continue   # "[n]", "Sources:" etc. carry no claim; never count them as support
        valid = [n for n in p.cited if 1 <= n <= len(chunks)]
        if (not valid or p.inherited) and _GAP.search(text) and len(content_words(text)) <= 8:
            continue   # an honest gap statement, not a claim
        best_s, best_n = 0.0, None
        passing = []
        for n in valid:
            s = 0.0 if wrong_drug(text, n, chunks, terms) else scorer(text, chunks[n - 1].text)
            if s >= threshold:
                passing.append(n)
            if s > best_s:
                best_s, best_n = s, n
        ok = bool(valid) and best_s >= threshold
        if ok:
            valid = passing   # show only the sources that actually support the sentence
        span = best_span(text, chunks[best_n - 1].text) if best_n else None
        raw = p.raw
        if ok and valid != p.cited:
            body, end = (text[:-1], text[-1]) if text[-1:] in ".!?" else (text, ".")
            raw = body + " " + "".join(f"[{n}]" for n in valid) + end
        res.sentences.append(SentenceCheck(text, raw, valid, ok, round(best_s, 3), best_n, span))
    return res
