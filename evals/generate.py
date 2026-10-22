"""Draft golden questions from data/labellens.db (spec 4.6).

python -m evals.generate --db data/labellens.db --out evals/golden.jsonl --total 60

Template-based and deterministic (seeded), so it runs offline and in CI. Every
drafted item has reviewed=False; spot-check by hand and flip it to True.
Items with source="hand" in an existing golden file are preserved.
"""
from __future__ import annotations

import argparse
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from labellens.ingest.loinc import LOINC_TO_TITLE

from .schema import CATEGORIES, GoldItem, load_golden, save_golden

BOXED, INDIC, DOSAGE, CONTRA = "34066-1", "34067-9", "34068-7", "34070-3"
WARN, WARN_OLD, ADVERSE, INTER = "43685-7", "34071-1", "34084-4", "34073-7"
G1_SECTIONS = (INTER, WARN, WARN_OLD, BOXED, CONTRA)
G3_SECTIONS = (WARN, WARN_OLD, ADVERSE, BOXED, CONTRA, INTER)
NAMES = {BOXED: "Boxed Warning", INDIC: "Indications and Usage", DOSAGE: "Dosage and Administration",
         CONTRA: "Contraindications", WARN: "Warnings and Precautions", WARN_OLD: "Warnings",
         ADVERSE: "Adverse Reactions", INTER: "Drug Interactions"}
STOP = set("""a an and are as at be been by can could did do does for from has have if in into is it its may
might must no not of on or other patients patient should such than that the their there these this those to
use used using was were when which while who will with within without warning warnings precautions
including include includes dosage administration recommended dose doses reactions adverse drug drugs see
section table tablets tablet clinical increase increased risk label labeling information test fixture synthetic
real text also after before during each more most only over under upon""".split())
DRUGLIKE = re.compile(r"(azole|mycin|cillin|statin|pril|sartan|olol|dipine|avir|mab|nib|floxacin|prazole|"
                      r"oxetine|triptan|parin|farin|xaban|gliptin|formin|cycline|thiazide|semide|done|pam|lam)$")
FAKE_DRUGS = ["Zentrovix", "Kalumerase", "Fendraquil", "Oxavitrene", "Brimozelan", "Tarquilomab",
              "Velondipril", "Systraxane", "Quorinavir", "Plendaxum", "Morvatenib", "Lusiprazine"]
OFF_TOPIC = ["What is the current retail price of {d} at a pharmacy?",
             "Who is the CEO of the company that makes {d}?",
             "How many units of {d} were sold last year?",
             "What do online reviews say about {d}?",
             "Is {d} available over the counter in Canada?"]


def clean(text: str) -> str:
    return re.sub(r"^SYNTHETIC TEST FIXTURE - not real label text\.\s*", "", text or "").strip()


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean(text)) if len(s.split()) >= 4]


def terms(text: str, drug_words: set[str]) -> list[str]:
    """Salient terms, drug-like words first, then long content words."""
    toks = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", clean(text))
    seen, druglike, other = set(), [], []
    for t in toks:
        lt = t.lower()
        if lt in STOP or lt in seen or lt in drug_words or t.isupper():
            continue
        seen.add(lt)
        (druglike if DRUGLIKE.search(lt) else other).append(lt)
    other.sort(key=lambda w: -len(w))
    return druglike + [w for w in other if len(w) >= 6]


def drug_name(lab: dict) -> str:
    g = (lab["generic"] or "").split(",")[0].strip()
    return (g or lab["brand"] or lab["set_id"]).lower()


def load(db: str):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    labels = [dict(r) for r in con.execute("SELECT * FROM labels")]
    secs = defaultdict(dict)
    for r in con.execute("SELECT id, set_id, version, loinc_code, text FROM sections"):
        secs[(r["set_id"], r["version"])][r["loinc_code"]] = r["text"]
    tables = defaultdict(int)
    for r in con.execute("SELECT section_id FROM tables"):
        tables[r["section_id"]] += 1
    con.close()
    by_set = defaultdict(list)
    for L in labels:
        by_set[L["set_id"]].append(L)
    vkey = lambda L: (L["effective_time"] or "", int(L["version"]) if str(L["version"]).isdigit() else 0)
    for v in by_set.values():
        v.sort(key=vkey)
    return by_set, secs, tables


def generate(db: str, total: int = 60, seed: int = 7) -> list[GoldItem]:
    rng = random.Random(seed)
    by_set, secs, tables = load(db)
    latest = {s: v[-1] for s, v in by_set.items()}
    drug_words = {w for L in latest.values() for f in (L["brand"], L["generic"]) for w in re.findall(r"[a-z]+", (f or "").lower())}
    per = max(1, total // 5)
    order = sorted(latest)
    rng.shuffle(order)
    out: dict[str, list[GoldItem]] = defaultdict(list)

    def add(cat, q, gold, drugs, hint=None, answerable=True):
        if any(i.question == q for i in out[cat]):
            return
        out[cat].append(GoldItem(f"{cat.lower()}-{len(out[cat]) + 1:04d}", cat, q, answerable, gold, drugs, hint))

    def g(L, code, version=False):
        return {"set_id": L["set_id"], "section": code, "version": L["version"] if version else None}

    # G1: warnings & interactions. Round-robin over labels, one question per pass.
    for _ in range(3):
        for s in order:
            if len(out["G1"]) >= per:
                break
            L, S = latest[s], secs[(s, latest[s]["version"])]
            d = drug_name(L)
            avail = [c for c in G1_SECTIONS if clean(S.get(c, ""))]
            if not avail:
                continue
            code = rng.choice(avail)
            ts = terms(S[code], drug_words)
            if code == INTER and ts:
                t = ts[0]
                add("G1", f"Does the {d} label list an interaction with {t}?", [g(L, code)], [d], _hint(S[code], t))
            elif code == BOXED:
                add("G1", f"What does the boxed warning for {d} say?", [g(L, code)], [d], _first(S[code]))
            elif code == CONTRA:
                add("G1", f"What are the contraindications for {d}?", [g(L, code)], [d], _first(S[code]))
            elif ts:
                t = rng.choice(ts[:3])
                add("G1", f"Does {d}'s label warn about {t}?", [g(L, code)], [d], _hint(S[code], t))
    # G2: dosing & tables.
    for s in order:
        if len(out["G2"]) >= per:
            break
        L, S = latest[s], secs[(s, latest[s]["version"])]
        txt = clean(S.get(DOSAGE, ""))
        if not txt:
            continue
        d = drug_name(L)
        gl = [g(L, DOSAGE)]
        low = txt.lower()
        if "renal" in low or "egfr" in low:
            add("G2", f"How should the {d} dose be adjusted for renal impairment?", gl, [d], _hint(txt, "renal"))
        elif "hepatic" in low:
            add("G2", f"How should the {d} dose be adjusted for hepatic impairment?", gl, [d], _hint(txt, "hepatic"))
        elif "pediatric" in low:
            add("G2", f"What is the recommended pediatric dose of {d}?", gl, [d], _hint(txt, "pediatric"))
        else:
            add("G2", f"What is the recommended dosage of {d}?", gl, [d], _first(txt))
        if tables.get(f"{s}:{L['version']}:{DOSAGE}") and len(out["G2"]) < per:
            add("G2", f"What does the dosing table in the {d} label show?", gl, [d])
    for s in order:  # top up with generic dosing questions
        if len(out["G2"]) >= per:
            break
        L, S = latest[s], secs[(s, latest[s]["version"])]
        if clean(S.get(DOSAGE, "")):
            add("G2", f"What is the recommended starting dose of {drug_name(L)}?", [g(L, DOSAGE)], [drug_name(L)])
    # G3: cross-drug comparison - a term shared by >=2 drugs in the same section.
    shared = defaultdict(list)
    for s in order:
        L = latest[s]
        for code in G3_SECTIONS:
            for t in set(terms(secs[(s, L["version"])].get(code, ""), drug_words)[:15]):
                shared[(code, t)].append(L)
    pairs = [(k, v) for k, v in shared.items() if len({drug_name(x) for x in v}) >= 2]
    rng.shuffle(pairs)
    pairs.sort(key=lambda kv: -len(kv[1]))
    for (code, t), labs in pairs:
        if len(out["G3"]) >= per:
            break
        labs = list({drug_name(x): x for x in labs}.values())[:3]
        names = [drug_name(x) for x in labs]
        add("G3", f"Which of {', '.join(names[:-1])} and {names[-1]} mention {t} in their {NAMES.get(code, code)} section?",
            [g(x, code) for x in labs], names)
    if len(out["G3"]) < per:  # fallback: compare boxed warnings / contraindications
        for code in (BOXED, CONTRA, WARN):
            labs = [latest[s] for s in order if clean(secs[(s, latest[s]["version"])].get(code, ""))]
            for a, b in zip(labs[::2], labs[1::2]):
                if len(out["G3"]) >= per:
                    break
                add("G3", f"Compare the {NAMES[code]} sections of {drug_name(a)} and {drug_name(b)}.",
                    [g(a, code), g(b, code)], [drug_name(a), drug_name(b)])
    # G4: label changes across consecutive versions. Gold = the same section in both versions.
    g4_pool = []
    for s in order:
        for old, new in zip(by_set[s], by_set[s][1:]):
            so, sn = secs[(s, old["version"])], secs[(s, new["version"])]
            for code in sorted(set(so) & set(sn), key=_g4_rank):
                if code in G4_SKIP:
                    continue
                added, removed = section_diff(so[code], sn[code])
                hint = g4_hint(added, removed, so[code], sn[code])
                if hint:
                    g4_pool.append((s, old, new, code, hint))
    # Round-robin: one change per label per pass, most important section first.
    used = defaultdict(int)
    for rnd in range(6):
        for s, old, new, code, hint in g4_pool:
            if len(out["G4"]) >= per:
                break
            if used[s] != rnd or any(i.gold and i.gold[0]["section"] == code and i.gold[0]["set_id"] == s for i in out["G4"]):
                continue
            used[s] += 1
            d, nm = g4_name(new), NAMES.get(code, LOINC_TO_TITLE.get(code, f"section {code}"))
            q = (f"What changed in the {nm} section of the {d} label between version {old['version']} "
                 f"({fmt_date(old['effective_time'])}) and version {new['version']} ({fmt_date(new['effective_time'])})?")
            gold = [g4_gold(old, code), g4_gold(new, code)]
            add("G4", q, gold, [d], hint)
    # G5: unanswerable. Mix fake drugs, missing sections, off-topic.
    fakes = FAKE_DRUGS[:]
    rng.shuffle(fakes)
    i = 0
    while len(out["G5"]) < per and i < per * 4:
        kind = i % 3
        if kind == 0 and fakes:
            add("G5", f"What is the maximum daily dose of {fakes.pop()}?", [], [], answerable=False)
        elif kind == 1:
            for s in order[i % max(1, len(order)):] + order:
                L, S = latest[s], secs[(s, latest[s]["version"])]
                if not clean(S.get(BOXED, "")):
                    add("G5", f"What does the boxed warning for {drug_name(L)} say?", [], [drug_name(L)], answerable=False)
                    break
        elif order:
            d = drug_name(latest[order[i % len(order)]])
            add("G5", OFF_TOPIC[i % len(OFF_TOPIC)].format(d=d), [], [d], answerable=False)
        i += 1
    while len(out["G5"]) < per and fakes:
        add("G5", f"Does {fakes.pop()} interact with grapefruit juice?", [], [], answerable=False)
    return [it for c in ("G1", "G2", "G3", "G4", "G5") for it in out[c]]


# G4 helpers -----------------------------------------------------------------------------
G4_SKIP = {"51945-4", "43683-2", "42229-5", "34093-5"}  # package label, recent-changes index, unclassified, refs
G4_FIRST = (BOXED, INDIC, DOSAGE, CONTRA, WARN, WARN_OLD, INTER, ADVERSE)
_NORM = re.compile(r"[^a-z0-9%./]+")


def _g4_rank(code):
    return (G4_FIRST.index(code) if code in G4_FIRST else len(G4_FIRST), code)


def _norm(sent: str) -> str:
    return _NORM.sub(" ", sent.lower()).strip()


_ALNUM = re.compile(r"[^a-z0-9]+")


def _bare(text: str) -> str:
    """Words only: case, punctuation and spacing (incl. sentence boundaries) removed."""
    return " " + _ALNUM.sub(" ", text.lower()).strip() + " "


G4_MIN_WORDS = 8


def in_text(sent: str, text: str) -> bool:
    """True if `sent` occurs in `text` ignoring case, punctuation and spacing."""
    k = _bare(sent)
    return k.strip() != "" and k in _bare(clean(text))


def g4_hint(added: list[str], removed: list[str], old: str, new: str) -> str | None:
    """First changed sentence that is only in one version (normalized), or None."""
    for x in added:
        if in_text(x, new) and not in_text(x, old):
            return x
    for x in removed:
        if in_text(x, old) and not in_text(x, new):
            return x
    return None


def section_diff(old: str, new: str, min_words: int = G4_MIN_WORDS) -> tuple[list[str], list[str]]:
    """Sentences added in `new` / removed from `old`, ignoring case, punctuation and spacing.

    Only substantive sentences (>= min_words) count, and a sentence counts as added only if it
    does not occur anywhere in the old text (and vice versa), so moved text is not a change.
    """
    on, nn = _bare(clean(old)), _bare(clean(new))
    if on == nn:
        return [], []
    so = {_norm(x): x for x in sentences(old) if len(x.split()) >= min_words}
    sn = {_norm(x): x for x in sentences(new) if len(x.split()) >= min_words}
    added = [v for k, v in sn.items() if k not in so and _bare(v) not in on and len(_bare(v).split()) >= min_words]
    removed = [v for k, v in so.items() if k not in sn and _bare(v) not in nn and len(_bare(v).split()) >= min_words]
    return added, removed


def fmt_date(eff: str) -> str:
    eff = (eff or "")[:8]
    if len(eff) == 8 and eff.isdigit():
        return f"{['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][int(eff[4:6]) - 1]} {eff[:4]}"
    return eff or "undated"


def g4_name(lab: dict) -> str:
    """Brand name when it is distinct from the generic (more specific), else the generic."""
    b = (lab["brand"] or "").strip()
    return b.lower() if b and b.lower() != drug_name(lab) else drug_name(lab)


def g4_gold(lab: dict, code: str) -> dict:
    return {"set_id": lab["set_id"], "section": code, "version": lab["version"],
            "section_id": f"{lab['set_id']}:{lab['version']}:{code}"}


def _validate_g4(it, by_set, secs, latest) -> str:
    if len(it.gold) != 2:
        return "g4_needs_two_versions"
    a, b = it.gold
    if a["set_id"] != b["set_id"] or a["section"] != b["section"] or not a.get("version") or not b.get("version"):
        return "g4_gold_mismatch"
    for gd in it.gold:
        if gd.get("section_id") and gd["section_id"] != f"{gd['set_id']}:{gd['version']}:{gd['section']}":
            return "g4_bad_section_id"
    vers = [L["version"] for L in by_set.get(a["set_id"], [])]
    if a["version"] not in vers or b["version"] not in vers or vers.index(b["version"]) != vers.index(a["version"]) + 1:
        return "g4_not_consecutive"
    ta = secs.get((a["set_id"], a["version"]), {}).get(a["section"], "")
    tb = secs.get((b["set_id"], b["version"]), {}).get(b["section"], "")
    if not clean(ta) or not clean(tb):
        return "missing_gold_section"
    added, removed = section_diff(ta, tb)
    if not added and not removed:
        return "g4_no_change"
    if not it.answer_hint:
        return "g4_no_hint"
    if len(_bare(it.answer_hint).split()) < G4_MIN_WORDS:
        return "g4_hint_too_short"
    if in_text(it.answer_hint, ta) == in_text(it.answer_hint, tb):
        return "g4_hint_not_a_change"
    if not any(_norm(it.answer_hint) == _norm(x) for x in added + removed):
        return "g4_hint_not_in_diff"
    names = defaultdict(int)
    for L in latest.values():
        names[g4_name(L)] += 1
    if any(names[d] != 1 for d in it.drugs):
        return "ambiguous_drug"
    if a["version"] not in it.question or b["version"] not in it.question:
        return "g4_versions_not_in_question"
    return ""


def _first(text):
    ss = sentences(text)
    return ss[0] if ss else (clean(text)[:300] or None)


def _hint(text, term):
    for s in sentences(text):
        if term.lower() in s.lower():
            return s
    return _first(text)


DOSE_RE = re.compile(r"\b\d+(\.\d+)?\s*(mg|mcg|g|mL|units?|mg/kg|mg/m2)\b", re.I)


def validate(items: list[GoldItem], db: str) -> tuple[list[GoldItem], dict]:
    """Automatic checks that each gold section actually supports the question. Failing items are dropped.

    - every gold (set_id, section[, version]) exists and is non-empty
    - G1/G2: the drug name is unambiguous (one label among the latest versions), the
      answer_hint sentence (if any) occurs in the gold section, and the asked-about term occurs there
    - G2 without a hint: the dosage section contains a dose amount (or a table, for table questions)
    - G3: every gold section contains the compared term
    - G4: two gold entries, same set_id + section, consecutive stored versions; the section text
      really changed (substantive sentence added/removed); the hint sentence is in exactly one
      version; the drug name is unambiguous; both version numbers appear in the question
    - G5: fake drugs appear nowhere in the corpus; "boxed warning" items have no boxed warning
      on any label with that drug name
    """
    by_set, secs, tables = load(db)
    latest = {s: v[-1] for s, v in by_set.items()}
    name_count = defaultdict(int)
    for L in latest.values():
        name_count[drug_name(L)] += 1
    corpus_names = " ".join(f"{L['brand']} {L['generic']}".lower() for v in by_set.values() for L in v)
    corpus_text = " ".join(t for d in secs.values() for t in d.values()).lower()
    kept, dropped = [], defaultdict(int)

    def text_of(gd):
        if gd.get("version"):
            return clean(secs.get((gd["set_id"], gd["version"]), {}).get(gd["section"], ""))
        L = latest.get(gd["set_id"])
        return clean(secs.get((gd["set_id"], L["version"]), {}).get(gd["section"], "")) if L else ""

    for it in items:
        ok, why = True, ""
        texts = [text_of(gd) for gd in it.gold]
        if it.answerable and (not texts or not all(texts)):
            ok, why = False, "missing_gold_section"
        elif it.category in ("G1", "G2"):
            low = texts[0].lower()
            m = re.search(r"(?:interaction with|warn about) ([a-z\-]+)\?$", it.question)
            if any(name_count[d] != 1 for d in it.drugs):
                ok, why = False, "ambiguous_drug"
            elif it.answer_hint and it.answer_hint.lower() not in low:
                ok, why = False, "hint_not_in_section"
            elif m and m.group(1) not in low:
                ok, why = False, "term_not_in_section"
            elif it.category == "G2" and "dosing table" in it.question:
                gd = it.gold[0]
                if not tables.get(f"{gd['set_id']}:{latest[gd['set_id']]['version']}:{gd['section']}"):
                    ok, why = False, "no_table"
            elif it.category == "G2" and not it.answer_hint and not DOSE_RE.search(texts[0]):
                ok, why = False, "no_dose_amount"
            elif it.category == "G2" and it.answer_hint and "adjusted" in it.question:
                kw = "renal" if "renal" in it.question else "hepatic"
                if kw not in it.answer_hint.lower():
                    ok, why = False, "hint_off_topic"
        elif it.category == "G3":
            m = re.search(r"mention ([a-z\-]+) in their", it.question)
            if m and not all(m.group(1) in t.lower() for t in texts):
                ok, why = False, "term_not_in_all_sections"
        elif it.category == "G4":
            why = _validate_g4(it, by_set, secs, latest)
            ok = not why
        elif it.category == "G5":
            fake = next((f for f in FAKE_DRUGS if f in it.question), None)
            if fake and (fake.lower() in corpus_names or fake.lower() in corpus_text):
                ok, why = False, "fake_drug_exists"
            elif "boxed warning" in it.question and it.drugs:
                # Match the name as a whole word in brand OR generic of every stored version, not just
                # exact generic equality: "naproxen" must also catch "naproxen sodium", combo products
                # and labels where it is the brand. Any such label with a boxed warning makes the
                # question answerable, so drop it.
                pat = re.compile(r"\b" + re.escape(it.drugs[0].lower()) + r"\b")
                if any(pat.search(f"{L['brand'] or ''} {L['generic'] or ''}".lower())
                       and clean(secs.get((s, L["version"]), {}).get(BOXED, ""))
                       for s, v in by_set.items() for L in v):
                    ok, why = False, "has_boxed_warning"
        if ok:
            kept.append(it)
        else:
            dropped[why] += 1
    return kept, dict(dropped)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/labellens.db")
    ap.add_argument("--out", default="evals/golden.jsonl")
    ap.add_argument("--total", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only", choices=CATEGORIES, help="regenerate one category; keep every other item in --out")
    ap.add_argument("--count", type=int, help="with --only: number of items for that category (default total/5)")
    a = ap.parse_args(argv)
    if a.only:
        return _main_only(a)
    # Over-generate, validate, then trim each category back to total/5.
    per = max(1, a.total // 5)
    items, dropped = validate(generate(a.db, a.total * 3, a.seed), a.db)
    counts = defaultdict(int)
    trimmed = []
    for it in items:
        if counts[it.category] < per:
            counts[it.category] += 1
            trimmed.append(it)
    items = trimmed
    print(f"validation dropped {sum(dropped.values())}: {dropped}")
    if Path(a.out).exists():
        hand = [i for i in load_golden(a.out) if i.source == "hand" or i.reviewed]
        ids = {i.id for i in hand}
        items = hand + [i for i in items if i.id not in ids and i.question not in {h.question for h in hand}]
    save_golden(items, a.out)
    counts = {c: sum(i.category == c for i in items) for c in ("G1", "G2", "G3", "G4", "G5")}
    print(f"wrote {len(items)} items to {a.out}: {counts}")



def _main_only(a):
    n = a.count or max(1, a.total // 5)
    items, dropped = validate(generate(a.db, n * 5 * 3, a.seed), a.db)
    fresh = [i for i in items if i.category == a.only][:n]
    keep = load_golden(a.out) if Path(a.out).exists() else []
    hand = [i for i in keep if i.category == a.only and (i.source == "hand" or i.reviewed)]
    others = [i for i in keep if i.category != a.only]
    qs = {h.question for h in hand}
    merged = others + hand + [i for i in fresh if i.question not in qs][: max(0, n - len(hand))]
    merged.sort(key=lambda i: CATEGORIES.index(i.category))
    save_golden(merged, a.out)
    print(f"validation dropped {sum(dropped.values())}: {dropped}")
    counts = {c: sum(i.category == c for i in merged) for c in CATEGORIES}
    print(f"wrote {len(merged)} items to {a.out}: {counts}")


if __name__ == "__main__":
    main()
