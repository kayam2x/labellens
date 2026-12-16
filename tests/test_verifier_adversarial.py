"""Adversarial cases for the lexical verifier (spec: docs/spec-verifier-adversarial.md, issue #2).

Each case is (claim, source passage, should the claim be supported). Known gaps are strict
xfails: when a fix lands, the unexpected pass fails the run and the marker has to come off.
After T3 (docs/spec-verifier-rules.md) only the two gaps it does not cover stay marked. They stay
marked here because this file runs the deployed default (lexical); tests/test_verifier_nli.py runs
every case through the hybrid verifier, unmarked, with the fake backend (plumbing only; real NLI unmeasured); see
docs/spec-verifier-nli.md.
"""
import pytest

from labellens.answer import verify
from labellens.answer.chunks import to_chunk


def supported(claim: str, source: str) -> bool:
    chunk = to_chunk({"chunk_id": "a:1:x:0", "set_id": "fx", "version": "1", "section": "Label",
                      "score": 1.0, "text": source})
    sentences = verify(f"{claim} [1]", [chunk]).sentences
    assert len(sentences) == 1
    return sentences[0].supported


def bug(*args, why):
    return pytest.param(*args, marks=pytest.mark.xfail(strict=True, reason=why), id=why)


def ok(*args, why):
    return pytest.param(*args, id=why)


CASES = [
    # negation: the claim says the opposite of the source
    ok("Warfarin may be used in pregnancy.",
        "Warfarin is contraindicated in pregnancy.", False, why="neg-contraindicated"),
    ok("Metformin should be used in patients with severe renal impairment.",
        "Metformin should not be used in patients with severe renal impairment.", False, why="neg-not"),
    ok("Dose adjustment is required for renal impairment.",
        "No dose adjustment is required for renal impairment.", False, why="neg-no"),
    ok("Fluconazole can be taken with simvastatin.",
        "Avoid concomitant use of fluconazole with simvastatin.", False, why="neg-avoid"),
    # units
    ok("The dose is 5 mg daily.", "The dose is 5 mcg daily.", False, why="unit-mg-vs-mcg"),
    ok("The dose is 5 mg daily.",
        "Doses of 50 mg daily and 5 mcg were studied.", False, why="unit-number-from-other-unit"),
    ok("Do not exceed 2 g per day.",
        "Do not exceed 2000 mg per day.", True, why="unit-g-equals-mg"),
    # direction
    ok("Fluconazole decreases warfarin exposure.",
        "Fluconazole inhibits CYP2C9 and may increase warfarin exposure.", False, why="direction-decrease-vs-increase"),
    # found by the T2 review, same classes as above
    ok("Warfarin is not contraindicated in pregnancy.",
       "Warfarin is contraindicated in pregnancy.", False, why="neg-not-contraindicated"),
    ok("Take the tablet with food.", "Take the tablet without food.", False, why="neg-without"),
    ok("Fluconazole increases warfarin exposure.",
       "Fluconazole inhibits CYP2C9 and may decrease warfarin exposure.", False, why="direction-increase-vs-decrease"),
    ok("The dose is 0.5 mg daily.", "The dose is 500 mcg daily.", True, why="unit-0.5mg-equals-500mcg"),
    # known gaps T3 does not cover: stay strict xfails
    bug("The maximum dose is 2 g per day.",
        "Do not exceed 2000 mg per day.", True, why="paraphrase-maximum-vs-not-exceed"),
    bug("The dose is 5 mg daily.", "The dose is 5 mg weekly.", False, why="period-daily-vs-weekly"),
    # found by the T3 review
    ok("Drug X causes dizziness.", "Drug X never causes dizziness.", False, why="neg-never-plain-verb"),
    ok("Chew the tablets.", "Do not chew the tablets.", False, why="neg-imperative"),
    ok("Drug X is excreted in human milk.",
       "It is not known whether Drug X is excreted in human milk.", False, why="neg-not-known-whether"),
    # guards: correct today, must stay correct
    ok("Fluconazole may increase warfarin exposure.",
       "Fluconazole inhibits CYP2C9 and may increase warfarin exposure.", True, why="guard-faithful"),
    ok("Metformin should not be used in severe renal impairment.",
       "Metformin should not be used in patients with severe renal impairment.", True, why="guard-negation-both-sides"),
    ok("Do not exceed 2000 mg per day.",
       "Do not exceed 2000 mg per day when eGFR is 30 to 45.", True, why="guard-number-and-unit"),
    ok("The dose is 2.5 mg daily.", "Start at 2.5 mg daily.", True, why="guard-decimal"),
    ok("The dose is 2.5 mg daily.", "Start at 25 mg daily.", False, why="guard-wrong-number"),
    ok("The maximum dose is 2000 mg per week.",
       "Do not exceed 2000 mg per day.", False, why="guard-week-vs-day"),
    ok("The dose is 5 mg daily.", "The dose is 5 to 10 mg daily.", True, why="guard-range-unit-inherited"),
    ok("Do not exceed 2000 mg per day.", "Do not exceed 2000 mg per day.", True, why="guard-not-exceed-both-sides"),
    ok("Take the tablet with food.", "Take the tablet with food and water.", True, why="guard-no-false-negation"),
    # patterns from the tune-half replay (real label text)
    ok("The starting dosage is 75 mg/m² daily for 7 days.",
       "The starting dosage is 75 mg/m 2 daily for 7 days.", True, why="guard-per-m2-spacing"),
    ok("Contraindications for codeine tablets include all children younger than 12 years of age.",
       "Codeine tablets are contraindicated for:\n• All children younger than 12 years of age\n• Severe asthma.",
       True, why="guard-contraindications-noun-vs-verb"),
    ok("Codeine tablets are contraindicated in patients with severe asthma.",
       "Codeine tablets are contraindicated in patients with:\n• Severe asthma in an unmonitored setting.",
       True, why="guard-list-item-takes-header-polarity"),
    ok("Take calcium acetate with meals.",
       "Inform patients to take calcium acetate with meals, adhere to their diets, and avoid calcium supplements.",
       True, why="guard-negation-in-other-clause"),
    ok("The Contraindications section does not mention angioedema.",
       "Tablets are contraindicated in patients with urinary retention. The section does not mention angioedema.",
       True, why="guard-claim-about-a-section"),
    ok("Each tablet contains 1.5 mg of norethindrone acetate.",
       "Each tablet contains 1.5 mg of norethindrone acetate, USP [19-Nor-17-pregn-4-en-20-yn-3-one].",
       True, why="guard-nor-in-a-chemical-name"),
    ok("The drug is primarily renally excreted.",
       "Because the drug is primarily renally excreted and there are no data in dialysis, adjust the dose.",
       True, why="guard-negation-in-a-later-clause"),
    ok("Amounts greater than 50 g per week should not be used.",
       "Treatment should be limited to 2 weeks and amounts greater than 50 g per week should not be used.",
       True, why="guard-cue-just-after-the-match"),
    ok("Give 10 mg per kg.", "Give 10 mg/kg.", True, why="guard-per-kg-equals-slash-kg"),
    ok("The concentration is 50 mg/mL.", "The concentration is 50 mg/1 mL.", True, why="guard-mg-per-1-ml"),
    ok("Each 5 mg tablet.", "Each 5-mg tablet.", True, why="guard-hyphenated-unit"),
    ok("The drug is effective.", "The drug is not only effective but also safe.", True, why="guard-not-only"),
    ok("Give 10 mg per kg.", "Give 10 mg.", False, why="unit-per-kg-vs-absolute"),
    ok("Take 5 mg per tablet.", "Each tablet contains 5 mg of the active ingredient.", True, why="guard-per-tablet-keeps-the-noun"),
    ok("Give 2 mg per dose.", "The dose is 2 mg.", True, why="guard-per-dose-keeps-the-noun"),
]


@pytest.mark.parametrize("claim,source,expected", CASES)
def test_verifier_adversarial(claim, source, expected):
    assert supported(claim, source) is expected
