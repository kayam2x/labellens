"""Adversarial cases for the lexical verifier (spec: docs/spec-verifier-adversarial.md, issue #2).

Each case is (claim, source passage, should the claim be supported). Known bugs are strict
xfails: when the T3 rule layer fixes one, the unexpected pass fails the run and the marker
has to come off.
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
    bug("Warfarin may be used in pregnancy.",
        "Warfarin is contraindicated in pregnancy.", False, why="neg-contraindicated"),
    bug("Metformin should be used in patients with severe renal impairment.",
        "Metformin should not be used in patients with severe renal impairment.", False, why="neg-not"),
    bug("Dose adjustment is required for renal impairment.",
        "No dose adjustment is required for renal impairment.", False, why="neg-no"),
    bug("Fluconazole can be taken with simvastatin.",
        "Avoid concomitant use of fluconazole with simvastatin.", False, why="neg-avoid"),
    # units
    bug("The dose is 5 mg daily.", "The dose is 5 mcg daily.", False, why="unit-mg-vs-mcg"),
    bug("The dose is 5 mg daily.",
        "Doses of 50 mg daily and 5 mcg were studied.", False, why="unit-number-from-other-unit"),
    bug("The maximum dose is 2 g per day.",
        "Do not exceed 2000 mg per day.", True, why="unit-g-equals-mg"),
    # direction
    bug("Fluconazole decreases warfarin exposure.",
        "Fluconazole inhibits CYP2C9 and may increase warfarin exposure.", False, why="direction-decrease-vs-increase"),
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
]


@pytest.mark.parametrize("claim,source,expected", CASES)
def test_verifier_adversarial(claim, source, expected):
    assert supported(claim, source) is expected
