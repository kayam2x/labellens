# Spec: adversarial verifier tests (T2, issue #2)

Goal: pin down what the lexical verifier (`labellens.answer.verify`, default threshold 0.6)
gets wrong today, so the rule layer in T3 has a target and cannot regress silently.

## Why it fails
`lexical_score` is content-word overlap plus a number-presence check. It drops stop words
("not", "no", "may"), never looks at units, and never looks at direction words, so a claim
that contradicts its source scores 1.0.

## Test file
`tests/test_verifier_adversarial.py`. Each case is one claim, one source passage, and the
expected `supported` value, run through the public `verify()` with default settings.

| Group | Case | Expected | Today |
|-------|------|----------|-------|
| negation | "may be used in pregnancy" vs "contraindicated in pregnancy" | unsupported | supported (bug) |
| negation | "should be used in severe renal impairment" vs "should not be used ..." | unsupported | supported (bug) |
| negation | "dose adjustment is required" vs "No dose adjustment is required" | unsupported | supported (bug) |
| negation | "can be taken with simvastatin" vs "Avoid concomitant use ..." | unsupported | supported (bug) |
| units | "5 mg daily" vs "5 mcg daily" | unsupported | supported (bug) |
| units | "5 mg" vs source "50 mg ... and 5 mcg" (number matches a different unit) | unsupported | supported (bug) |
| units | "2 g per day" vs "2000 mg per day" | supported (same amount) | unsupported (bug) |
| direction | "decreases warfarin exposure" vs "may increase warfarin exposure" | unsupported | supported (bug) |

Guards (pass today, must keep passing): faithful paraphrase, matching negation on both
sides, matching number and unit, matching decimal, wrong number, wrong period (week vs day).

## Mechanics
Bug cases use `pytest.mark.xfail(strict=True)`. When T3 fixes one, strict xfail turns the
unexpected pass into a failure, which forces T3 to remove the marker. No src/ changes here.
Direction is not in issue #2's title; if T3 leaves it out, its xfail simply stays.
