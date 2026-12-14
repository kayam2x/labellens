# Spec: verifier rule layer, negation, units, direction (T3, issue #2)

Target: the strict xfails in `tests/test_verifier_adversarial.py`. Scope is `lexical_score` in
`src/labellens/answer/verify.py`. The default threshold stays 0.6, `verify()`'s signature and the NLI
scorer are unchanged. Deployed defaults are not touched.

## Rules (applied in this order, each can force the score to 0.0)

### R1 Quantities
A quantity is a number followed by a known unit, optionally with a denominator (`mg/kg`, `mL/min`).
`2,000` is read as 2000. In a range ("5 to 10 mg", "5-10 mg", "5 or 10 mg") a number without a unit takes the
unit of the next number.
- Units in one physical dimension are converted to a base unit and compared with a relative tolerance of 1e-6:
  - mass: kg, g, mg, mcg (also ug, µg, μg), ng, and the spelled-out words (gram, milligram, microgram, ...)
  - volume: L, dL, mL, µL (also uL, μL), and the spelled-out words (liter, litre, milliliter, ...)
  - other units (iu, unit, meq, mmol, mmhg, %, percent) form their own dimension, factor 1
- A claim quantity is supported only if the evidence has a quantity in the same dimension and the same base
  value (6 significant digits), and the same denominator. A /day denominator is dropped ("14 mg once daily" =
  "14 mg/day"); "m²", "m2" and "m 2" are the same. So 2 g = 2000 mg passes; 5 mg vs 5 mcg, 5 mg vs 5 mL, 5 mg vs 50 mg all fail.
- Leniency, one case: if the evidence has the same number with no unit at all, and that number never appears
  with a different unit, it counts as a match.
- A claim number with no unit keeps today's rule: the digits must appear somewhere in the evidence.
- For word overlap, each quantity becomes one canonical token (dimension plus base value), so "2 g" and
  "2000 mg" are the same word.

### R2 Negation
Cue words: not, no, never, without, avoid(s/ed/ing), cannot, neither, none, nothing, prohibited, and any
"...n't". ("nor" is not a cue: it appears in chemical names such as 19-nor-...). The contraindicat* family
(contraindicated, contraindication(s)) is one more cue that cancels a plain cue, so "not contraindicated"
reads as permission. Presence, not a count: tables repeat words ("None None").
These phrases are not negation and are removed first: "not exceed", "not to exceed", "no more than",
"not more than", "with or without", "whether or not", "or not".
- The claim's polarity is compared with the evidence's, read only near the words the two share (4 tokens
  before, 3 after, so "Avoid concomitant use of X" and "should not be used" are inside, a "there are no ..."
  in a later clause is not).
- Candidates are each evidence sentence and each clause of it (split at , and ;), scored by shared content
  words; the best ones (ties included) are checked and the claim passes if any agrees. A list item also
  reads the header sentence above it ("... are contraindicated for:" then bullets).
- Skipped (nothing to contradict): a claim with no cue and no assertion word (no modal, copula or
  imperative: a fragment such as "Hypersensitivity to X"); a gap statement ("not mentioned in the sources");
  a claim about the label itself (contains section, heading, or mention*).
- If no evidence sentence overlaps the claim at all, R2 and R3 are skipped.

### R3 Direction
Up words: increas*, elevat*, rais*, higher, greater, enhanc*, potentiat*, prolong*, rise/rose/risen.
Down words: decreas*, reduc*, lower, diminish*, declin*, shorten*.
Same candidates and reading window as R2. If the claim has up words only and the evidence has down words
only (or the reverse): 0.0. Evidence with both kinds never conflicts.

### R4 Overlap
Unchanged: content-word overlap fraction, using the canonical quantity tokens from R1.

## Test changes
`tests/test_verifier_adversarial.py` changes in the same branch, each with its reason:
1. All 8 strict xfails lose their marker when the rule that fixes them lands.
2. `unit-g-equals-mg` used "The maximum dose is 2 g per day." vs "Do not exceed 2000 mg per day.". Even with units
   normalized, "maximum dose" vs "do not exceed" is a wording gap, not a unit gap (overlap 2 of 4 = 0.5 < 0.6),
   and it is outside this spec. The case now tests units only ("Do not exceed 2 g per day." vs "Do not exceed
   2000 mg per day."). The original wording stays as a new strict xfail, `paraphrase-maximum-vs-not-exceed`,
   owned by the NLI scorer, not by T3.
3. New cases from the T2 review (all but the last flip with this branch):
   `neg-not-contraindicated`, `neg-without`, `direction-increase-vs-decrease`, `unit-0.5mg-vs-500mcg`
   (supported, same amount). The last, `period-daily-vs-weekly`, is a new strict xfail: time periods are not
   handled by any rule here.
4. New guards: range unit inheritance, "not exceed" on both sides, "Take with food" vs "with food and water",
   and the real-label patterns the tune-half replay turned up (each was a false reject before the rule above
   that fixes it): mg/m² spacing, "Contraindications for X include ..." vs "X are contraindicated for:" plus
   bullets, a bullet claim under a contraindicated header, an "avoid" in another clause, a claim about a
   section, "nor" in a chemical name, "no data" in a later clause, a cue just after the match.

## Known limits
- The rules compare against the best-overlapping evidence only; a contradiction hidden in a sentence that
  shares few words with the claim is not seen.
- Polarity uses a small cue list; "unlikely", "inadvisable", "discontinue" and similar are not cues.
- Periods (daily vs weekly) and paraphrase gaps ("maximum dose" vs "do not exceed") are not handled; both
  stay as strict xfails.

## Acceptance
- pytest and vitest green; the 6 original guards and the new guards pass.
- Replay on the TUNE half only (answers_raw.jsonl, n=50; and answers_raw_full.jsonl with --full, n=180): the old
  verifier run through the replay harness must reproduce the stored scores exactly (harness check). Then, at
  the deployed settings (threshold 0.6, max_drop_rate 0.5), the new verifier's refusal rate on unanswerable
  questions (G5) does not drop, and the change in answer rate on answerable questions is reported with n.
  The test half is never read. The replay script is scratch (not in the repo); its numbers are logged in
  BOARD.md and are not a result file.
