# Spec: verifier Stage 2, NLI entailment (issue #2)

Target: the two strict xfails Stage 1 (docs/spec-verifier-rules.md) leaves open,
`paraphrase-maximum-vs-not-exceed` and `period-daily-vs-weekly`, plus contradictions with no negation cue
that Stage 1 passes. Code: `src/labellens/answer/nli.py`; `get_scorer()` in `verify.py` dispatches to it.
`verify()` is unchanged (and stays on line 418, which `web/lib/arch.ts` pins).

## Deployed defaults are not touched
`LABELLENS_VERIFIER` stays `lexical` and `LABELLENS_SUPPORT_THRESHOLD` stays 0.6. The hybrid is opt-in
(`LABELLENS_VERIFIER=hybrid`) until it has been tuned on the tune split. Under the default, the two xfails
in `tests/test_verifier_adversarial.py` remain strict xfails; `tests/test_verifier_nli.py` runs the same
cases through the hybrid unmarked, with the fake backend (plumbing only; real NLI unmeasured).

## Flow
Stage 1 (`lexical_score`) runs on every (sentence, cited chunk). Stage 2 runs only where Stage 1 leaves
the question open:

| Stage 1 score | Stage 2 | Final score |
|---|---|---|
| 0.0 (rule veto, or no shared words) | not run | 0.0 |
| gap statement ("not mentioned in the sources") | not run | lexical |
| below `floor` | not run | lexical |
| `floor` to threshold (ambiguous) | entailment: rescued | t + (1 - t) * p(entailment) |
| | contradiction | 0.0 |
| | neutral | lexical (stays below t) |
| threshold or more (passed) | contradiction: vetoed | 0.0 |
| | entailment or neutral | lexical |

So `score >= threshold` still means supported. In the pass band Stage 2 can only veto: a small NLI model
that answers "neutral" for a long label chunk does not remove sentences Stage 1 already accepts.

Premises: the model never reads a whole long chunk. Each claim is paired with its `max_premises` (3)
best-overlapping evidence sentences (a list item is read with the header above it, a bare header is
skipped), plus the whole chunk when it is at most `max_chars` (1200) characters. Entailment by any premise
wins over contradiction by another (a label can forbid X for one group and allow it for another);
otherwise a contradiction at `contra_min` or more vetoes; otherwise neutral.

## Backends (`NLIBackend.predict(pairs) -> list[NLIProbs]`, pairs are (premise, hypothesis))
- `CrossEncoderNLI`: local sentence-transformers cross-encoder, default
  `cross-encoder/nli-deberta-v3-xsmall`. Nothing is imported or loaded until the first `predict`. Label
  order is read from the model's `id2label` (a non-NLI model is an error). Device defaults to `cpu`;
  `mps`, `cuda` or `auto` can be set. On MPS, `PYTORCH_ENABLE_MPS_FALLBACK=1` is set, and a runtime error
  on a GPU device reloads the model on CPU once. A model that cannot load raises: no silent stand-in.
- `FakeNLI`: deterministic heuristics for `LABELLENS_MODELS=fake` (tests, offline dev), never for evals.
  Contradiction: a Stage 1 rule disagrees, or the claim uses a term of a contrast set (daily/weekly,
  once/twice/three times, adults/pediatric, mild/moderate/severe, routes, continue/discontinue,
  safe/unsafe, recommended/inadvisable) the premise lacks while the premise has another. Entailment:
  every claim quantity present and at least 75% of claim content words present, after dose-limit
  paraphrases ("maximum dose is", "do not exceed", "no more than", "up to") fold into one word. Else
  neutral. Tests passing with it prove the plumbing, not real-model accuracy.

`LABELLENS_VERIFIER=nli` (NLI only, threshold 0.5) now uses the same backend and premises, loaded lazily.
An unknown `LABELLENS_VERIFIER` value is an error instead of silently meaning lexical; an empty or blank one
means lexical. `get_scorer()` builds one hybrid/nli scorer per configuration and reuses it, and `Answerer`
resolves its scorer once at construction, so the model loads once per process, not once per request.

## Configuration (all untuned starting points)
| Env | Default | Meaning |
|---|---|---|
| `LABELLENS_NLI_MODEL` | `cross-encoder/nli-deberta-v3-xsmall` | HF id or path; `fake` forces FakeNLI |
| `LABELLENS_NLI_DEVICE` | `cpu` | `cpu`, `mps`, `cuda`, `auto` |
| `LABELLENS_NLI_FLOOR` | 0.3 | below this Stage 1 overlap, no model call |
| `LABELLENS_NLI_ENTAIL` | 0.5 | p(entailment) to rescue an ambiguous sentence |
| `LABELLENS_NLI_CONTRA` | 0.5 | p(contradiction) to veto a passed sentence |
| `LABELLENS_NLI_PREMISES` | 3 | evidence sentences per claim |
| `LABELLENS_NLI_MAX_CHARS` | 1200 | chunks this short are also sent whole |
| `LABELLENS_NLI_BATCH`, `LABELLENS_NLI_MAX_LENGTH` | 16, 512 | model batch size and token limit |

Note: `paraphrase-maximum-vs-not-exceed` scores 0.33 in Stage 1, just above the 0.3 floor. A higher
floor drops it back to a lexical reject.

## Tuning (Eval Runner, not done here)
Tune floor, entail_min and contra_min on the tune split only: the tune half that `split()` in
`evals/tune.py` takes of `evals/answers_raw.jsonl` (n=50 of 100 rows) and of `evals/answers_raw_full.jsonl`
(n=180 of 360 rows). One model job at a time under `taskpolicy -b`. Report the answer-rate change
on answerable questions and the G5 refusal rate with n. Only after that, decide whether `hybrid` becomes the
default. `evals/tune.py collect` stores per-sentence scores at threshold 0.0; hybrid scores keep the
"score >= threshold" meaning, but the rescue lift depends on the threshold, so replay at a different
threshold needs a re-score, not a re-filter.

## Known limits
- The real model has not been run in this branch (not cached locally; no download was made). Its
  accuracy on label text, latency and memory are unmeasured.
- Rescue only happens in the floor-to-threshold band: a correct paraphrase with less than 30% word overlap
  is still rejected without a model call.
- The fake's contrast sets are a short fixed list; they say nothing about what the real model catches.
