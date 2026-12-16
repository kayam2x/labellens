# Spec: drug-name normalization before retrieval (issue #3)

Scope: `src/labellens/retrieve/normalize.py` (new) and `parse_query` in `src/labellens/retrieve/query.py`.
`core.py` is not edited (web/lib/arch.ts pins two of its line numbers). Offline and deterministic: no
network, no model, same input gives the same output.

## Problem (seen on the real corpus before this change)
The old dictionary was every label name plus its first word (4+ letters). On real queries:
- `"within 30 days"` -> drug `30` (from the brand "Hailey 1.5/30", split on `/`).
- `"sodium"`, `"potassium"`, `"calcium"` -> Sodium Fluoride, Potassium Chloride, Calcium Acetate
  (first words of salt names), so "atorvastatin calcium with warfarin sodium" named 3 drugs.
- `"Which anticoagulant ..."` -> the ACD-A blood bag label; `"air embolism"` -> the medical gas Air.
- `"Lopressor and metoprolol tartrate"` -> 2 drugs (same ingredient), which triggers cross-drug fan-out.
- Brands not in the corpus ("Glucophage") and abbreviations ("HCTZ") found nothing.

## Canonical ingredient
`canonical_ingredient(name)`: lowercase; numbers and strengths dropped; trailing dosage-form words
dropped (injection, tablets, solution, ophthalmic, oral, topical, usp, er, xl, extended-release, kit, ...);
then trailing salt / hydrate words dropped (hydrochloride, hcl, sodium, calcium, tartrate, monohydrate,
...) unless what is left is only ion or salt words. So:
- "Metformin Hydrochloride" -> `metformin`; "DEXAMETHASONE SODIUM PHOSPHATE" -> `dexamethasone`;
  "METOPROLOL SUCCINATE ER TABLETS" -> `metoprolol`.
- "SODIUM CHLORIDE", "POTASSIUM CHLORIDE", "CALCIUM ACETATE", "LITHIUM CARBONATE" stay whole: the salt is
  the ingredient.
- The result is a slice of the lowercased input (a prefix for every corpus name), so it is a valid substring filter on the label
  names chunks carry (`build_mask` is unchanged).

## The dictionary (built per index, cached)
Source: `labels(set_id, brand, generic)` from the index's DB (read-only), limited to the set_ids in the
index. Fallback when no DB is found: each chunk name is treated as a generic name (no brand links).
- Generic: split into ingredients at `,` `;` `/` `and` `in` `with`. Each part and its canonical form map to
  the ingredient. A multi-ingredient generic is not a name of its own: "lisinopril and
  hydrochlorothiazide" in a question reads as two ingredients, so cross-drug fan-out still sees two drugs.
- Brand: if its parts normalize to the label's ingredients it is a generic-style name and maps like one.
  Otherwise it is a brand: the brand name (and its canonical form, and its first word when that is 5+
  letters, unambiguous and not a stop word) map to the brand, which carries the label's ingredients.
- Alias table (`drug_aliases.py`, curated, extensible): US brand names and abbreviations -> ingredient
  (Glucophage -> metformin, HCTZ -> hydrochlorothiazide, vitamin K -> phytonadione). An alias is used only
  when its ingredient is in the corpus and the alias is not already a corpus name.
- Never a standalone drug: names with no 3-letter word (`30`, `0.004%`), and common words that are also
  label names (air, oxygen, nitrogen, dextrose, sodium, potassium, calcium, anticoagulant, animal, ...).
  "Nitrous oxide" and "sodium chloride" as whole phrases still count.

## Matching a query
Whole-word matches, longest first, no overlaps, returned in query order. Each mention has a filter key:
- ingredient or alias -> the canonical ingredient (`metformin`): all labels of that ingredient.
- brand -> the brand name (`lopressor`, `zituvimet`): only that brand's label, as before. A combination
  brand carries all its ingredients.
Merge rule: a brand mention is dropped when an ingredient mention in the same query has the same
ingredient set ("Lopressor and metoprolol" -> `metoprolol`). Two brands of one ingredient stay two drugs
("Orfadin vs Nityr"), and a combination never merges with a single ingredient ("Zituvimet vs metformin").

`ParsedQuery.drugs` is the list of filter keys (lowercase); new fields `mentions` and `ingredients`.
Routing, drug boost and fan-out read `drugs` exactly as before.

## Known limits
- The scope gate (answer/scope.py) is unchanged: a question naming only an alias ("Glucophage") is still
  refused there when no retrieved text contains the word. Retrieval now finds the metformin labels.
- `build_mask` still matches by substring in both directions (core.py, not changed here).
- Single-word gases (Air, Oxygen, Nitrogen) lose the drug boost when named alone.
- Retrieval eval numbers will move; a tune-split replay is needed before a PR. No eval was run here.
