# Spec: drug-name normalization before retrieval (issue #3)

Scope: `src/labellens/retrieve/normalize.py` (new), `src/labellens/retrieve/drug_aliases.py` (new),
`parse_query` and the read-only label DB lookup in `src/labellens/retrieve/query.py`, and the brand check in
`src/labellens/answer/scope.py`.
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
- Alias tables (`drug_aliases.py`, curated, extensible), used only when the ingredient is in the corpus
  and the alias is not already a corpus name:
  - `BRAND_ALIASES`: out-of-corpus US brand -> ingredient (Glucophage -> metformin, Toprol-XL ->
    metoprolol). Kind `brand_alias`: a product name, so it merges like a brand.
  - `SYNONYMS`: abbreviations and INN spellings of the ingredient itself (HCTZ, vitamin K, paracetamol).
    Kind `alias`: reads like the ingredient.
  - `DISTINCT_PRODUCT_BRANDS`: never aliased. A brand is left out when the same ingredient is sold as
    another product with a different indication, route or non-interchangeable strength (Viagra vs Revatio,
    Zometa vs Reclast, Proscar vs Propecia, Exjade vs Jadenu, Provera vs Depo-Provera, Lysteda vs
    Cyklokapron, Medrol vs Solu-Medrol, Advil/Motrin, EpiPen, ...): mapping it to the ingredient would
    answer one product's question from the other product's label. The scope gate refuses these names
    (see Known limits).
  - No alias may be a lone salt, ion or common word: those surfaces are never matched (a test checks).
- Never a standalone drug: names with no 3-letter word (`30`, `0.004%`), and common words that are also
  label names (air, oxygen, nitrogen, dextrose, sodium, potassium, calcium, anticoagulant, animal, ...).
  "Nitrous oxide" and "sodium chloride" as whole phrases still count.

## Matching a query
Whole-word matches, longest first, no overlaps, returned in query order. Each mention has a filter key:
- ingredient or alias -> the canonical ingredient (`metformin`): all labels of that ingredient.
- brand -> the brand name (`lopressor`, `zituvimet`): only that brand's label, as before. A combination
  brand carries all its ingredients.
Merge rule: a brand or brand-alias mention is dropped when ingredient or synonym mentions in the same
query name all of its ingredients ("Lopressor and metoprolol" -> `metoprolol`; "Entresto, sacubitril and
valsartan" -> `sacubitril`, `valsartan`, the same as "sacubitril and valsartan" alone). Two brands of one
ingredient stay two drugs, whether in the corpus or aliased ("Orfadin vs Nityr"; "Lopressor vs Toprol-XL"
-> `lopressor`, `metoprolol`), and a combination stays when only some of its ingredients are named
("Zituvimet vs metformin", "Entresto and valsartan").

`ParsedQuery.drugs` is the list of filter keys (lowercase); new fields `mentions` and `ingredients`.
Routing, drug boost and fan-out read `drugs` exactly as before.

## Known limits
- Scope gate (answer/scope.py): a `DISTINCT_PRODUCT_BRANDS` word is refused in any case ("what is the max
  viagra dose", "zometa", "exjade", "provera") unless it is a corpus label name (brand/generic columns;
  general label vocabulary does not count) or a whole word of the retrieved text. Whole words only, and a
  hyphen-joined name is one word: "Depo-Provera" in a reference list does not count as "provera", and
  "specialist" does not count as "cialis". A `BRAND_ALIASES` brand ("glucophage", "Lipitor", "Toprol-XL")
  passes when every word of its ingredient is in the retrieved text; without that it is checked like any
  other word (capitalized or in a "dose of X" slot it is refused). Residual gap: a retrieved label that
  names a distinct-product brand as a whole word in passing (an interaction warning such as "do not use
  with VIAGRA"; on the real corpus an erythromycin label does) lets the question through. The gate's
  older capitalized-word and "dose of X" checks still compare by substring (unchanged here).
- Salt and release forms are merged into the ingredient: the salt the user typed is dropped. "metoprolol
  succinate vs metoprolol tartrate" -> `metoprolol` (succinate ER and tartrate IR labels together), and
  "betamethasone dipropionate vs betamethasone valerate" -> `betamethasone` (one drug, so no fan-out).
  Also prochlorperazine edisylate/maleate, estradiol valerate, methylprednisolone acetate.
- `build_mask` still matches by substring in both directions (core.py, not changed here).
- Single-word gases (Air, Oxygen, Nitrogen) lose the drug boost when named alone.
- Retrieval eval numbers will move; a tune-split replay is needed before a PR. No eval was run here.
