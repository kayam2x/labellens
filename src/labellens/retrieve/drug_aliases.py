"""Curated drug-name aliases: US brand names, abbreviations and international spellings -> ingredient.

Three tables:
  * BRAND_ALIASES: a brand -> its ingredient. Only for brands whose ingredient is not also sold as a
    different product. A brand names one product; mapping it to the ingredient retrieves every label of
    that ingredient, so a brand is only listed when those labels describe the same kind of product.
  * SYNONYMS: other names for the ingredient itself (abbreviations, INN / British spellings). They name
    no product, so they read like the ingredient name.
  * DISTINCT_PRODUCT_BRANDS: brands deliberately NOT aliased, because the same ingredient is sold as
    another product with a different indication, route or (non-interchangeable) strength: Viagra
    (sildenafil for ED) vs Revatio (sildenafil for PAH), Zometa vs Reclast, Proscar vs Propecia, ...
    An alias here would answer a Viagra question from the Revatio label. The scope gate still uses
    these names: a question naming one is refused unless the brand is a corpus label name or the
    retrieved text names it (answer/scope.py).

How to extend: add `"name": "ingredient"`, both lowercase, to the right table. The ingredient must be
the canonical form (`canonical_ingredient(x) == x`, so "metformin", not "metformin hydrochloride"); a test
checks this. Before adding a brand, check that no other product of the same ingredient differs in
indication, route or strength; if one does, the brand goes in DISTINCT_PRODUCT_BRANDS. An alias must not
be a lone salt, ion or common word (normalize.NON_DRUG_WORDS): such a surface is never matched, so the
entry would be dead (a test checks this).

An alias is only used when its ingredient is a name in the indexed corpus, and a corpus brand or generic
name always wins over an alias with the same spelling, so entries for drugs that are not in the corpus
are harmless. Combination products are left out on purpose: one alias maps to one ingredient. Brands
that are already in the corpus (Farxiga, Entresto, Lopressor, ...) need no entry here.
"""
from __future__ import annotations

BRAND_ALIASES: dict[str, str] = {
    # --- diabetes ---
    "glucophage": "metformin", "glucotrol": "glipizide", "amaryl": "glimepiride", "actos": "pioglitazone",
    "januvia": "sitagliptin",
    # --- lipids ---
    "lipitor": "atorvastatin", "zocor": "simvastatin", "crestor": "rosuvastatin", "pravachol": "pravastatin",
    "mevacor": "lovastatin", "lescol": "fluvastatin", "zetia": "ezetimibe",
    "lovaza": "omega-3-acid ethyl esters", "vascepa": "icosapent ethyl", "welchol": "colesevelam",
    # --- cardiovascular ---
    "norvasc": "amlodipine", "zestril": "lisinopril", "prinivil": "lisinopril", "lotensin": "benazepril",
    "altace": "ramipril", "mavik": "trandolapril", "cozaar": "losartan", "avapro": "irbesartan",
    "benicar": "olmesartan", "toprol": "metoprolol", "toprol-xl": "metoprolol", "toprol xl": "metoprolol",
    "coreg": "carvedilol", "cardizem": "diltiazem",
    "calan": "verapamil", "lanoxin": "digoxin", "lasix": "furosemide", "microzide": "hydrochlorothiazide",
    "ranexa": "ranolazine", "plavix": "clopidogrel",
    "integrilin": "eptifibatide", "lovenox": "enoxaparin", "brevibloc": "esmolol",
    "apresoline": "hydralazine", "nitropress": "sodium nitroprusside",
    "coumadin": "warfarin", "jantoven": "warfarin", "xarelto": "rivaroxaban", "eliquis": "apixaban",
    # --- psychiatry / neurology ---
    "zoloft": "sertraline", "celexa": "citalopram",
    "lexapro": "escitalopram", "desyrel": "trazodone", "effexor": "venlafaxine",
    "cymbalta": "duloxetine", "elavil": "amitriptyline", "pamelor": "nortriptyline", "tofranil": "imipramine",
    "viibryd": "vilazodone", "buspar": "buspirone", "xanax": "alprazolam", "klonopin": "clonazepam",
    "ativan": "lorazepam", "lunesta": "eszopiclone",
    "rozerem": "ramelteon", "seroquel": "quetiapine",
    "geodon": "ziprasidone", "latuda": "lurasidone", "haldol": "haloperidol",
    "lamictal": "lamotrigine", "keppra": "levetiracetam", "topamax": "topiramate", "depakote": "divalproex",
    "dilantin": "phenytoin", "lyrica": "pregabalin", "vimpat": "lacosamide",
    "sabril": "vigabatrin", "mysoline": "primidone", "requip": "ropinirole", "mirapex": "pramipexole",
    "namenda": "memantine", "exelon": "rivastigmine", "provigil": "modafinil", "chantix": "varenicline",
    "imitrex": "sumatriptan",
    # --- pain / musculoskeletal ---
    "celebrex": "celecoxib", "toradol": "ketorolac", "indocin": "indomethacin", "relafen": "nabumetone",
    "feldene": "piroxicam", "lodine": "etodolac", "flexeril": "cyclobenzaprine", "robaxin": "methocarbamol",
    "skelaxin": "metaxalone", "lioresal": "baclofen", "zanaflex": "tizanidine", "ultram": "tramadol",
    "zyloprim": "allopurinol",
    # --- gastrointestinal ---
    "prilosec": "omeprazole", "nexium": "esomeprazole", "protonix": "pantoprazole", "prevacid": "lansoprazole",
    "pepcid": "famotidine", "tagamet": "cimetidine", "zofran": "ondansetron", "reglan": "metoclopramide",
    "carafate": "sucralfate", "bentyl": "dicyclomine", "amitiza": "lubiprostone", "colazal": "balsalazide",
    "azulfidine": "sulfasalazine", "actigall": "ursodiol",
    # --- anti-infectives ---
    "amoxil": "amoxicillin", "keflex": "cephalexin", "duricef": "cefadroxil", "rocephin": "ceftriaxone",
    "maxipime": "cefepime", "zithromax": "azithromycin", "z-pak": "azithromycin", "vibramycin": "doxycycline",
    "cleocin": "clindamycin", "vancocin": "vancomycin", "cubicin": "daptomycin",
    "avelox": "moxifloxacin", "diflucan": "fluconazole", "valtrex": "valacyclovir",
    "zovirax": "acyclovir", "tamiflu": "oseltamivir", "baraclude": "entecavir", "stromectol": "ivermectin",
    "ziagen": "abacavir",
    # --- endocrine / urology / bone ---
    "synthroid": "levothyroxine", "levoxyl": "levothyroxine", "unithroid": "levothyroxine",
    "decadron": "dexamethasone", "flomax": "tamsulosin", "myrbetriq": "mirabegron", "vesicare": "solifenacin",
    "ditropan": "oxybutynin", "sensipar": "cinacalcet", "renvela": "sevelamer", "phoslo": "calcium acetate",
    "accutane": "isotretinoin", "tracleer": "bosentan",
    # --- oncology / immunology ---
    "gleevec": "imatinib", "sprycel": "dasatinib", "arimidex": "anastrozole", "xeloda": "capecitabine",
    "temodar": "temozolomide", "faslodex": "fulvestrant", "afinitor": "everolimus", "taxotere": "docetaxel",
    "adriamycin": "doxorubicin", "pomalyst": "pomalidomide", "dacogen": "decitabine", "vidaza": "azacitidine",
    "xeljanz": "tofacitinib", "arava": "leflunomide",
    # --- respiratory / allergy ---
    "tessalon": "benzonatate", "benadryl": "diphenhydramine", "vistaril": "hydroxyzine",
    "periactin": "cyproheptadine",
}

SYNONYMS: dict[str, str] = {
    # abbreviations and common names of the ingredient itself
    "hctz": "hydrochlorothiazide", "apap": "acetaminophen", "paracetamol": "acetaminophen",
    "txa": "tranexamic acid", "kcl": "potassium chloride", "l-dopa": "levodopa",
    "vitamin k": "phytonadione", "vitamin k1": "phytonadione", "adrenaline": "epinephrine",
    # international (INN / British) spellings
    "frusemide": "furosemide", "lignocaine": "lidocaine", "aciclovir": "acyclovir",
    "valaciclovir": "valacyclovir", "suxamethonium": "succinylcholine", "hyoscine": "scopolamine",
    "amoxycillin": "amoxicillin", "cefalexin": "cephalexin", "oestradiol": "estradiol",
}

# Not aliased (see the module docstring). brand -> ingredient; the other product is in the comment.
DISTINCT_PRODUCT_BRANDS: dict[str, str] = {
    # different indication
    "viagra": "sildenafil", "revatio": "sildenafil",                  # ED vs PAH
    "cialis": "tadalafil",                                            # ED/BPH vs Adcirca (PAH)
    "proscar": "finasteride", "propecia": "finasteride",              # 5 mg BPH vs 1 mg hair loss
    "zometa": "zoledronic acid", "reclast": "zoledronic acid",        # 4 mg oncology vs 5 mg osteoporosis
    "provera": "medroxyprogesterone", "depo-provera": "medroxyprogesterone",   # oral vs IM contraceptive
    "megace": "megestrol",                                            # tablets (cancer) vs ES suspension (cachexia)
    "wellbutrin": "bupropion",                                        # depression vs Zyban (smoking)
    "prozac": "fluoxetine",                                           # vs Sarafem (PMDD)
    "paxil": "paroxetine",                                            # vs Brisdelle 7.5 mg (hot flashes)
    "inderal": "propranolol",                                         # vs Hemangeol (infant hemangioma)
    "neurontin": "gabapentin",                                        # vs Gralise (PHN, once daily)
    "intuniv": "guanfacine",                                          # ADHD ER vs Tenex (hypertension)
    "catapres": "clonidine",                                          # vs Kapvay (ADHD), epidural clonidine
    "ambien": "zolpidem",                                             # vs Intermezzo 1.75 mg (night waking)
    # different route
    "lysteda": "tranexamic acid", "cyklokapron": "tranexamic acid",   # oral vs IV
    "medrol": "methylprednisolone", "solu-medrol": "methylprednisolone",   # oral vs IV/IM
    "mephyton": "phytonadione",                                       # oral vs injection
    "epipen": "epinephrine",                                          # 0.3 mg auto-injector vs IV vials
    "abilify": "aripiprazole", "invega": "paliperidone", "zyprexa": "olanzapine",   # oral vs long-acting IM
    "loniten": "minoxidil",                                           # oral vs topical
    "nizoral": "ketoconazole",                                        # oral vs topical shampoo
    "voltaren": "diclofenac",                                         # oral vs topical gel / ophthalmic
    "flonase": "fluticasone",                                         # nasal vs inhaled / topical
    "astelin": "azelastine",                                          # nasal vs ophthalmic
    "flagyl": "metronidazole",                                        # oral vs topical / vaginal gel
    "tylenol": "acetaminophen",                                       # oral OTC vs IV
    "persantine": "dipyridamole",                                     # oral vs IV (stress imaging)
    "cordarone": "amiodarone",                                        # oral vs IV
    "valium": "diazepam",                                             # oral vs rectal gel / nasal spray
    "k-dur": "potassium chloride", "klor-con": "potassium chloride",  # oral ER vs IV concentrate
    # different, non-interchangeable strength or formulation
    "exjade": "deferasirox", "jadenu": "deferasirox",                 # tablets for suspension vs film-coated
    "motrin": "ibuprofen", "advil": "ibuprofen",                      # Rx 400-800 mg vs OTC 200 mg
    "aleve": "naproxen", "naprosyn": "naproxen",                      # OTC 220 mg sodium vs Rx
    "tricor": "fenofibrate",                                          # fenofibrate strengths are not mg-equivalent
}

# What normalize.DrugNormalizer uses by default.
ALIASES: dict[str, str] = {**SYNONYMS, **BRAND_ALIASES}

# Brand words the scope gate refuses whatever their case unless the brand itself is in the corpus or the
# retrieved text (answer/scope.py). Only distinct-product brands: a BRAND_ALIASES brand names the same
# product as its ingredient's labels, so the gate lets it through when that ingredient's label is retrieved.
DISTINCT_BRAND_WORDS: frozenset[str] = frozenset(b for b in DISTINCT_PRODUCT_BRANDS if " " not in b)
