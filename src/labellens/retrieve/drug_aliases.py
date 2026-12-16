"""Curated drug-name aliases: US brand names, abbreviations and international spellings -> ingredient.

How to extend: add `"alias": "ingredient"`, both lowercase. The ingredient must be the canonical form
(`canonical_ingredient(x) == x`, so "metformin", not "metformin hydrochloride"); a test checks this.
An alias is only used when its ingredient is a name in the indexed corpus, and a corpus brand or
generic name always wins over an alias with the same spelling, so entries for drugs that are not in
the corpus are harmless. Combination products are left out on purpose: one alias maps to one ingredient.
Brands that are already in the corpus (Farxiga, Entresto, Lopressor, ...) need no entry here.
"""
from __future__ import annotations

ALIASES: dict[str, str] = {
    # --- diabetes ---
    "glucophage": "metformin", "glucotrol": "glipizide", "amaryl": "glimepiride", "actos": "pioglitazone",
    "januvia": "sitagliptin",
    # --- lipids ---
    "lipitor": "atorvastatin", "zocor": "simvastatin", "crestor": "rosuvastatin", "pravachol": "pravastatin",
    "mevacor": "lovastatin", "lescol": "fluvastatin", "zetia": "ezetimibe", "tricor": "fenofibrate",
    "lovaza": "omega-3-acid ethyl esters", "vascepa": "icosapent ethyl", "welchol": "colesevelam",
    # --- cardiovascular ---
    "norvasc": "amlodipine", "zestril": "lisinopril", "prinivil": "lisinopril", "lotensin": "benazepril",
    "altace": "ramipril", "mavik": "trandolapril", "cozaar": "losartan", "avapro": "irbesartan",
    "benicar": "olmesartan", "toprol": "metoprolol", "toprol-xl": "metoprolol", "toprol xl": "metoprolol",
    "coreg": "carvedilol", "inderal": "propranolol", "catapres": "clonidine", "cardizem": "diltiazem",
    "calan": "verapamil", "lanoxin": "digoxin", "lasix": "furosemide", "microzide": "hydrochlorothiazide",
    "hctz": "hydrochlorothiazide", "cordarone": "amiodarone", "ranexa": "ranolazine", "plavix": "clopidogrel",
    "persantine": "dipyridamole", "integrilin": "eptifibatide", "lovenox": "enoxaparin", "brevibloc": "esmolol",
    "apresoline": "hydralazine", "loniten": "minoxidil", "nitropress": "sodium nitroprusside",
    "coumadin": "warfarin", "jantoven": "warfarin", "xarelto": "rivaroxaban", "eliquis": "apixaban",
    # --- psychiatry / neurology ---
    "zoloft": "sertraline", "prozac": "fluoxetine", "paxil": "paroxetine", "celexa": "citalopram",
    "lexapro": "escitalopram", "wellbutrin": "bupropion", "desyrel": "trazodone", "effexor": "venlafaxine",
    "cymbalta": "duloxetine", "elavil": "amitriptyline", "pamelor": "nortriptyline", "tofranil": "imipramine",
    "viibryd": "vilazodone", "buspar": "buspirone", "xanax": "alprazolam", "klonopin": "clonazepam",
    "valium": "diazepam", "ativan": "lorazepam", "ambien": "zolpidem", "lunesta": "eszopiclone",
    "rozerem": "ramelteon", "seroquel": "quetiapine", "zyprexa": "olanzapine", "abilify": "aripiprazole",
    "geodon": "ziprasidone", "latuda": "lurasidone", "invega": "paliperidone", "haldol": "haloperidol",
    "lamictal": "lamotrigine", "keppra": "levetiracetam", "topamax": "topiramate", "depakote": "divalproex",
    "dilantin": "phenytoin", "neurontin": "gabapentin", "lyrica": "pregabalin", "vimpat": "lacosamide",
    "sabril": "vigabatrin", "mysoline": "primidone", "requip": "ropinirole", "mirapex": "pramipexole",
    "namenda": "memantine", "exelon": "rivastigmine", "provigil": "modafinil", "chantix": "varenicline",
    "imitrex": "sumatriptan", "intuniv": "guanfacine", "l-dopa": "levodopa",
    # --- pain / musculoskeletal ---
    "motrin": "ibuprofen", "advil": "ibuprofen", "aleve": "naproxen", "naprosyn": "naproxen",
    "celebrex": "celecoxib", "tylenol": "acetaminophen", "apap": "acetaminophen", "paracetamol": "acetaminophen",
    "toradol": "ketorolac", "indocin": "indomethacin", "relafen": "nabumetone", "feldene": "piroxicam",
    "lodine": "etodolac", "voltaren": "diclofenac", "flexeril": "cyclobenzaprine", "robaxin": "methocarbamol",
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
    "flagyl": "metronidazole", "cleocin": "clindamycin", "vancocin": "vancomycin", "cubicin": "daptomycin",
    "avelox": "moxifloxacin", "diflucan": "fluconazole", "nizoral": "ketoconazole", "valtrex": "valacyclovir",
    "zovirax": "acyclovir", "tamiflu": "oseltamivir", "baraclude": "entecavir", "stromectol": "ivermectin",
    "ziagen": "abacavir",
    # --- endocrine / urology / bone ---
    "synthroid": "levothyroxine", "levoxyl": "levothyroxine", "unithroid": "levothyroxine",
    "medrol": "methylprednisolone", "solu-medrol": "methylprednisolone", "decadron": "dexamethasone",
    "proscar": "finasteride", "propecia": "finasteride", "flomax": "tamsulosin", "viagra": "sildenafil",
    "revatio": "sildenafil", "cialis": "tadalafil", "myrbetriq": "mirabegron", "vesicare": "solifenacin",
    "ditropan": "oxybutynin", "reclast": "zoledronic acid", "zometa": "zoledronic acid",
    "sensipar": "cinacalcet", "renvela": "sevelamer", "phoslo": "calcium acetate",
    "k-dur": "potassium chloride", "klor-con": "potassium chloride", "kcl": "potassium chloride",
    "accutane": "isotretinoin", "tracleer": "bosentan", "provera": "medroxyprogesterone",
    "depo-provera": "medroxyprogesterone", "megace": "megestrol", "lithium": "lithium carbonate",
    # --- oncology / immunology ---
    "gleevec": "imatinib", "sprycel": "dasatinib", "arimidex": "anastrozole", "xeloda": "capecitabine",
    "temodar": "temozolomide", "faslodex": "fulvestrant", "afinitor": "everolimus", "taxotere": "docetaxel",
    "adriamycin": "doxorubicin", "pomalyst": "pomalidomide", "dacogen": "decitabine", "vidaza": "azacitidine",
    "xeljanz": "tofacitinib", "arava": "leflunomide", "exjade": "deferasirox", "jadenu": "deferasirox",
    # --- respiratory / allergy ---
    "flonase": "fluticasone", "tessalon": "benzonatate", "benadryl": "diphenhydramine",
    "vistaril": "hydroxyzine", "periactin": "cyproheptadine", "astelin": "azelastine",
    # --- other common names ---
    "vitamin k": "phytonadione", "vitamin k1": "phytonadione", "mephyton": "phytonadione",
    "txa": "tranexamic acid", "lysteda": "tranexamic acid", "cyklokapron": "tranexamic acid",
    "epipen": "epinephrine", "adrenaline": "epinephrine",
    # --- international (INN / British) spellings ---
    "frusemide": "furosemide", "lignocaine": "lidocaine", "aciclovir": "acyclovir",
    "valaciclovir": "valacyclovir", "suxamethonium": "succinylcholine", "hyoscine": "scopolamine",
    "amoxycillin": "amoxicillin", "cefalexin": "cephalexin", "oestradiol": "estradiol",
}
