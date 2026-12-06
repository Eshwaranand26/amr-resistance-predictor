#1. ask bv-brc which antibiotics our species has been tested against,and how often
#2. download the lab results drug by drug(bv-brc refuses to page past 100000 rows in one query)
#3. clean the phenotype to R/S and throw away the rows we cannot trust
#4. keep only the drugs that are actually worth modelling
#5. save one clean csv per drug + one combined csv
import os
import json
import time
import requests
import pandas as pd


# -------------------- Setup --------------------
#klebsiella pneumoniae:who critical priority bug,and it has the most lab-tested genomes in bv-brc
TAXON_ID = 573
SPECIES_NAME = "Klebsiella pneumoniae"

API = "https://www.bv-brc.org/api"
#bv-brc sends at most 25000 rows per page,and refuses to start a page past row 100000.
#that is why we download one antibiotic at a time instead of everything at once
PAGE_SIZE = 25000

#a drug needs enough genomes and both answers present,else the model just learns "always resistant"
MIN_GENOMES = 150
MIN_MINORITY = 0.10

#bv-brc stores the same drug under different spellings(one is even missing an "l").
#left alone they become three small weak datasets instead of one good one
DRUG_ALIASES = {
    "piperacilin_tazobactam": "piperacillin/tazobactam",
    "tazobactam/piperacillin": "piperacillin/tazobactam",
    "cefpodoxime_clavulanic_acid": "cefpodoxime/clavulanic acid",
}

#"extended spectrum beta lactamase" is not a drug,it is a resistance mechanism.predicting it
#from resistance genes would be circular,so it must never become a target
NOT_ANTIBIOTICS = ["extended spectrum beta lactamase"]

#the six we actually model:one per mechanism class,all well powered and reasonably balanced.
#set PANEL = None to keep every drug that passes the checks below
PANEL = ["meropenem", "gentamicin", "ciprofloxacin", "ceftazidime",
         "trimethoprim/sulfamethoxazole", "colistin"]

#evidence="Laboratory Method" is the important filter.bv-brc also stores rows where the phenotype
#was predicted by somebody else's classifier(evidence="Computational Method").training on those
#would mean copying another model instead of learning from real lab results
BASE = f'and(eq(taxon_id,{TAXON_ID}),eq(evidence,%22Laboratory%20Method%22))'

OUT_DIR = "data"


# -------------------- Talking to bv-brc --------------------
def call_api(url):
    """Get one url from bv-brc,retrying a few times because the api times out now and then"""
    for attempt in range(3):
        try:
            response = requests.get(url, timeout = 180)
            if response.status_code == 200:
                return response.text
            print(f"  got status {response.status_code},retrying")
        except requests.RequestException:
            print("  request failed,retrying")
        time.sleep(5)
    return None


def get_antibiotic_counts():
    """Ask bv-brc how many lab results exist per antibiotic(one small request instead of a full download)"""
    url = f"{API}/genome_amr/?{BASE}&limit(1)&facet((field,antibiotic),(limit,200))&json(nl,map)&http_accept=application/solr+json"
    text = call_api(url)
    if text is None:
        raise RuntimeError("bv-brc did not answer the facet request")
    return json.loads(text)["facet_counts"]["facet_fields"]["antibiotic"]


def get_rows(query, fields):
    """Download every row for one query,one page at a time"""
    rows = []
    start = 0

    while True:
        url = f"{API}/genome_amr/?{query}&limit({PAGE_SIZE},{start})&select({fields})&http_accept=text/tsv"
        page = call_api(url)
        if page is None:
            raise RuntimeError(f"bv-brc did not answer for start={start}")

        lines = page.strip().split("\n")
        #only the header came back:we have reached the end
        if len(lines) <= 1:
            break

        header = lines[0].split("\t")
        for line in lines[1:]:
            values = [v.strip('"') for v in line.split("\t")]
            #a truncated line would silently shift the columns,so skip it
            if len(values) == len(header):
                rows.append(dict(zip(header, values)))

        #a short page means it was the last one
        if len(lines) - 1 < PAGE_SIZE:
            break
        start += PAGE_SIZE

    return rows


# -------------------- Cleaning the phenotype --------------------
#bv-brc phenotypes are free text and every lab writes them slightly differently
RESISTANT_WORDS = ["resistant", "non-susceptible", "nonsusceptible", "reduced susceptibility"]
SUSCEPTIBLE_WORDS = ["susceptible", "sensitive"]


def map_phenotype(value):
    """Turn the free text phenotype into R,S or None(None rows get dropped)"""
    v = str(value).lower().strip()

    #intermediate sits between R and S,nobody agrees which side it belongs to,so we drop it
    if "intermediate" in v:
        return None
    #"susceptible-dose dependent" means it only works at a higher dose:not a clean S
    if "dose dependent" in v or "dose-dependent" in v:
        return None

    #order matters:"non-susceptible" contains the word "susceptible",so check resistant first
    for word in RESISTANT_WORDS:
        if word in v:
            return "R"
    for word in SUSCEPTIBLE_WORDS:
        if word in v:
            return "S"
    return None


# -------------------- 1. which drugs exist --------------------
os.makedirs(OUT_DIR, exist_ok = True)

print(f"Lab-tested AMR results for {SPECIES_NAME}")
print("-"*70)

counts = get_antibiotic_counts()
#no point downloading a drug that can never pass MIN_GENOMES anyway
candidates = [drug for drug, n in counts.items() if n >= MIN_GENOMES]
print(f"{len(counts)} antibiotics tested,{len(candidates)} have at least {MIN_GENOMES} results")
print("-"*70)


# -------------------- 2. download drug by drug --------------------
fields = "genome_id,genome_name,antibiotic,resistant_phenotype,measurement_value,measurement_unit,laboratory_typing_method,testing_standard"
all_rows = []

for i, drug in enumerate(candidates, 1):
    #a drug name can have a space or a slash in it,so it must be quoted inside the query
    safe_query = drug.replace(" ", "%20").replace("/", "%2F")
    query = f'and({BASE[4:-1]},eq(antibiotic,%22{safe_query}%22))'
    rows = get_rows(query, fields)
    all_rows.extend(rows)
    print(f"[{i}/{len(candidates)}] {drug:<35}{len(rows):>7} rows")

df = pd.DataFrame(all_rows)
print("-"*70)
print(f"downloaded {len(df)} lab-tested rows")


# -------------------- 3. clean --------------------
#merge the spelling variants first,otherwise the same drug is counted as three different ones
df["antibiotic"] = df["antibiotic"].replace(DRUG_ALIASES)

before = len(df)
df = df[~df["antibiotic"].isin(NOT_ANTIBIOTICS)]
if before > len(df):
    print(f"dropped {before - len(df)} rows that are a mechanism,not a drug")

df["label"] = df["resistant_phenotype"].apply(map_phenotype)

before = len(df)
df = df[df["label"].notna()]
print(f"dropped {before - len(df)} rows that were intermediate or unreadable")

#same genome tested twice for the same drug.if both tests agree we keep one,
#if they disagree we cannot tell which lab was right,so the genome-drug pair goes out
pairs = df.groupby(["genome_id", "antibiotic"])["label"].nunique()
conflicting = pairs[pairs > 1].index
if len(conflicting) > 0:
    mask = df.set_index(["genome_id", "antibiotic"]).index.isin(conflicting)
    df = df[~mask]
    print(f"dropped {len(conflicting)} genome-drug pairs where two labs disagreed")

df = df.drop_duplicates(subset = ["genome_id", "antibiotic"])
print(f"{len(df)} clean genome-drug pairs left")
print("-"*70)


# -------------------- 4. pick the drugs worth modelling --------------------
#klebsiella makes its own SHV beta-lactamase,so ampicillin is resistant in almost every isolate.
#a model on that drug would score 95% by always saying "resistant" and would have learnt nothing.
#the same happens for any drug where one answer is very rare,so we check every drug the same way
keep_drugs = []
print(f"{'drug':<35}{'n':>7}{'%R':>8}   decision")

for drug, sub in df.groupby("antibiotic"):
    n = len(sub)
    frac_r = (sub["label"] == "R").mean()
    minority = min(frac_r, 1 - frac_r)

    if n < MIN_GENOMES:
        decision = f"skip(only {n} genomes)"
    elif minority < MIN_MINORITY:
        side = "resistant" if frac_r > 0.5 else "susceptible"
        decision = f"skip(almost always {side})"
    else:
        decision = "KEEP"
        keep_drugs.append(drug)

    print(f"{drug:<35}{n:>7}{frac_r*100:>7.1f}%   {decision}")

print("-"*70)
print(f"keeping {len(keep_drugs)} drugs: {', '.join(keep_drugs)}")


# -------------------- 5. save --------------------
#the checks above say which drugs are modellable,PANEL says which of those we actually want
if PANEL is not None:
    missing = [d for d in PANEL if d not in keep_drugs]
    if missing:
        raise RuntimeError(f"these panel drugs did not pass the checks: {missing}")
    keep_drugs = PANEL
    print(f"using the {len(PANEL)} drug panel")

df = df[df["antibiotic"].isin(keep_drugs)]
df.to_csv(f"{OUT_DIR}/phenotypes_all.csv", index = False)

for drug in keep_drugs:
    sub = df[df["antibiotic"] == drug]
    #"/" in trimethoprim/sulfamethoxazole would make python think it is a folder
    safe = drug.replace("/", "_").replace(" ", "_")
    sub.to_csv(f"{OUT_DIR}/phenotype_{safe}.csv", index = False)

print(f"saved {len(df)} rows to {OUT_DIR}/")
print(f"unique genomes we will need to download genes for: {df['genome_id'].nunique()}")
