#1. read the genome list from the phenotype table(only these genomes need genes)
#2. ask bv-brc for the resistance genes of 100 genomes at a time
#3. give every hit a usable name(card rows come back with the gene column empty)
#4. save the long table + a small gene dictionary(gene -> what it does,which drugs)
import os
import time
import requests
import pandas as pd


# -------------------- Setup --------------------
API = "https://www.bv-brc.org/api"
#bv-brc sends at most 25000 rows per page
PAGE_SIZE = 25000

#100 genomes per request comes to about 13000 rows and 9 seconds:one page,and a failed
#request only costs 9 seconds.asking for more risks crossing PAGE_SIZE for gene-rich genomes
BATCH = 100

IN_FILE = "data/phenotypes_all.csv"
#every batch is written on its own,so a crash after 60 batches does not throw away those 60
PART_DIR = "data/gene_parts"
OUT_LONG = "data/genes_long.csv"
OUT_INFO = "data/gene_info.csv"
OUT_MISSING = "data/genomes_without_genes.csv"

#sp_gene also stores virulence factors,drug targets and transporters.without the property
#filter we would download four times the rows and most of them have nothing to do with amr
PROPERTY = "eq(property,%22Antibiotic%20Resistance%22)"
FIELDS = "genome_id,gene,product,classification,antibiotics,source,evidence"


# -------------------- Talking to bv-brc --------------------
def call_api(url):
    """Get one url from bv-brc,retrying a few times because the api times out now and then"""
    for attempt in range(3):
        try:
            response = requests.get(url, timeout = 300)
            if response.status_code == 200:
                return response.text
            print(f"  got status {response.status_code},retrying")
        except requests.RequestException:
            print("  request failed,retrying")
        time.sleep(5)
    return None


def get_genes(genome_ids):
    """Download every resistance gene hit for one batch of genomes"""
    #genome ids must be quoted:573.105456 unquoted is read as a number and the trailing
    #zero of 573.20060 disappears,which is a different genome
    ids = ",".join(f"%22{g}%22" for g in genome_ids)
    query = f"and(in(genome_id,({ids})),{PROPERTY})"

    rows = []
    start = 0

    while True:
        url = f"{API}/sp_gene/?{query}&limit({PAGE_SIZE},{start})&select({FIELDS})&http_accept=text/tsv"
        page = call_api(url)
        if page is None:
            raise RuntimeError(f"bv-brc did not answer for start={start}")

        lines = page.strip().split("\n")
        #only the header came back:none of these genomes has a single hit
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


# -------------------- Naming a hit --------------------
def gene_name(gene, product):
    """One name per hit.product is the only field bv-brc fills in for every single row"""
    #the gene symbol looks like the obvious key,but bv-brc only fills it in for some genomes:
    #0% of ardb rows,29% of card rows,72% of ndaro.and it is missing per GENOME,not per row.
    #so the same gene arrives as "lptD" for one genome,"lptD_1" for the next and blank for a
    #third,which splits one real gene into three columns that no genome can ever share.
    #worse,which form u get depends on when the genome was annotated,so a model would learn
    #the annotation batch instead of the biology.the product text is always there and is the
    #same string in all three cases,so that is the only safe key
    name = str(product).strip()
    if name == "":
        name = str(gene).strip()
    if name == "":
        return None
    #square brackets have to go:these names become column names later and xgboost refuses
    #any feature name containing [ ] or <.round brackets mean the same thing to a reader
    name = name.replace("[", "(").replace("]", ")").replace("<", "lt ")
    #same protein typed by two different curators
    return name.lower()


# -------------------- 1. which genomes --------------------
os.makedirs(PART_DIR, exist_ok = True)

#genome_id must be read as a string.573.20060 and 573.2006 are two different genomes,
#but pandas reads them as floats and both become 573.2006
pheno = pd.read_csv(IN_FILE, dtype = {"genome_id": str})
genomes = sorted(pheno["genome_id"].unique())

batches = [genomes[i:i + BATCH] for i in range(0, len(genomes), BATCH)]
print(f"{len(genomes)} genomes to download,{len(batches)} requests of {BATCH}")
print("-"*70)


# -------------------- 2. download batch by batch --------------------
start_time = time.time()

for i, batch in enumerate(batches):
    part_file = f"{PART_DIR}/part_{i:04d}.csv"
    #already downloaded in an earlier run:skip it
    if os.path.exists(part_file):
        continue

    rows = get_genes(batch)
    #a batch where not one genome has an amr gene is possible,save the empty file anyway
    #so a rerun does not ask bv-brc for it again
    pd.DataFrame(rows, columns = FIELDS.split(",")).to_csv(part_file, index = False)

    done = i + 1
    speed = (time.time() - start_time) / done
    left = (len(batches) - done) * speed / 60
    print(f"[{done}/{len(batches)}] {len(rows):>6} hits   about {left:.0f} min left")

print("-"*70)


# -------------------- 3. put the parts together --------------------
parts = []
for f in sorted(os.listdir(PART_DIR)):
    if f.endswith(".csv"):
        parts.append(pd.read_csv(f"{PART_DIR}/{f}", dtype = str))

df = pd.concat(parts, ignore_index = True).fillna("")
print(f"{len(df)} gene hits downloaded")

df["gene_name"] = [gene_name(g, p) for g, p in zip(df["gene"], df["product"])]

#kept only so the notebook can tell which annotation batch a genome came from:
#genomes whose card rows carry symbols were annotated by a different run to those without
df["gene_symbol"] = df["gene"].str.strip()

before = len(df)
df = df[df["gene_name"].notna()]
if before > len(df):
    print(f"dropped {before - len(df)} hits with no gene name and no product")

#the source stays part of the feature name on purpose.card's "acrb" and patric's "acrab-tolc"
#are two different detections of overlapping biology:merging them would hide which one fired
df["gene_key"] = df["source"].str.lower() + ":" + df["gene_name"]
print(f"{df['gene_key'].nunique()} different genes found across {df['genome_id'].nunique()} genomes")
print("-"*70)


# -------------------- 4. genomes bv-brc has no genes for --------------------
#a genome with zero hits is not an error.it still has a lab result,so it must not quietly
#disappear:the notebook decides whether to drop it or keep it as an all-zero row
found = set(df["genome_id"])
missing = [g for g in genomes if g not in found]
pd.DataFrame({"genome_id": missing}).to_csv(OUT_MISSING, index = False)
print(f"{len(missing)} of {len(genomes)} genomes came back with no resistance gene at all")


# -------------------- 5. save --------------------
#long table:one row per hit,kept undeduplicated so copy number is still available later
df[["genome_id", "gene_key", "gene_name", "gene_symbol", "source", "evidence"]].to_csv(OUT_LONG, index = False)

#dictionary:what each gene actually does and which drugs it is linked to.
#small,readable,and this is what the rag agent will cite later
info = df[["gene_key", "gene_name", "gene_symbol", "source", "product", "classification", "antibiotics"]]
info = info.drop_duplicates(subset = ["gene_key"])
info.to_csv(OUT_INFO, index = False)

print(f"saved {len(df)} rows to {OUT_LONG}")
print(f"saved {len(info)} genes to {OUT_INFO}")
