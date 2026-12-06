#1. read the gene catalog that download_genes.py saved
#2. turn every gene into one short document a person could actually read
#3. embed them and store in chroma
#run this once.main.py only loads what this script builds
import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


# -------------------- Setup --------------------
IN_FILE = "data/gene_info.csv"
CHROMA_DIR = "chroma_db"

#same embedding model as my forward checker project,and it is already downloaded.
#main.py has to load the SAME model or the question and the documents end up in
#different spaces and the search returns nonsense
embedding_model = HuggingFaceEmbeddings(model_name = "Qwen/Qwen3-Embedding-0.6B")


# -------------------- Build the documents --------------------
df = pd.read_csv(IN_FILE).fillna("")
print(f"{len(df)} genes in the catalog")

docs = []
ids = []

for _, row in df.iterrows():
    #ndaro rows have no classification at all and some genes have no drug list,
    #so say so plainly instead of leaving a blank the llm might fill in by itself
    mechanism = row["classification"].strip() or "not recorded in the catalog"
    drugs = row["antibiotics"].strip().replace(";", ", ") or "not recorded in the catalog"
    symbol = str(row["gene_symbol"]).strip()

    text = f"Gene: {row['gene_name']}\n"
    if symbol and symbol.lower() != "nan":
        text += f"Also written as: {symbol}\n"
    text += f"Database: {row['source']}\n"
    text += f"Resistance mechanism: {mechanism}\n"
    text += f"Antibiotics this gene is linked to: {drugs}"

    docs.append(Document(page_content = text, metadata = {
        "gene_key": row["gene_key"],
        "gene_name": row["gene_name"],
        "source": row["source"],
        "mechanism": mechanism,
        "antibiotics": drugs,
    }))
    #gene_key as the id,so rerunning this script updates instead of duplicating
    ids.append(row["gene_key"])

print(f"built {len(docs)} documents")


# -------------------- Store --------------------
vectorstore = Chroma.from_documents(
    documents = docs,
    embedding = embedding_model,
    ids = ids,
    persist_directory = CHROMA_DIR
)

print(f"saved to {CHROMA_DIR}/")

#quick check that search actually works before main.py depends on it
for q in ["carbapenem resistance", "which gene breaks down cephalosporins"]:
    hit = vectorstore.similarity_search(q, k = 1)[0]
    print(f"\nq: {q}\n -> {hit.metadata['gene_name'][:70]}")
