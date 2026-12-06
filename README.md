# Antibiotic Resistance Predictor (Klebsiella pneumoniae)

When someone comes into hospital with a *Klebsiella* infection, the lab has to grow the bug first and then test it against each antibiotic separately. That takes days, not hours. Until the result comes back the patient is on a best guess, and *Klebsiella pneumoniae* sits on the WHO critical priority list precisely because that guess fails so often now.

Reading a genome is faster than growing a culture. So the question is: if you already have the DNA, can you say which antibiotics will still work?

So I built this. It answers that for 6 antibiotics, and then explains every answer from the resistance gene catalog instead of asking an LLM what it reckons.

## How it works

```
a klebsiella genome
  -> which resistance genes does it carry? (CARD, PATRIC, NDARO, ARDB via BV-BRC)
  -> 171 gene presence/absence columns
  -> one model per drug -> Resistant / Susceptible
  -> SHAP says which of THIS genome's genes pushed that call
  -> look those genes up in the catalog (Chroma, embeddings run locally)
  -> the LLM writes the explanation from those entries only, or refuses
```

The LLM never predicts resistance. XGBoost, Random Forest and Logistic Regression do that, and they are trained on 31,216 real lab results. The LLM also never picks which genes to talk about, because SHAP picks them from the model's own maths. All the LLM does is turn catalog entries into a sentence, and say "the catalog cannot explain this" when they do not add up. That refusal is the interesting part: a genome the model calls resistant that the catalog cannot account for is either a model mistake or a resistance gene nobody has catalogued yet.

**Stack:** Python, Pandas, scikit-learn, XGBoost, SHAP, LangChain, Hugging Face embeddings (Qwen3-Embedding-0.6B, runs locally), Chroma, Groq (gpt-oss-120b), BV-BRC API.

## The data

All of it is public, from [BV-BRC](https://www.bv-brc.org/) (formerly PATRIC).

| | |
|---|---|
| lab-tested genome-drug pairs after cleaning | 31,216 |
| genomes | 7,940 |
| resistance gene hits downloaded | 1,447,670 |
| genes in the catalog | 810 |
| genes actually used as features | 171 |
| drugs | 6 |

The six drugs are meropenem, ceftazidime, gentamicin, ciprofloxacin, trimethoprim/sulfamethoxazole and colistin. They were not hand-picked: `download_data.py` keeps a drug only if at least 150 genomes were tested and both answers appear at least 10% of the time. Ampicillin failed that check at 99.6% resistant, which is correct, because *Klebsiella* carries its own SHV beta-lactamase and is ampicillin-resistant by default.

## Files

| File | What it does |
|---|---|
| `download_data.py` | asks BV-BRC which antibiotics this species has been tested against, downloads the lab results drug by drug, cleans the free-text phenotype to R/S, drops the drugs not worth modelling |
| `download_genes.py` | downloads the resistance genes for all 7,940 genomes, 100 at a time, and names every hit |
| `notebooks/01_explore_phenotypes.ipynb` | what the lab data looks like, and what is wrong with it |
| `notebooks/02_build_features.ipynb` | turns 1.4M gene hits into the 171-column matrix, and throws out the columns that are really annotation batch markers |
| `notebooks/03_models.ipynb` | baselines, three models, and three separate leak checks |
| `notebooks/04_disagreements.ipynb` | the genomes that are resistant with nothing in the catalog to explain it |
| `train_models.py` | trains the final model per drug, picks it on validation, saves it with its honest score |
| `create_database.py` | builds the Chroma catalog from the 810 genes |
| `main.py` | the terminal app, easiest place to read the logic |
| `check_style.py` | checks the code still reads like something I wrote |

## Running it

```
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Python 3.13 on purpose. On 3.15 there is no `onnxruntime` wheel yet and chromadb cannot install.

```
.venv/bin/python download_data.py      # ~5 min
.venv/bin/python download_genes.py     # ~12 min, caches each batch so a crash is cheap
```

Then run `notebooks/01`, `02`, `03` in order, and:

```
.venv/bin/python train_models.py
.venv/bin/python create_database.py
```

Copy `.env.example` to `.env` and put a Groq key in it (free from console.groq.com/keys), then:

```
.venv/bin/python main.py
```

Type a genome id like `573.9723` and it predicts all 6 drugs, then explains whichever one you ask about.

## Results

I report MCC, not accuracy. Five of the six drugs are imbalanced, so accuracy flatters everything: on ceftazidime, always guessing "resistant" scores 72% accuracy while knowing nothing. MCC gives that 0.00.

| drug | catalog rule | random split | lineage split |
|---|---|---|---|
| ceftazidime | 0.22 | 0.87 | **0.83** |
| meropenem | 0.84 | 0.86 | **0.81** |
| gentamicin | 0.42 | 0.83 | **0.83** |
| ciprofloxacin | 0.34 | 0.86 | **0.80** |
| trimethoprim/sulfamethoxazole | 0.74 | 0.78 | **0.73** |
| colistin | 0.20 | 0.47 | **0.40** |

**Quote the lineage split column.** *Klebsiella* spreads as clones, so an outbreak drops fifty near-identical genomes into the data. Split those at random and the model sees a genome's twin during training. The lineage split groups genomes by gene content and keeps whole groups on one side, which is the same idea as the scaffold split for molecules.

**The catalog rule column is the baseline that matters.** It is what a microbiologist does without any ML: look the genes up in CARD, and if a known one is there, call it resistant. Beating the majority class is easy; beating this is the real test.

Where ML earns its place is the interesting part. Ceftazidime goes from 0.22 to 0.83, because cephalosporin resistance is spread across many beta-lactamase families plus efflux and porin effects and no single-gene rule catches it. Meropenem goes from 0.84 to 0.81, which is **no gain at all**. Carbapenemases like KPC and NDM decide that phenotype almost on their own, and a lookup table already has it.

### Colistin is a deliberate failure

I kept colistin in the panel on purpose, as a negative control, and `main.py` prints a warning every time it is asked about.

Colistin resistance in *Klebsiella* does not come from picking up a gene. It comes from `mgrB` or `pmrAB` being mutated or switched off, and a broken gene is still sitting in the genome. Presence/absence can see a missing gene, never a broken one. So colistin should score near nothing, and at 0.40 on the lineage split it nearly does. What is left is the model recognising a few resistant hospital clones from their other genes, which is confirmed by colistin collapsing hardest on every leak check (0.47 random, 0.40 lineage, 0.16 across annotation batches).

I left it in so that if a future change makes colistin look good, I know something has leaked before I believe the other five.

## The disagreement cases

The idea I started with: find genomes that are resistant in the lab but carry no gene the catalog links to that drug. Those should be where a new resistance determinant hides.

I ran it on ceftazidime, which had 1,273 such genomes, 32% of all the resistant ones. The top hit came back at 73% of unexplained genomes versus 2.6% of susceptible ones, odds ratio 105.

It was KPC. Which is not a discovery, it is one of the most studied carbapenemases there is. It landed in the unexplained pile because my drug word list for ceftazidime only had cephalosporin terms in it, and KPC is a broad-spectrum class A enzyme that chews through cephalosporins just as happily as carbapenems. **The detector found a hole in my own biology before it found any biology.** Fixing the list took the unexplained group from 1,273 down to 334.

What survived that fix is not a mechanism either. It is aminoglycoside acetyltransferases, chloramphenicol acetyltransferase, and a literal `mobile element protein` at 24% versus 0.3%. None of those touch ceftazidime. They are riding on the same plasmid as the beta-lactamase that does, and a resistance plasmid carries several drug resistances at once, so everything on it correlates with everything else.

The groups are not comparable anyway. Half the unexplained genomes sit in 3 of 60 lineages, and the susceptible ones are even more lopsided, so some of those odds ratios are population structure rather than biology. A real version of this needs a lineage-corrected association test like pyseer, which this is not.

**So: no novel resistance determinant, and I would not expect one from 171 presence/absence columns.** What the detector is genuinely good for is finding holes in the drug-to-mechanism mapping, which it did immediately, and producing a shortlist of individual genomes for someone to look at by hand.

One more thing it showed: the model calls 78% of those unexplained genomes resistant anyway, with no catalog gene for ceftazidime to go on. It is reading the plasmid cargo as a stand-in. That works, and it will stop working the day a plasmid turns up carrying something different.

## What I found and fixed

Most of the work on this project was finding things that were quietly wrong.

**Genome IDs were being merged.** BV-BRC ids look like `573.20060` and `573.2006`. Pandas reads them as floats, the trailing zero disappears, and two different strains that disagree about gentamicin become one row. Caught it because one genome had 10 drug results when the panel only has 6. Everything now reads `genome_id` as a string.

**A gene name split one gene into two columns.** I keyed genes on the `gene` field and fell back to `product`. But BV-BRC fills `gene` in for only some genomes, and whether it is filled depends on *when the genome was annotated*. The same `lptD` arrived as `lptD`, `lptD_1` and blank. The result was columns that were really annotation batch labels, and they were strong: "has ftsI" alone predicted meropenem resistance 47.7% versus 8.4%. What gave it away was that `ftsI` showed up in 83% of genomes, and `ftsI` is cell division. A *Klebsiella* missing it is dead. It was not a quality problem either; contigs, genome length and CheckM completeness are identical in both halves. Keying on `product` instead put `ftsI` back at 99.8% and took the gene list from 2,015 to 810.

**I was choosing models on the test set.** Notebook 03 picked the best model per drug with `idxmax` on the test MCC. The moment the test set decides something it stops being a test set. Selection now happens on validation. The scores barely moved, which is the point: it was not buying anything, it was just wrong.

**The explanations pointed at the wrong genes.** The top "reason" a genome was carbapenem-resistant came out as an RND efflux pump that the susceptible genomes carry too. A gene nearly everything has pushes every genome the same way, so it explains nothing about one of them. SHAP fixed it for the tree models, and for the linear one the fix was subtracting how common each gene is (which is what linear SHAP is anyway).

**The agent contradicted its own prediction.** First live run: the model called a genome Susceptible to meropenem, and the LLM cheerfully explained why OXA-48 makes it resistant. The gene list handed to the LLM was always the resistance-pushing one regardless of which way the model actually went. Now the prompt reads the direction first, and a separate check flags the conflict. That one matters, because a false Susceptible is the way to be wrong that actually hurts somebody.

**My drug-to-mechanism list had KPC in the wrong place.** Found by the disagreement notebook, described above. Carbapenemases break ceftazidime too, and my list did not know that.

**It segfaulted on startup with no error.** Exit 139, nothing printed. torch and XGBoost each ship their own `libomp`, and on macOS loading torch first makes unpickling an XGBoost model crash. One line fixes it: `import xgboost` before the LangChain imports.

## Limitations

- **Research only.** This is public data and I have never validated it on a real isolate. It is nowhere near anything clinical.
- Presence/absence cannot see point mutations, gene disruption or expression changes. That is the whole colistin problem, and it also limits quinolone resistance, where `gyrA` mutations matter as much as acquired genes.
- 339 of the 810 catalog entries do not record which antibiotic the gene acts on, so the agent abstains more often than it should. The catalog is the bottleneck, not the model.
- `DRUG_WORDS` in `main.py` is the only biology I typed out by hand. It is just drug-to-class (meropenem is a carbapenem, colistin is polymyxin E) and anyone can check it, but it is not a validated mapping.
- The lineage groups are k-means on gene presence. Real MLST sequence types would be better.
- CLSI and EUCAST disagree by about 19 points on what counts as resistant, and both are mixed together here.
- I only did one species. None of it transfers to *E. coli* or *Pseudomonas* without retraining.

## To do

- a lineage-corrected association test (pyseer) instead of plain Fisher, so the disagreement analysis is worth quoting
- porin loss: `ompK35` and `ompK36` going missing causes resistance, so it should be tested as an absence, not a presence
- check whether CLSI vs EUCAST is leaking into the predictions
- real MLST sequence types instead of k-means lineages
- a Streamlit version, same logic as `main.py`
