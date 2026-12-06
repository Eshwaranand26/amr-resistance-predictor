#1. load the feature table that notebook 02 built
#2. split the genomes exactly like notebook 03 did(same seed,so the numbers line up)
#3. for each drug train all 3 models and keep the one with the best VALIDATION score
#4. tune the cut-off on validation too,then score it on test and on a lineage split
#5. save one pickle per drug:model + gene names + cut-off + the honest score
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, f1_score
from xgboost import XGBClassifier


# -------------------- Setup --------------------
IN_FILE = "data/features_all.csv"
OUT_DIR = "models"
RANDOM_STATE = 42

#60/20/20.validation is for choosing the model and the cut-off,test is only ever read at the end
VAL_TEST_FRACTION = 0.4

#klebsiella spreads as clones,so an outbreak puts near identical genomes in the data.
#grouping them and keeping whole groups on one side is the same idea as a scaffold split
N_LINEAGES = 60


# -------------------- Data --------------------
#genome_id as a string or 573.20060 and 573.2006 collapse into one genome
data = pd.read_csv(IN_FILE, dtype = {"genome_id": str})
GENE_COLS = [c for c in data.columns if c not in ("genome_id", "antibiotic", "label")]

#the split is by GENOME and the same split is reused for every drug.a genome is tested
#against several drugs,so splitting rows would put the same bug in train for one drug
#and test for another,and the score would be fiction
all_genomes = sorted(data["genome_id"].unique())
train_g, temp_g = train_test_split(all_genomes, test_size = VAL_TEST_FRACTION, random_state = RANDOM_STATE)
val_g, test_g = train_test_split(temp_g, test_size = 0.5, random_state = RANDOM_STATE)
train_g, val_g, test_g = set(train_g), set(val_g), set(test_g)

#never trust a split,check it
assert not (train_g & val_g) and not (train_g & test_g) and not (val_g & test_g)

#lineage groups,for the honest score
profiles = data.drop_duplicates("genome_id").set_index("genome_id")[GENE_COLS]
km = MiniBatchKMeans(n_clusters = N_LINEAGES, random_state = RANDOM_STATE, n_init = 10, batch_size = 512)
lineage = pd.Series(km.fit_predict(profiles.values), index = profiles.index)
lin_train, lin_test = train_test_split(sorted(lineage.unique()), test_size = 0.3, random_state = RANDOM_STATE)
lin_train_g = set(lineage[lineage.isin(lin_train)].index)
lin_test_g = set(lineage[lineage.isin(lin_test)].index)


def get_data(drug, genome_set):
    """Rows for one drug,restricted to one set of genomes"""
    sub = data[(data["antibiotic"] == drug) & (data["genome_id"].isin(genome_set))]
    return sub[GENE_COLS], (sub["label"] == "R").astype(int)


# -------------------- Models --------------------
def make_models(y_train):
    """The three candidates,all told that the rare class costs more to get wrong"""
    #xgboost has no class_weight,it wants the ratio of the two classes instead
    ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    return {
        "LogisticRegression": LogisticRegression(max_iter = 3000, class_weight = "balanced",
                                                 random_state = RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators = 400, min_samples_leaf = 2,
                                               class_weight = "balanced", random_state = RANDOM_STATE, n_jobs = -1),
        "XGBoost": XGBClassifier(n_estimators = 400, max_depth = 5, learning_rate = 0.08,
                                 subsample = 0.8, colsample_bytree = 0.8, scale_pos_weight = ratio,
                                 eval_metric = "logloss", random_state = RANDOM_STATE, n_jobs = -1),
    }


def pick_threshold(model, X_val, y_val):
    """Choose the cut-off on validation.reading the test set here would make the test score meaningless"""
    probs = model.predict_proba(X_val)[:, 1]
    best_t, best_mcc = 0.5, -2
    for t in np.arange(0.05, 0.96, 0.05):
        m = matthews_corrcoef(y_val, (probs >= t).astype(int))
        if m > best_mcc:
            best_mcc, best_t = m, t
    return best_t, best_mcc


def score(y_true, y_pred):
    return {"bal_acc": balanced_accuracy_score(y_true, y_pred),
            "mcc": matthews_corrcoef(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average = "macro")}


# -------------------- Train --------------------
os.makedirs(OUT_DIR, exist_ok = True)

print(f"train {len(train_g)} genomes   val {len(val_g)}   test {len(test_g)}")
print(f"{len(GENE_COLS)} genes,{data['antibiotic'].nunique()} drugs")
print("-"*78)

summary = []

for drug in sorted(data["antibiotic"].unique()):
    X_tr, y_tr = get_data(drug, train_g)
    X_va, y_va = get_data(drug, val_g)
    X_te, y_te = get_data(drug, test_g)

    #train all three,keep the best on VALIDATION.choosing on the test score instead is
    #the mistake from my old notebooks:the test set stops being a test set the moment
    #u use it to make a decision
    best_name, best_model, best_t, best_val = None, None, 0.5, -2
    for name, model in make_models(y_tr).items():
        model.fit(X_tr, y_tr)
        t, val_mcc = pick_threshold(model, X_va, y_va)
        print(f"{drug:<32}{name:<20} val mcc {val_mcc:.3f}")
        if val_mcc > best_val:
            best_name, best_model, best_t, best_val = name, model, t, val_mcc

    #only now,once everything is decided,look at the test set
    test_s = score(y_te, (best_model.predict_proba(X_te)[:, 1] >= best_t).astype(int))

    #and the honest number:trained and tested on lineages that never meet
    Xa, ya = get_data(drug, lin_train_g)
    Xb, yb = get_data(drug, lin_test_g)
    lin_model = make_models(ya)[best_name]
    lin_model.fit(Xa, ya)
    lin_s = score(yb, (lin_model.predict_proba(Xb)[:, 1] >= best_t).astype(int))

    print(f"{drug:<32}-> {best_name}  cut-off {best_t:.2f}  test mcc {test_s['mcc']:.3f}  lineage mcc {lin_s['mcc']:.3f}")
    print("-"*78)

    safe = drug.replace("/", "_").replace(" ", "_")
    with open(f"{OUT_DIR}/{safe}.pkl", "wb") as f:
        pickle.dump({"drug": drug,
                     "model": best_model,
                     "model_name": best_name,
                     "feature_names": GENE_COLS,
                     "threshold": best_t,
                     "mcc_val": best_val,
                     "mcc_test": test_s["mcc"],
                     #the number to quote.the test one is flattered by clonal genomes
                     "mcc_lineage": lin_s["mcc"],
                     "bal_acc_lineage": lin_s["bal_acc"],
                     "n_train": len(y_tr),
                     "percent_resistant": float(y_tr.mean())}, f)

    summary.append({"drug": drug, "model": best_name, "threshold": best_t,
                    "mcc_val": best_val, "mcc_test": test_s["mcc"], "mcc_lineage": lin_s["mcc"]})

summary = pd.DataFrame(summary)
summary.to_csv(f"{OUT_DIR}/summary.csv", index = False)
print(summary.round(3).to_string(index = False))
print(f"\nsaved {len(summary)} models to {OUT_DIR}/")
