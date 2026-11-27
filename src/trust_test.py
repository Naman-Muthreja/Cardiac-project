"""
trust_test.py checks whether the report's warnings mark the calls a doctor should not trust.
T1 uses the held-out cross-validation predictions, meaning that every variant was scored by models that never trained on it.
A clean call is a confident score (90% or more, or 10% or less) with none of the warnings below.
"""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
import Revel_cadd_alphamissense_bench as bench
from train import make_regions_split, block_folds
from model_extra_features import build

# The report's warnings that can be checked on cross-validation scores
WARNINGS = ["Unfamiliar region", "Few training variants", "Models disagree", "Other tools disagree",
            "Low reliability for this kind", "TTN high-use exon"]

# Turns chrom/pos/ref/alt into one ID per variant, like "11:47332146T>C"
def keys_of(df):
    return df["chrom"].astype(str) + ":" + df["pos"].astype(int).astype(str) + df["ref"] + ">" + df["alt"]

# "Other tools disagree" rule
def tools_disagree(score, revel, am, consequence):
    if consequence != "missense":
        return False
    classifications = [bench.describe("alphamissense", am) if am == am else "", bench.describe("revel", revel) if revel == revel else ""]

 
    # For variants my model classififies as pathogenic, searches for tools that classify it as benign.
    if score >= 0.7:
        return any(c.startswith(("BP4", "likely benign")) for c in classifications)
    # For variants my model classififes as benign, searches for tools that classify it as pathogenic. 
    if score <= 0.3:
        return any(c.startswith(("PP3", "likely pathogenic")) for c in classifications)
    
    return False

def cv_variants(cv, matched, tools, ctx):

    # Rebuilds the data like in cross-validation, stacking train, validate, and test together
    train_df, val_df, test_df, demo_df = make_regions_split(matched, seed = 49, verbose = False)
    data = pd.concat([train_df, val_df, test_df], ignore_index = True) 
    d_cell = (data["gene"] + "/" + data["consequence"]).to_numpy()
    d_pos, d_gene, d_key = data["pos"].to_numpy(), data["gene"].to_numpy(), keys_of(data).to_numpy()

    # Unfamiliar region, judged separately for every seed and fold 
    far = {}
    for seed in sorted(cv["cv_seed"].unique()):

        # Creates the 5 folds, for cross-validation, and iterates over those folds
        fold, near_edge = block_folds(data, n_folds = 5, seed = seed)
        for f in range(5):

            # The trained variants include all variants not being tested on (the current fold)
            trained = fold != f
            for i in np.where((fold == f) & ~near_edge)[0]:

                # Finds the same kind, gene, and the nearest variant of the same kind, to flag the "Unfamiliar region" warning
                same_kind = d_pos[trained & (d_cell == d_cell[i])]
                same_gene = d_pos[trained & (d_gene == d_gene[i])]
                nearest = np.abs(same_kind - d_pos[i]).min() if len(same_kind) else np.inf

                # Flags the warning if the nearest similar variant is greater than 3000 bases away or out of the boundaries of
                # what was seen by the model through training on the other 4 folds
                far[(seed, f, d_key[i])] = bool(nearest > 3000 or d_pos[i] < same_gene.min() or d_pos[i] > same_gene.max())

    # The 3 seeds' scores averaged, the spread, and how often the variant was unfamiliar
    cv = cv.assign(key = keys_of(cv), model = 1 - cv["p_benign"], cell = cv["gene"] + "/" + cv["consequence"])
    cv["far"] = [far[(s, f, k)] for s, f, k in zip(cv["cv_seed"], cv["fold"], cv["key"])]
    v = cv.groupby("key").agg(cell = ("cell", "first"), consequence = ("consequence", "first"), label = ("label", "first"),
                              score = ("model", "mean"), spread = ("model", lambda s: s.max() - s.min()),
                              n_models = ("model", "size"), far = ("far", "mean")).reset_index()

    # Heart use of the TTN exon (PSI) and the tool scores, matched by variant ID
    raw = build(matched).assign(key = keys_of(matched).to_numpy()).drop_duplicates("key").set_index("key")
    v["psi"] = v["key"].map(raw["ttn_psi_dcm"])
    v = v.merge(tools, on = "key", how = "left")

    # Gets all the warnings, with the same rules as the report
    found = []
    for r in v.itertuples():
        w = []
        if r.far >= 0.5: w.append("Unfamiliar region")
        if ctx["fit_counts"].get(r.cell, 0) < 30: w.append("Few training variants")
        if r.n_models == 3 and r.spread > 0.2: w.append("Models disagree")
        if tools_disagree(r.score, r.revel, r.alphamissense, r.consequence): w.append("Other tools disagree")
        if ctx["cell_auc"].get(r.cell, 1) < 0.7: w.append("Low reliability for this kind")
        if r.cell == "TTN/nonsense" and r.psi >= 0.9: w.append("TTN high-use exon")
        found.append("; ".join(w))
       
    v["warnings"] = found
    v["y"] = (v["label"] != "Benign").astype(int)
    return v

# Marks clean variants as variants with no warning and pathogenicity score > 0.9 or < 0.1 (meaning that the prediction
# is confident)
def mark_clean(df):
    df = df.copy()
    warned = df["warnings"].fillna("").apply(lambda s: any(w in s for w in WARNINGS))
    df["confident"] = (df["score"] >= 0.90) | (df["score"] <= 0.10)
    df["clean"] = df["confident"] & ~warned
    return df

def trust_summary(df, truth, label):

    # Clean variants are "clean", all other variants are "warned"
    df = mark_clean(df)
    conf = df[df["confident"]].copy()
    conf["right"] = (conf["score"] >= 0.90).astype(int) == conf[truth]
    clean, warned = conf[conf["clean"]], conf[~conf["clean"]]

    # Makes a table of the amount of correct variants for both clean and warned variants, and uses fisher_exact() to find the
    # probability that this table is naturally lopsided
    table = [[int(clean["right"].sum()), int((~clean["right"]).sum())], [int(warned["right"].sum()), int((~warned["right"]).sum())]]
    p = fisher_exact(table, alternative = "greater")[1]

    # Prints out all metrics found, with average scores for clean and warned
    print(f"{label}: clean calls {len(clean)}, right {clean['right'].sum()} (Average: {clean['right'].mean():.1%}) | "
          f"warned calls {len(warned)}, right {warned['right'].sum()} (Average: {warned['right'].mean():.1%}) | ")
    print(f"confident mistakes that had a warning: {(~warned['right']).sum()} of {(~conf['right']).sum()} | Fisher p = {p:.1e}")
    return conf
