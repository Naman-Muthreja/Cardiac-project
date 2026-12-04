"""
Retrieves all the data needed in order for the figure construction for the poster to be accurate
"""
import os
import re
import numpy as np
import pandas as pd
import torch
import explain as E
import case_study as cs
from explain import encode_dataset
from train import make_regions_split, block_folds
from model_extra_features import build

OUT = os.path.join("results", "poster")
os.makedirs(OUT, exist_ok = True)

# Builds a chrom:pos ref>alt name for each variant
def key(df):
    return df["chrom"].astype(str) + ":" + df["pos"].astype(int).astype(str) + df["ref"] + ">" + df["alt"]

# Loads the data, the 3 final models, the typical-benign baselines and the feature names (shared by every table)
def setup():

     # Reads the matched CSV of 1:1 pathogenic and benign variants, and sets up the features and final models
     matched = pd.read_csv("data/processed/matched_seed42.csv")
     s = E.final_setup(matched)
     models = E.load_final_models(matched, s)

     # Turns the model into evaluation mode to turn off dropout and batch normalization
     for m in models:
         m.eval()     

     # Gets the typical benign variant of my data, and the list of 49 feature names
     typical = E.typical_benign(s["F_fit"], s["fit_df"])
     names = list(s["raw"](s["test_df"]).columns)
     return matched, s, models, typical, names


# Constructs the two tables I will be using for my poster on the R403 variant in MYH7, which has great clinical significance 
# because it was the first ever MYH7 mutation to have been found to cause HCM
def r403q_tables(s, models, typical):

     # Gets all the test variants, the finds the positiion of the variant by using its key
     test = s["test_df"].reset_index(drop = True)
     i = int(np.where(key(test) == "14:23429278C>T")[0][0])

     # Uses the position to retrieve the specific variant, and then gets the one-hot encoded DNA and raw features, as well
     # as the baselines for those metrics
     row = test.iloc[[i]].reset_index(drop = True)
     X, F = encode_dataset(row["sequence"].tolist()), s["F_test"][i:i + 1]
     x_mine, f_mine = E.baselines(row, F, typical)

     # Compares my custom IG baseline with the standard all-zeroes IG baseline
     letters = {}
     for name, xb, fb in [("mine", x_mine, f_mine), ("zeros", torch.zeros_like(X), torch.zeros_like(F))]:
        dna, feat, p, p0, delta = E.integrated_gradients(models, X, F, xb, fb, steps = 256, batch_size = 1)

        # In addition to calling my function and making the tensor of all-zeroes, I also compare the DNA attributions and 
        # where they concentrate.
        letters[name] = dna[0].abs().sum(dim = 0).numpy()

     pd.DataFrame({"offset": np.arange(-100, 101), **letters}).to_csv(f"{OUT}/r403q_letters.csv", index = False)
     pd.DataFrame({"sequence": row["sequence"], "ref_sequence": row["ref_sequence"]}).to_csv(f"{OUT}/r403q_window.csv", index = False)

     # Score at 65 evenly spaced points on the straight line from the baseline (alpha 0) to the variant (alpha 1)
     alphas = torch.linspace(0, 1, 65)

     # As alpha for IG increases, gets the score of the models using the difference from the baseline for both DNA and features
     with torch.no_grad():
        scores = [float(E.pathogenic_prob(models, x_mine + a * (X - x_mine), f_mine + a * (F - f_mine))) for a in alphas]

     # Makes a table of how the pathogenicity score changes as alpha increases
     pd.DataFrame({"alpha": alphas.numpy(), "score": scores}).to_csv(f"{OUT}/r403q_path.csv", index = False)

     # Saves the features and features baseline 
     np.save(f"{OUT}/r403q_features.npy", F.numpy()[0])
     np.save(f"{OUT}/r403q_features_baseline.npy", f_mine.numpy()[0])

# Runs IG on a set of variants and adds up the 49 feature credits into the 12 reason groups
def group_credits(models, df, F, typical, names):

     # Gets the IG score for each feature, then seperates them into the groups and adds up the IG scores per group
     ig, _ = E.explain(models, df.reset_index(drop = True), F, typical, names, steps = 64, batch_size = 32)
     groups = pd.DataFrame({g: ig[cols].sum(axis = 1) for g, cols in E.GROUPS.items()})
     groups.insert(0, "score", ig["score"].values)
     return groups

# Iterates over variants that the model never trained on
def heldout_groups(s, models, typical, names):
    parts = []
    for part in ["test", "demo"]:
         df = s[f"{part}_df"].reset_index(drop = True)

         # For these variants, calls on group_credits() for IG attributions, and inserts the true label (HCM, DCM, benign)
         # and gets the gene and consequence
         g = group_credits(models, df, s[f"F_{part}"], typical, names)
         g.insert(0, "label", df["label"].values)
         g.insert(0, "kind", (df["gene"] + "/" + df["consequence"]).values)
         parts.append(g)
    pd.concat(parts, ignore_index = True).to_csv(f"{OUT}/ig_heldout.csv", index = False)

# Dredits for one kind of variant across all labeled data, with the columns each figure needs
def kind_credits(s, models, typical, names, gene, consequence):
    parts = []

    # Iterating over each dataframe
    for part in ["fit", "test", "demo"]:

        # Resets indices, finds the location of the rows for each kind (gene and consequence), and builds a dataframe with included
        # rows matching each kind
        df = s[f"{part}_df"].reset_index(drop = True)
        rows = np.where(((df["gene"] == gene) & (df["consequence"] == consequence)).values)[0]
        sub = df.iloc[rows].reset_index(drop = True)

        # Calls on Integrated Gradients for the features, gets the raw features, and adds several columns to my g dataframe
        g = group_credits(models, sub, s[f"F_{part}"][rows], typical, names)
        raw = s["raw"](sub).reset_index(drop = True)
        g["label"], g["intron_dist"], g["intronic"] = sub["label"].values, raw["tx_intron_dist"].values, raw["tx_intronic"].values

        # For missense variants, gets the codon and new amino acid, for the visualization of of motor domain vs rod variants
        if consequence == "missense":
            g["codon"] = cs.codon_and_new_aa(sub)["codon"].values
        parts.append(g)

    # Gets the pd dataframe of everything in parts
    return pd.concat(parts, ignore_index = True)

# Which cross-validation fold each MYH7 variant is in, for genomic blocks vs a random split
def folds_table(matched):
    
    train_df, val_df, test_df, demo_df = make_regions_split(matched, seed = 49, verbose = False)
    data = pd.concat([train_df, val_df, test_df], ignore_index = True)

    # Compares two cross-validation methods: My genomic block splitting vs random selection of variants (old)
    data["fold"], near_edge = block_folds(data, n_folds = 5, seed = 0)
    data["random_fold"] = np.random.default_rng(0).integers(0, 5, len(data))

    # Gets the MYH7 gene and the fold and random fold values specifically, for the image
    data[data["gene"] == "MYH7"][["pos", "fold", "random_fold"]].to_csv(f"{OUT}/myh7_folds.csv", index = False)

# Held-out cross-validation scores (average of the 3 seeds) for MYH7 rod variants and TTN stop codons
def heldout_scores(matched):

    # Reads the cv_predictions csv, gets the pathogenicity score, and turns 3 scores per variant into 1 average labeled
    # by the variant's name
    cv = pd.read_csv("results/cv_predictions.csv")
    cv["score"] = 1 - cv["p_benign"]
    held = cv.assign(key = key(cv)).groupby("key")["score"].mean()

    # For MYH7 missense variants, attatches each score, and gets the new amino acid for the variants that have a score.
    # Also finds the variants that are in the rod, as well as rod_proline variants
    myh7 = matched[(matched["gene"] == "MYH7") & (matched["consequence"] == "missense")].copy()
    myh7["score"] = key(myh7).map(held)
    myh7 = cs.codon_and_new_aa(myh7[myh7["score"].notna()])
    myh7[myh7["in_rod"]][["codon", "label", "score", "rod_proline"]].to_csv(f"{OUT}/rod_scores.csv", index = False)

    # Finds all TTN genes, gets the pathogenicity score for each variant, and only keeps variants with a score
    ttn = build(matched).assign(key = key(matched).values, label = matched["label"].values, gene = matched["gene"].values)
    ttn = ttn[ttn["gene"] == "TTN"].copy()
    ttn["score"] = ttn["key"].map(held)
    ttn = ttn[ttn["score"].notna()]

    # Gets the span of the TTN protein covered (approximately one) and for each variant, subtracts the smallest value
    # and divides over the span
    ttn["x"] = ttn["tx_prot_TTN"]
    ttn[["x", "label", "score"]].to_csv(f"{OUT}/ttn_barcode.csv", index = False)

# Gets which of the 4,176 VUS got a confident call (> 0.9 and < 0.1) with no warnings
def vus_calls():
    v = pd.read_csv("results/vus_scores.csv")
    clean = v["warnings"].isna() | (v["warnings"].astype(str).str.strip() == "")
    v["call"] = np.where(clean & (v["score"] >= 0.9), "disease", np.where(clean & (v["score"] <= 0.1), "benign", "other"))
    v["kind"] = v["gene"] + "/" + v["consequence"]
    v[["kind", "score", "call"]].to_csv(f"{OUT}/vus_calls.csv", index = False)
    print(v["call"].value_counts().to_dict())

# Runs every table in order
def run_all():
    matched, s, models, typical, names = setup()
    r403q_tables(s, models, typical)
    heldout_groups(s, models, typical, names)
    kind_credits(s, models, typical, names, "MYH7", "missense").to_csv(f"{OUT}/myh7_credits.csv", index = False)
    kind_credits(s, models, typical, names, "MYBPC3", "noncoding").to_csv(f"{OUT}/mybpc3_splice.csv", index = False)
    folds_table(matched)
    heldout_scores(matched)
    vus_calls()
    print("Saved:", sorted(os.listdir(OUT)))
