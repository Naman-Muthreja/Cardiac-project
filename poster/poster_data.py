import os
import re
import numpy as np
import pandas as pd
import torch
import explain as E
import case_study as CS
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

