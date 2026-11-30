"""
Baseline_test.py compares my Integrated Gradients baseline (reference DNA of a typical benign variant
# of the same gene and type) with the standard all-zero baseline, using the same final models and the same test variants
"""
import pandas as pd
import torch
import explain
from explain import encode_dataset

# Runs Integrated Gradients with one baseline and finds out what its explanations look like
def measure(models, X, F, x_base, f_base, gene_cols, steps):
    dna, feat, p, p0, delta = explain.integrated_gradients(models, X, F, x_base, f_base, steps = steps, batch_size = 32)

    # Finds the difference between the sum of the DNA credits and feature credits that I got and the difference in score between the 
    # baseline and variant. Gap should be around 0 to verify the Completeness Axiom.
    gap = (dna.sum(dim = (1, 2)) + feat.sum(dim = 1) - (p - p0)).abs()

    # Sums up the credit per letter of the DNA, and finds the IG credit at each of the 201 positions in the window
    total = dna.abs().sum(dim = (1, 2)) + feat.abs().sum(dim = 1)
    per_letter = dna.abs().sum(dim = 1)

    # Gets several results for a variant with that IG baseline
    result = {"largest completeness gap": round(gap.max().item(), 4),
              "Lowest baseline score": round(p0.min().item(), 2),
              "Highest baseline score": round(p0.max().item(), 2),
              "credit on gene and variant type": round((feat[:, gene_cols].abs().sum(dim = 1) / total).mean().item(), 3),
              "DNA credit on the changed letter": round(torch.nanmean(per_letter[:, 100] / per_letter.sum(dim = 1)).item(), 3),
              "DNA share of all credit": round((dna.abs().sum(dim = (1, 2)) / total).mean().item(), 3)}
    
    return result, feat

# Compares the two baselines (My typical benign one vs the all zeros default)
def compare(matched):

    # Final setup of the features, dfs, etc, and final models
    setup = explain.final_setup(matched)
    models = explain.load_final_models(matched, setup)

    # Sets the model in eval mode
    for m in models:
        m.eval()

    # Sets up the test dataframe of variants and their features
    df, F = setup["test_df"], setup["F_test"]

    # One-hot encodes the data, gets the 49 feature names in column order, and for each name in the "Gene and variant type"
    # group, find its column number
    X = encode_dataset(df["sequence"].tolist())
    names = list(setup["raw"](df).columns)
    gene_cols = [names.index(c) for c in explain.GROUPS["Gene and variant type"]]

    # Finds the two baselines, using explain.typical_benign() to get the typical benign variant, explain.baselines() for my baseline,
    # and a tensor of zeroes to represent the typical off-the-shelf one.
    typical = explain.typical_benign(setup["F_fit"], setup["fit_df"])
    x_mine, f_mine = explain.baselines(df, F, typical)
    x_zero, f_zero = torch.zeros_like(X), torch.zeros_like(F)

    table = {}

    # For loop that iterates over my baseline and all zeros 
    for name, x_base, f_base in [("my baseline", x_mine, f_mine), ("all zeros", x_zero, f_zero)]:

        # Iterates over 64 steps, finds the largest completeness gap
        gap_64 = measure(models, X, F, x_base, f_base, gene_cols, steps = 64)[0]["largest completeness gap"]
        result, feat = measure(models, X, F, x_base, f_base, gene_cols, steps = 128)
        same_sign, r = explain.check_ablation(models, X, F, f_base, feat)
        table[name] = {"completeness gap at 64 steps": gap_64, **result, "ablation sign agreement": round(same_sign, 3)}
    return pd.DataFrame(table)