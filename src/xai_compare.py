"""
xai_compare compares the Completeness Axiom scores across different frameworks, such as IG or KernelSHAP.
"""
# Imports
import os
import numpy as np, pandas as pd, torch
import explain
from explain import encode_dataset
from captum.attr import (IntegratedGradients, Lime, KernelShap,
                         FeatureAblation, InputXGradient, Saliency, NoiseTunnel)

# Setup
torch.manual_seed(0); np.random.seed(0)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
N_VARIANTS = None
N_STEPS    = 64 # m in IG formula

def compare(matched, n = N_VARIANTS, seed = 0):

    # Same setup and same 3 models that every other script uses
    setup = explain.final_setup(matched)
    models = explain.load_final_models(matched, setup)
    for m in models:
        m.eval()

    # Every test variant
    df, F = setup["test_df"].reset_index(drop = True), setup["F_test"]

    # One-hot DNA, and my own baseline (reference window + typical benign)
    X = encode_dataset(df["sequence"].tolist())
    typical = explain.typical_benign(setup["F_fit"], setup["fit_df"])
    x_base, f_base = explain.baselines(df, F, typical)

    # The 11 reason groups
    names = list(setup["raw"](df).columns)

    # Take all of the feature groups, build a row of all zeros, and add an index for each column
    feat_groups = [cols for g, cols in explain.GROUPS.items()
                   if g != "DNA sequence (CNN branch)"]
    m_feat = torch.zeros(1, F.shape[1], dtype = torch.long)
    for k, cols in enumerate(feat_groups):
        for c in cols:
            m_feat[0, names.index(c)] = k

    # Gives shape (1, 4, 201) for the DNA
    m_dna = torch.full((1,) + tuple(X.shape[1:]), len(feat_groups), dtype = torch.long)

    # Returns the pathogenicity probability returned by the average of my 3 models
    def fn(x, f):
        return explain.pathogenic_prob(models, x, f)

    # The different methods for explainability, all calculated on the same data
    methods = {
        "Integrated Gradients": lambda x, f, xb, fb: IntegratedGradients(fn).attribute(
            (x, f), baselines = (xb, fb), n_steps = N_STEPS, method = "riemann_middle"),
        "LIME": lambda x, f, xb, fb: Lime(fn).attribute(
            (x, f), baselines = (xb, fb), feature_mask = (m_dna, m_feat), n_samples = 200),
        "KernelSHAP": lambda x, f, xb, fb: KernelShap(fn).attribute(
            (x, f), baselines = (xb, fb), feature_mask = (m_dna, m_feat), n_samples = 200),
        "occlusion": lambda x, f, xb, fb: FeatureAblation(fn).attribute(
            (x, f), baselines = (xb, fb), feature_mask = (m_dna, m_feat)),
        "gradient x input": lambda x, f, xb, fb: InputXGradient(fn).attribute((x, f)),
        "SmoothGrad": lambda x, f, xb, fb: NoiseTunnel(Saliency(fn)).attribute(
            (x, f), nt_type = "smoothgrad", nt_samples = 32, stdevs = 0.1),
    }

    gaps = {k: [] for k in methods}

    # Processes 1 DNA sequence and 1 features layer a time
    for i in range(len(df)):
        x, f = X[i:i + 1].clone(), F[i:i + 1].clone()
        xb, fb = x_base[i:i + 1].clone(), f_base[i:i + 1].clone()

        # Calculates the difference between the baseline and variant for the model's score
        with torch.no_grad():
            moved = float(fn(x, f) - fn(xb, fb))

        # Tracks gradients in respect to input tensors
        x.requires_grad_(True)
        f.requires_grad_(True)

        # Appends the completeness gap for each name into "gaps"
        for name, run in methods.items():
            dna, feat = run(x, f, xb, fb)
            claimed = float(dna.detach().sum() + feat.detach().sum())
            gaps[name].append(abs(claimed - moved))

        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(df)}", flush = True)

    # Reports the method, median, and largest gap, and puts the results
    out = pd.DataFrame([{"method": k,
                         "median gap": np.median(v),
                         "largest gap": np.max(v)}
                        for k, v in gaps.items()]).sort_values("median gap")
    out.to_csv(os.path.join(ROOT, "results", "poster", "xai_compare.csv"), index = False)
    return out

if __name__ == "__main__":
    matched = pd.read_csv(os.path.join(ROOT, "data", "processed", "matched_seed42.csv"))
    print(compare(matched).to_string(index = False))