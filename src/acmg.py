"""
acmg.py turns my model's score into ACMG evidence points for each gene/consequence cell, using the ClinGen PP3/BP4 
likelihood-ratio thresholds. Then, it applies those thresholds to my 4,176 real ClinVar VUS variants, to see how many 
variants gain reclassification evidence.
"""

import os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rng = np.random.default_rng(0)
N_BOOT = 2000 # The amount of resamples in an interval
MIN_N = 25 

# ClinGen likelihood-ratio (sensitivity/false positive rate) thresholds and the ACMG points each tier is worth
TIERS = [("PP3_VeryStrong", 8, 1124.0), ("PP3_Strong", 4, 33.53),
         ("PP3_Moderate", 2, 5.790), ("PP3_Supporting", 1, 2.406)]
BTIERS = [("BP4_VeryStrong", -8, 1 / 1124.0), ("BP4_Strong", -4, 1 / 33.53),
          ("BP4_Moderate", -2, 1 / 5.790), ("BP4_Supporting", -1, 1 / 2.406)]

CELLS = [("TTN stop codons", "TTN", "nonsense"),
         ("MYBPC3 splice region", "MYBPC3", "noncoding"),
         ("MYH7 missense", "MYH7", "missense"),
         ("MYBPC3 missense", "MYBPC3", "missense")]

# Steps of 0.02 to give candidates for both pathogenic and benign variants
PATH_GRID = np.round(np.arange(0.50, 0.99, 0.02), 2)
BEN_GRID = np.round(np.arange(0.02, 0.50, 0.02), 2)

# Loading the predictions, setting the paths, and getting the keys
def load(per_variant = True):
    d = pd.read_csv(os.path.join(ROOT, "results", "cv_predictions.csv"), low_memory = False)
    d["score"] = 1.0 - d.p_benign
    d["path"] = (d.label != "Benign").astype(int)
    if per_variant:
        keys = ["chrom", "pos", "ref", "alt", "gene", "consequence", "label", "path"]
        d = d.groupby(keys, as_index = False)["score"].mean() # Averaged across the three models
    return d

# Likelihood ratio for the score with a 95% bootstrap interval
def lr(s, y, thr, direction, B = N_BOOT):

    # Array of the model scores and actual labels
    s, y = np.asarray(s, float), np.asarray(y, int)

    # Variant is hit if it is at least the threshold for pathogenic variants, else it gets hit for being at least below 
    # the threshold
    def once(s, y):
        hit = (s >= thr) if direction == "path" else (s <= thr)
        npos, nneg = max((y == 1).sum(), 1), max((y == 0).sum(), 1)

        # Sensitivity and false positive rate
        sens = (hit & (y == 1)).sum() / npos
        fpr = (hit & (y == 0)).sum() / nneg

        if fpr == 0:
            return np.inf if sens > 0 else np.nan
        return sens / fpr

    # Bootstrap sample, with a 95% confidence interval
    point = once(s, y)
    draws = []
    for _ in range(B):
        i = rng.integers(0, len(s), len(s))
        draws.append(once(s[i], y[i]))
    lo, hi = np.percentile(draws, [2.5, 97.5])

    # Returns the confidence interval (from bootstrap) and the number of pathogenic and benign variants passing the threshold
    hit = (s >= thr) if direction == "path" else (s <= thr)
    return point, lo, hi, int((hit & (y == 1)).sum()), int((hit & (y == 0)).sum())

# Uses the proper ACMG tier table, testing benign and pathogenic variants with PP3 and BP4 evidence levels
def best_tier(s, y, direction):
 
    grid = PATH_GRID if direction == "path" else BEN_GRID
    table = TIERS if direction == "path" else BTIERS
    best = None

    # Calls lr() for each threshold, ensuring that there are atleast 25 vairants and the confidence interval could be calculated
    for thr in grid:
        point, lo, hi, n_p, n_b = lr(s, y, thr, direction)
        if n_p + n_b < MIN_N or not np.isfinite(lo):
            continue
        tier = None

        # For each variant in the table, get the tier if the low end of the ci beats the cutoff (pathogenic) or the 
        # high end is lower than the cutoff. This is the pessimistic way.
        for name, pts, cut in table:
            if (direction == "path" and lo >= cut) or (direction == "ben" and hi <= cut):
                tier = (name, pts)
                break
        if tier is None:
            continue

        # Finds the best possible tier for a variant and stores it
        if best is None or abs(tier[1]) > abs(best["points"]):
            best = {"tier": tier[0], "points": tier[1], "threshold": thr,
                    "LR": point, "lo": lo, "hi": hi, "n_path": n_p, "n_benign": n_b}
    return best

# Calibrates every cell and returns one row per cell with its two tiers.
def run(per_variant = True):

    # Categorizes the variants into different cells, and gets the score for each cell
    d = load(per_variant)
    rows = []
    for label, gene, cons in CELLS:
        cell = d[(d.gene == gene) & (d.consequence == cons)]
        s, y = cell.score.to_numpy(), cell.path.to_numpy()
        out = {"cell": label, "n": len(cell)}

        # Calculates the best tier for each variant in the cell, and outputs nan, 0, and indeterminate for when not possible
        for direction, prefix in [("path", "PP3"), ("ben", "BP4")]:
            b = best_tier(s, y, direction)
            if b is None:
                out[prefix] = "Indeterminate"
                out[prefix + "_thr"] = np.nan
                out[prefix + "_LR"] = np.nan
                out[prefix + "_CI"] = ""
                out[prefix + "_pts"] = 0
                out[prefix + "_n"] = 0
            else:
                out[prefix] = b["tier"]
                out[prefix + "_thr"] = b["threshold"]
                out[prefix + "_LR"] = round(b["LR"], 2)
                out[prefix + "_CI"] = f"[{b['lo']:.2f}, {b['hi']:.2f}]"
                out[prefix + "_pts"] = b["points"]
                out[prefix + "_n"] = b["n_path"] + b["n_benign"]

        # Calculates the coverage and coverage percent of the variants receiving qualifying evidence, and makes a data frame
        out["covered"] = out["PP3_n"] + out["BP4_n"]
        out["coverage_pct"] = round(100 * out["covered"] / max(len(cell), 1), 1)
        rows.append(out)
    return pd.DataFrame(rows)

# Applies the calibrated thresholds to the real ClinVar VUS data I have and counts how many get new evidence
def vus_coverage(tiers):

    v = pd.read_csv(os.path.join(ROOT, "results", "vus_scores.csv"), low_memory = False)
    rows = []

    # For each label, gene, and consequence, finds variants that have a tier, and appends the # and percent
    for label, gene, cons in CELLS:
        t = tiers[tiers.cell == label].iloc[0]
        cell = v[(v.gene == gene) & (v.consequence == cons)]
        up = int((cell.score >= t.PP3_thr).sum()) if pd.notna(t.PP3_thr) else 0
        dn = int((cell.score <= t.BP4_thr).sum()) if pd.notna(t.BP4_thr) else 0
        rows.append({"cell": label, "VUS": len(cell), "toward_pathogenic": up,
                     "toward_benign": dn, "graded": up + dn,
                     "pct": round(100 * (up + dn) / max(len(cell), 1), 1)})

    # Totalling up the results
    out = pd.DataFrame(rows)
    out.loc[len(out)] = {"cell": "TOTAL", "VUS": out.VUS.sum(),
                         "toward_pathogenic": out.toward_pathogenic.sum(),
                         "toward_benign": out.toward_benign.sum(),
                         "graded": out.graded.sum(),
                         "pct": round(100 * out.graded.sum() / out.VUS.sum(), 1)}
    return out


if __name__ == "__main__":
    fixed = run(per_variant = True)
    naive = run(per_variant = False)
    cols = ["cell", "n", "PP3", "PP3_thr", "PP3_LR", "PP3_CI",
            "BP4", "BP4_thr", "BP4_LR", "BP4_CI", "coverage_pct"]
    print("\n=== ONE ROW PER VARIANT (correct) ===")
    print(fixed[cols].to_string(index = False))
    print("\n=== ONE ROW PER CV SEED (triple-counted, for comparison only) ===")
    print(naive[cols].to_string(index = False))
    vus = vus_coverage(fixed)
    print("\n=== THE 4,176 REAL ClinVar VUS ===")
    print(vus.to_string(index = False))
    fixed.to_csv(os.path.join(ROOT, "results", "poster", "acmg_tiers.csv"), index = False)
    vus.to_csv(os.path.join(ROOT, "results", "poster", "acmg_vus.csv"), index = False)
    print("\nsaved acmg_tiers.csv and acmg_vus.csv")