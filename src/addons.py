"""
addons.py includes 3 addons that are used as additional benchmarks for my model. 
1. TTN vs the curator's rule, which compares my model to whether the TTN nonsense variant to the typical rules used (A-band, PSI scores > 0.9)
2. Hard variants. Checks to see how well the model does on hard variants that were VUS or conflicting in ClinVar in 2020 or 2023 
   and have a clear label now. 
3. Dated VUS recheck. The VUS scores committed to GitHub on November 6, 2026 were compared with ClinVar on _____ to check how
   the model did on the VUS variants with reclassifications.
"""
import os
import time
import numpy as np
import pandas as pd
import requests

import Revel_cadd_alphamissense_bench as bench

# Pathways, with the current location, the path of the data being saved, and eutils
HERE = os.path.dirname(os.path.abspath(__file__))
EXTERNAL = os.path.join(HERE, "..", "data", "external")
ARCHIVE = os.path.join(EXTERNAL, "clinvar_archive")
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


# Returns the unique ID for each variant, including chromosome number, position, reference base, and alternate base.
def keys_of(df):
    return df["chrom"].astype(str) + ":" + df["pos"].astype(int).astype(str) + df["ref"] + ">" + df["alt"]

# Assigns the cross-validation benignity and pathogenic prediction scores for each variant in a gene-consequence group.
# Returns 1 minus the probability of being benign because the saved cv predictions hold the chance of benigity.
def cv_rows(cv_preds):
    return cv_preds.assign(model = 1 - cv_preds["p_benign"], cell = cv_preds["gene"] + "/" + cv_preds["consequence"])

# Compares two scores (like model and PSI), using AUC-ROC scores to create a verdict
def compare(rows, score_a, score_b, title, by_cell = False, n_boot = 1000):

    # Calculates the AUC-ROC score for each variant group consisting of the same gene and consequence with by_cell = True,
    # using fold_auc().
    a, b = bench.fold_auc(rows, score_a, by_cell = by_cell), bench.fold_auc(rows, score_b, by_cell = by_cell)

    # 95% confidence interval through paired_bootstrap(), and creates a verdict to determine if the model did better or 
    # worse than the PSI scores 
    low, high = bench.paired_bootstrap(rows, score_a, score_b, by_cell = by_cell, n_boot = n_boot)
    verdict = "model is better" if low > 0 else ("model is worse" if high < 0 else "model ties")

    # Finds the number of pathogenic and benign variants, dropping duplicate variants, and taking the rows.
    n_path = rows.loc[rows["label"] != "Benign", ["chrom", "pos", "ref", "alt"]].drop_duplicates().shape[0]
    n_ben = rows.loc[rows["label"] == "Benign", ["chrom", "pos", "ref", "alt"]].drop_duplicates().shape[0]

    print(f"{title}: {score_a} {a:.3f} vs {score_b} {b:.3f}, difference {a-b:+.3f} [{low:+.3f}, {high:+.3f}], meaning that the {verdict}.")
    print(f"There were {n_path} pathogenic variants and {n_ben} benign variants.")

    # Returns important data
    return {"comparison": title, "a": score_a, "auc_a": a, "b": score_b, "auc_b": b, "diff": a - b,
            "ci_low": low, "ci_high": high, "verdict": verdict, "pathogenic": n_path, "benign": n_ben}

def ttn_vs_curator_rule(matched, setup, cv_preds, n_boot = 1000):

    # Nonsense TTN variants specifically to compare my model with PSI on these TTN stop codons
    rows = cv_rows(cv_preds)
    rows = rows[rows["cell"] == "TTN/nonsense"].copy()

    # Gets the 49 raw feature values
    raw = setup["raw"](matched)

    # Uses PSI scores and checks if A-band is the TTN region, where most TTN disease are found
    lookup = pd.DataFrame({"key": keys_of(matched), "psi": raw["ttn_psi_dcm"].to_numpy(), "a_band": raw["ttn_A-band"].to_numpy()})

    # Ensures there is one lookup per row/variant
    rows = rows.assign(key = keys_of(rows)).merge(lookup.drop_duplicates("key"), on = "key", how = "left")
    assert rows["psi"].notna().all(), "a TTN stop codon is missing its exon usage"

    # Table that will be compared with my model, "1" if PSI score >= 0.9 and "1" if in a_band
    rows["rule"] = ((rows["psi"] >= 0.9) | (rows["a_band"] > 0)).astype(float)

    # Calls the compare function, to compare the score between the curators rule (PSI and A-band location) and my model
    out = [compare(rows, "model", "psi", "TTN stop codons, model vs exon usage (PSI)", n_boot = n_boot),
           compare(rows, "model", "rule", "TTN stop codons, model vs PSI (>0.9) or A-band location", n_boot = n_boot)]
    return pd.DataFrame(out)

# Dictionary for the archived files, most important columns, and correct genes
ARCHIVE_FILES = {"2020-01": "variant_summary_2020-01.txt.gz", "2023-01": "variant_summary_2023-01.txt.gz"}
OLD_COLS = ["GeneSymbol", "Type", "ClinicalSignificance", "Assembly", "Chromosome", "Start", "ReferenceAllele",
            "AlternateAllele", "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF"]

# Uses semicolons as separation, so I don’t accidentally use “MYH7B” or similar named variants.
OUR_GENES = r"(^|;)(MYH7|MYBPC3|TTN)(;|$)"

# Searches for the SNV variants, and retrieves information about that variant
def read_archive(release):

    # Glues the path together, to read the file
    path = os.path.join(ARCHIVE, ARCHIVE_FILES[release])
    assert os.path.exists(path), f"Missing {path}, not downloaded."

    parts = []

    # Reads TSVs 200,000 rows at a time, filtering only for OLD_COLS
    for chunk in pd.read_csv(path, sep = "\t", dtype = str, usecols = lambda c: c in OLD_COLS, chunksize = 200_000):

        # Keeps rows with the right gene name, genomic assembly, and are only SNV variants 
        keep = (chunk["GeneSymbol"].str.contains(OUR_GENES, na = False) & (chunk["Assembly"] == "GRCh38")
                & (chunk["Type"] == "single nucleotide variant"))
        parts.append(chunk[keep])

    # Concatenates all the individual tables formed into one, assigns start, reference base, and alternate base
    old = pd.concat(parts, ignore_index = True)
    old = old.assign(pos = old["Start"], ref = old["ReferenceAllele"], alt = old["AlternateAllele"])

    # Makes sure the position is a real number, that the reference base is a DNA base, and alternate base is a DNA base
    ok = old["pos"].str.isdigit() & old["ref"].isin(list("ACGT")) & old["alt"].isin(list("ACGT"))

    # Finds the base of the position and the alternate base, either through VCF posiions or "Reference/Alternate"
    old = old[ok].copy()
    if "PositionVCF" in old.columns:
        old = old.assign(pos = old["PositionVCF"], ref = old["ReferenceAlleleVCF"], alt = old["AlternateAlleleVCF"])
    else:
        old = old.assign(pos = old["Start"], ref = old["ReferenceAllele"], alt = old["AlternateAllele"])

    # Sees if the "ClinicalSignificance" column includes "uncertain" or "conflicting", and returns the data
    old["uncertain"] = old["ClinicalSignificance"].str.contains("Uncertain significance|Conflicting", case = False, na = False)
    return old[["chrom", "pos", "ref", "alt", "ClinicalSignificance", "uncertain", "release"]]

# Finds the hard variants (uncertain or conflicting) for both 2020 and 2023, after reading all variants
def find_hard(cv_preds):

    # Reads the VUS variants for 2020 and 2023, marking "uncertain" variants
    old = pd.concat([read_archive(r) for r in ARCHIVE_FILES], ignore_index = True)
    unsure_keys = set(keys_of(old[old["uncertain"]]))

    # Calls on cv_rows() for probability of benign vs pathogenic and keys_of() for variant IDs.
    # Rather than accessing the trained model directly, I used previously saved predictions from 5-fold cross-validation, making 
    # sure that each variant was evaluated by a model that had not been trained on it.
    rows = cv_rows(cv_preds)
    rows["key"] = keys_of(rows)

    # Tests specifically on pathogenic variants
    rows["hard"] = rows["key"].isin(unsure_keys) & (rows["label"] != "Benign")
    
    return rows, old