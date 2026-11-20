"""
case_study.py studies changes to proline in the MYH7 coiled-coil rod (codons 839-1935).
The rod, which is one long alpha helix with another helix, is held together by a repeating pattern of hydrophobic amino acids 
that forms a "zipper" between the two helices. Proline breaks alpha helices, so a change to proline can result in a kink in the rod. 
Kinked rods can pack poorly into thick filaments, resulting in impaired muscle contraction.
I wanted to see whether my model picked up on this, by checking:
1. How often rod-proline changes appear in HCM variants vs benign ones,
2. Whether the model scores the rod-proline VUS variants higher than other MYH7 VUS variants,
3. What the reports for these VUS show.
"""
import os
import numpy as np
import report
import pandas as pd
from scipy.stats import fisher_exact
from model_extra_features import annotate, load_transcripts

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")

# Myosin rod is from codon 839 to codon 1935
ROD = (839, 1935)

# Codon and alternate amino acid are found
def codon_and_new_aa(df):

    # Loads genomic transcripts, and finds the reference and alternate amino acids
    transcripts = load_transcripts()
    ann = annotate(df)

    # Gets the codon number by finding the letter number for a position, then dividing by 3 and adding 1.
    # Also saves reference and alternate amino acids
    codons = [transcripts[g].coding_index.get(int(p)) for g, p in zip(df["gene"], df["pos"])]
    df = df.assign(codon = [c // 3 + 1 if c is not None else None for c in codons],
                   ref_aa = ann["ref_aa"].to_numpy(), alt_aa = ann["alt_aa"].to_numpy())

    # Rod_proline is a label assigned when the variant  has codons inside of the rod (between its codons), with the alternate amino
    # acid being Proline.
    df["rod_proline"] = ((df["gene"] == "MYH7") & df["codon"].between(*ROD) & (df["alt_aa"] == "P") & (df["ref_aa"] != "P"))

    # Checks if a variant is inside the rod
    df["in_rod"] = (df["gene"] == "MYH7") & df["codon"].between(*ROD)
    return df

# Finds the number of variants in the myosin rod, and alternate amino acid is Proline.
def rod_proline_counts(matched, h2_path = os.path.join(RESULTS, "h2_variants.csv")):

    # Reads the h2_variants csv file, which contains all held-out missense variants.
    source = pd.read_csv(h2_path) if os.path.exists(h2_path) else matched

    # Copys the dataframe for only MYH7 variants and consequence as missense
    d = source[(source["gene"] == "MYH7")].copy()
    if "consequence" in d:
        d = d[d["consequence"] == "missense"]

    # Drops duplicate rows with the same variant information
    rows = matched.drop_duplicates(["chrom", "pos", "ref", "alt"]).set_index(["chrom", "pos", "ref", "alt"])

    # Joins with ref_sequence too (for the full sequence DNA)
    d = d.join(rows[["ref_sequence"]], on = ["chrom", "pos", "ref", "alt"]) if "ref_sequence" not in d else d
    
    # Returns df, including whether the variant is inside the rod
    d = codon_and_new_aa(d)
    rod = d[d["in_rod"]]

    # Labels of HCM and Benign; counts of each
    hcm, benign = rod[rod["label"] != "Benign"], rod[rod["label"] == "Benign"]
    a, b = int(hcm["rod_proline"].sum()), int(benign["rod_proline"].sum())

    # Performs Fisher's exact test to determine whether proline substitutions occur at a higher proportion 
    # in HCM variants than in benign variants within the MYH7 rod
    odds, p = fisher_exact([[a, len(hcm) - a], [b, len(benign) - b]], alternative = "greater")

    print(f"MYH7 rod missense: {a} of {len(hcm)} HCM variants change to proline, vs {b} of {len(benign)} benign. "
          f"One-sided p = {p:.1e} (Fisher-exact; exploratory)")
    return {"hcm_proline": a, "hcm_total": len(hcm), "benign_proline": b, "benign_total": len(benign), "p": p}

# Conducts the test on VUS variants
def rod_proline_vus(vus_scores, vus_df, ig_vus, setup, ctx, n_reports = 5, out_dir = os.path.join(RESULTS, "reports_case")):

    # Finds the codon and alternate amino acid, and reset indices
    v = codon_and_new_aa(vus_df.reset_index(drop = True))

    # Assigns "codon" to the codon column, and "rod_proline" to the rod proline column of the respective scores
    table = vus_scores.reset_index(drop = True).assign(codon = v["codon"], rod_proline = v["rod_proline"])
    assert (table["pos"].to_numpy() == v["pos"].to_numpy()).all(), "vus_scores and vus_df are not in the same order"

    # Only keeps "rod_proline" VUS variants for use. "Others" is all MYH7 variants without the "rod_proline" label
    rod = table[table["rod_proline"]]
    others = table[(table["gene"] == "MYH7") & (table["consequence"] == "missense") & ~table["rod_proline"]]

    print(f"{len(rod)} rod-proline VUS variants. Median score is {rod['score'].median():.2f}, while other MYH7 missense VUS had a median"
          f"score of {others['score'].median():.2f}). {int((rod['score'] >= 0.8).sum())} variants have a pathogenicity score of at least 80%. "
          f"{int(rod['warning_kinds'].fillna('').str.contains('limit|caution').sum())} carry a limit or caution warning")
    
    # Gives the 5 variants with the highest scores and 5 with the lowest scores, and finds the index of them
    picks = list(rod.nlargest(n_reports, "score").index) + list(rod.nsmallest(n_reports, "score").index)

    # Generates the report for those chosen variants
    if picks:
        report.write_reports(setup["extra_df"].loc[picks], ig_vus.loc[picks], setup, ctx, out_dir, show_truth = False, prefix = "C")
        print(f"{len(picks)} case-study reports written to {out_dir}")
    
    return rod