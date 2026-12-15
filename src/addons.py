"""
addons.py includes 3 addons that are used as additional benchmarks for my model. 
1. TTN vs the curator's rule, which compares my model to the typical rules used (A-band, PSI scores >= 0.9) for TTN nonsense variants.
2. Hard variants. Checks to see how well the model does on hard variants that were VUS or conflicting in ClinVar in 2020 or 2023 
   and have a clear label now. Also compares with tools like REVEL, CADD, and AlphaMissense.
3. Dated VUS recheck. The VUS scores committed to GitHub on November 6, 2026 were compared with ClinVar on _____ to check how
   the model did on the VUS variants with reclassifications.
"""
import os
import time
import numpy as np
import pandas as pd
import requests

import Revel_cadd_alphamissense_bench as bench
from sklearn.metrics import roc_auc_score

# Pathways, with the current location, the path of the data being saved, and eutils. Reads the data, and also defines tools.
HERE = os.path.dirname(os.path.abspath(__file__))
EXTERNAL = os.path.join(HERE, "..", "data", "external")
TOOLS = ["revel", "alphamissense", "cadd"]
ARCHIVE = os.path.join(EXTERNAL, "clinvar_archive")
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

# Rewrites the ID format into my own ID format
def tool_key(ids):
    key = ids.str.replace(r"^chr(\w+):g\.(\d+)([ACGT])>([ACGT])$", r"\1:\2\3>\4", regex = True)
    assert not key.str.startswith("chr").any(), "some tool IDs are not in the chrN:g.POSREF>ALT form"
    return key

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
    # using fold_auc()
    a, b = bench.fold_auc(rows, score_a, by_cell = by_cell), bench.fold_auc(rows, score_b, by_cell = by_cell)

    # 95% confidence interval through paired_bootstrap(), and creates a verdict to determine if the model did better
    # or worse than the other tool (like PSI scores)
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

    # Table that will be compared with my model, "1" if PSI score >= 0.9 or "1" if in a_band
    rows["rule"] = ((rows["psi"] >= 0.9) | (rows["a_band"] > 0)).astype(float)

    # Calls the compare function, to compare the score between the curators rule (PSI and A-band location) and my model
    out = [compare(rows, "model", "psi", "TTN stop codons, model vs exon usage (PSI)", n_boot = n_boot),
           compare(rows, "model", "rule", "TTN stop codons, model vs PSI (>=0.9) or A-band location", n_boot = n_boot)]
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
    if "PositionVCF" in old.columns:
        old = old.assign(pos = old["PositionVCF"], ref = old["ReferenceAlleleVCF"], alt = old["AlternateAlleleVCF"])
    else:
        old = old.assign(pos = old["Start"], ref = old["ReferenceAllele"], alt = old["AlternateAllele"])

    # Makes sure the position is a real number, that the reference base is a DNA base, and alternate base is a DNA base
    ok = old["pos"].str.isdigit() & old["ref"].isin(list("ACGT")) & old["alt"].isin(list("ACGT"))

    # Takes the usable variants, assigns chromosome number and position, and adds the release date
    old = old[ok].copy()
    old = old.assign(chrom = old["Chromosome"], pos = old["pos"].astype(int), release = release)
    
    # Sees if the "ClinicalSignificance" column includes "uncertain" or "conflicting", and returns the data
    old["uncertain"] = old["ClinicalSignificance"].str.contains("Uncertain significance|Conflicting", case = False, na = False)
    return old[["chrom", "pos", "ref", "alt", "ClinicalSignificance", "uncertain", "release"]]

# Finds the hard variants (uncertain or conflicting) for both 2020 and 2023, after reading all variants
def find_hard(cv_preds):

    # Reads the variants for 2020 and 2023, marking "uncertain" variants
    old = pd.concat([read_archive(r) for r in ARCHIVE_FILES], ignore_index = True)
    unsure_keys = set(keys_of(old[old["uncertain"]]))

    # Calls on cv_rows() for probability of benign vs pathogenic and keys_of() for variant IDs.
    # Rather than accessing the trained model directly, I used previously saved predictions from 5-fold cross-validation, making 
    # sure that each variant was evaluated by a model that had not been trained on it.
    rows = cv_rows(cv_preds)
    rows["key"] = keys_of(rows)

    # Marks variants as hard if they were VUS/Conflicting in the past or are benign (as a comparison in scores)
    rows["hard"] = rows["key"].isin(unsure_keys) & (rows["label"] != "Benign")
    
    return rows, old

# Before calculating AUC-ROC score, makes sure that the number of pathogenic and benign variants are both at least 3; 
# otherwise the benchmark is not very useful.
def cell_auc(rows, score, min_class = 3):
    per_seed = []

    # For each seed inside of cross-validation, iterate over every gene-consequence pair ("cell")
    for seed, s in rows.groupby("cv_seed"):
        parts = []

        # Makes sure that the minimum benign and pathogenic for a class is at least 3, and then appends the AUC-ROC score if that's 
        # satisfied
        for cell, c in s.groupby("cell"):
            y = (c["label"] != "Benign").astype(int)
            if y.sum() >= min_class and (1 - y).sum() >= min_class:
                parts.append((roc_auc_score(y, c[score]), len(c)))

        # Calculates the weighted average of the AUC-ROC, across the 3 seeds, with score * how long it is over the total for each
        if parts:
            per_seed.append(sum(a * n for a, n in parts) / sum(n for a, n in parts))
    return float(np.mean(per_seed)) if per_seed else np.nan

# Calculates the 95% confidence range of the AUC-ROC score difference between two prediction tools (like my model and REVEL)
def boot_diff(rows, score_a, score_b, n_boot = 1000, seed = 0):
    rng = np.random.default_rng(seed)

    # Extracts all unique variant keys and changes the dataframe index to be the key
    keys = rows["key"].unique()
    table = rows.set_index("key")
    diffs = []

    # Repeats the procedure "n_boot" amount of times
    for _ in range(n_boot):

        # Randomly draws variants, with replacement, resets the index, and appends the difference in AUC-ROC scores
        pick = rng.choice(keys, size = len(keys), replace = True)
        sample = table.loc[pick].reset_index()
        diffs.append(cell_auc(sample, score_a) - cell_auc(sample, score_b))

    # Finds the middle 95 percent and returns
    low, high = np.nanpercentile(diffs, [2.5, 97.5])
    return float(low), float(high)

# Does the final hard variants benchmark
def hard_variants(cv_preds, tools, n_boot = 1000):

    # Calls the find_hard() function defined earlier, drops duplicate rows
    rows, old = find_hard(cv_preds)
    rows = rows.drop(columns = [t for t in TOOLS if t in rows.columns])
    tools = tools.assign(key = tool_key(tools["id"])).drop_duplicates("key")[["key"] + TOOLS ]

    # Merges the rows, attathcing each variant's tool scores.
    rows = rows.merge(tools, on = "key", how = "left")
    benign = rows["label"] == "Benign"

    # hard_set includes all "hard" pathogenic variants and all benign variants (for comparison), while other_set is all non-hard pathogenic variants
    hard_set = rows[rows["hard"] | benign]
    other_set = rows[~rows["hard"]]

    # Calculates my model performance by adding hard pathogenic vs benign and other pathogenic vs benign to out
    out = [
        {"comparison": "hard pathogenic vs benign",
         "a": "model", "auc_a": cell_auc(hard_set, "model")},

        {"comparison": "other pathogenic vs benign",
         "a": "model", "auc_a": cell_auc(other_set, "model")}
    ]

    # Compares hard pathogenic vs benign to other pathogenic vs benign
    print(f"Model AUC, hard pathogenic vs benign: {out[0]['auc_a']:.3f}; other pathogenic vs benign: {out[1]['auc_a']:.3f}")

    # Iterates for each tool (REVEL, CADD, AlphaMissense)
    for tool in TOOLS:

        # "Both" is all variants in the hard_set that are not an undefined value, meaning the tool can actually score it
        both = hard_set[hard_set[tool].notna()]

        # Calculates the AUC-ROC score for the model and the tool being iterated on, and the 95% confidence interval
        a, b = cell_auc(both, "model"), cell_auc(both, tool)
        low, high = boot_diff(both, "model", tool, n_boot)

        # If the confidence interval is all +, the model is better, and if all negative, the model is worse, else it ties
        verdict = "model is better" if low > 0 else ("model is worse" if high < 0 else "model ties")

        # Numbers of hard pathogenic variants and benign variants in the data
        n_hard = both.loc[both["hard"], "key"].nunique()
        n_ben = both.loc[both["label"] == "Benign", "key"].nunique()

        # Uses all of the metrics found to print out a final statement
        print(
            f"Hard variants, model: {a:.3f} vs {tool} {b:.3f}, with "
            f"difference {a-b:+.3f} in confidence range [{low:+.3f}, {high:+.3f}], "
            f"meaning that the {verdict}, with "
            f"({n_hard} hard pathogenic variants / {n_ben} benign variants, scored by {tool})."
        )
        out.append({"comparison": f"hard variants, model vs {tool}", "a": "model", "auc_a": a, "b": tool, "auc_b": b,
                    "diff": a - b, "ci_low": low, "ci_high": high, "verdict": verdict, "pathogenic": n_hard, "benign": n_ben})
    return pd.DataFrame(out)

# Makes sure that reclassifications still reclassify to a heart disease
CARDIAC = r"cardi|heart|left ventricular"

def clinvar_now(accessions, batch = 300):
    out = []

    # Turns VCV numbers like "VCV000036602" into "36602", to properly search ClinVar
    uids = [str(int(a.replace("VCV", ""))) for a in accessions]

    # Goes through the VUS variants batch (300) at a time
    for start in range(0, len(uids), batch):
        chunk = uids[start:start + batch]

        # Asks for variant information up to 4 times, waiting longer each time
        for attempt in range(4):
            r = requests.post(EUTILS + "esummary.fcgi", data = {"db": "clinvar", "id": ",".join(chunk), "retmode": "json"}, timeout = 300)

            # If the status code is not "too many requests" or a server problem, move on
            if r.status_code != 429 and r.status_code < 500:
                break
            time.sleep(3 * (attempt + 1) ** 2)

        # Raise for any issues and convert the result to json
        r.raise_for_status()
        result = r.json()["result"]

        # For each variant ID in the chunk, grab the classification, like "Conflicting" or "Pathogenic"
        for uid in chunk:
            g = result.get(uid, {}).get("germline_classification") or {}

            # Loop over the list of traits and glues them together with ; (like MYBPC3-related disorder, Cardivascular Phenotype)
            traits = "; ".join(t.get("trait_name", "") for t in g.get("trait_set", []))

            # Appends the variant ID, evaluation date, current classification, and traits.
            out.append({"uid": uid, "description_now": g.get("description", ""), "now_evaluated": g.get("last_evaluated", ""), "now_traits": traits})

        # Waits half a second to prevent overwhelming ClinVar
        time.sleep(0.5)
    return pd.DataFrame(out)

# Created function recheck_vus() to check how well the scores did on the reclassified VUS.
def recheck_vus(scores_path, commit_date):

    # Reads my committed scores, and calls clinvar_now on the rows
    scores = pd.read_csv(scores_path)
    now = clinvar_now(scores["clinvar_id"])

    # Addds a uid column without "VCV" or zeroes, and joins the data for each row, with a score column
    scores = scores.assign(uid = [str(int(a.replace("VCV", ""))) for a in scores["clinvar_id"]]).merge(now, on = "uid", how = "left")

    # Only counts labels that ClinVar decided on after my commit date
    evaluated = pd.to_datetime(scores["now_evaluated"].str[:10], errors = "coerce")
    after = evaluated >= pd.Timestamp(commit_date)

    # Searches for variants with "onfliciting" in name, to find conflicting labels that may have otherwise counted as pathogenic,
    # like "Conflicting labels of pathogenicity". There is no "c" in "onflicting", so that capitalization does
    # not matter. Also searches for benign and pathogenic variants, which are reclassifications of VUS.
    conflicting = scores["description_now"].str.contains("onflicting", na = False)
    pathogenic = scores["description_now"].str.contains("athogenic", na = False) & ~conflicting
    benign = scores["description_now"].str.contains("enign", na = False) & ~conflicting

    # Makes a copy of all rows that include variants that were a) reclassified after my commit date and 
    # b) are now “pathogenic” or “benign”.
    changed = scores[after & (pathogenic | benign)].copy()

    # Assigns the label "Pathogenic" for pathogenic variants and "Benign" for benign variants.
    changed["now_label"] = np.where(pathogenic[changed.index], "Pathogenic", "Benign")

    # Cardiac-related variants only
    changed["cardiac"] = changed["now_traits"].str.contains(CARDIAC, case = False, na = False)

    # Prints out the amount of dated VUS variants, the amount that have a label now, and how many changed after the commit date
    print(f"{len(scores):,} dated VUS; {int((pathogenic | benign).sum())} have a clear label now; "
      f"{len(changed)} of them were labeled on or after {commit_date}.")

    # Groups by gene and consequence to return the amount of reclassified VUS variants per gene and consequence.
    if len(changed):
        print(changed.groupby(["gene", "consequence", "now_label"]).size().to_string())

        # If a variant's reclassification is not related to heart, add it to the "not_heart" dataframe, and explain the 
        # number of variants in that dataframe through a print statement.
        not_heart = changed[~changed["cardiac"]]
        if len(not_heart):
            print(f"{len(not_heart)} were labeled for a disease that is not a heart disease")

        # Finds the number of benign and number of pathogenic variants, and if both values are greater than 5, 
        # the AUC-ROC score is calculated.
        n_p, n_b = int((changed["now_label"] == "Pathogenic").sum()), int((changed["now_label"] == "Benign").sum())
        if n_p >= 5 and n_b >= 5:
            auc = roc_auc_score(changed["now_label"] == "Pathogenic", changed["score"])
            print(f"AUC-ROC of the newly labeled VUS variants: {auc:.3f} ({n_p} pathogenic, {n_b} benign)")
        else:
            print(f"Too few of one label for an AUC-ROC ({n_p} pathogenic, {n_b} benign). The variants include:")
            print(changed[["clinvar_id", "gene", "consequence", "score", "now_label", "now_evaluated"]].to_string(index = False))

        # Finds the accuracy of the model on these reclassified VUS variants
        called = np.where(changed["score"] >= 0.5, "Pathogenic", "Benign")
        right = int((called == changed["now_label"]).sum())
        print(f"{right} were correct out of a total {len(changed)} variants")
        print(f"This means that {right/len(changed) * 100}% were right")

    return changed