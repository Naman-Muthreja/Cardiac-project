"""
Patient_test.py checks my model against real patient variants, to see whether the variants that the model scores high are 
much more common in HCM patients than in the typical population.
Data: Atlas of Cardiac Genetic Variation (Walsh et al. 2017). Includes 6,112 HCM patients vs 60,706 ExAC reference people.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
import requests

import torch
import explain, vus, case_study, report
from explain import encode_dataset
from train import make_regions_split

ACGV = "https://www.cardiodb.org/acgv/"
N_PATIENTS, N_POPULATION = 6112, 60706

# Uses the provided path (folder and name) to read the text on the ACGV page and save it. 
# If the path doesn’t exist, the function gets the url, raises a status error if the url returns an error code, 
# and writes the text.
def get_page(name, url, folder):
    path = Path(folder) / name
    if not path.exists():
        r = requests.get(url, timeout = 60)
        r.raise_for_status()
        path.write_text(r.text, encoding = "utf-8")

    # Returns the page as one long string
    return path.read_text(encoding = "utf-8")

# Turns every row of a page's table into a list of the text in each cell
def table_rows(page):
    rows = []

    # Finds the <tr> tag on the page separating by row, using .*? to grab information one row at a time on the page, re.S
    # lets the match cross line breaks
    for tr in re.findall(r"<tr>(.*?)</tr>", page, re.S):

        # Now, instead of one page into rows, it seperates one row into cells
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]

        # Throws away rows that aren't data
        if len(cells) >= 5:
            rows.append(cells)
    return rows

# Downloads and reads the two ACGV MYH7 tables: HCM patients and the general population (ExAC)
def acgv_tables(folder):
    Path(folder).mkdir(parents = True, exist_ok = True)

    # Gets the patient table of MYH7 HCM variants, and the population table, filtering for rare variants (1 in 10,000)
    hcm_page = get_page("myh7_hcm.html", ACGV + "acgv_disease_variants.php?gene=MYH7&icc=HCM", folder)
    pop_page = get_page("myh7_exac.html", ACGV + "acgv_exac_variants.php?gene=MYH7&vartype=PAV&maf_cutoff=0.0001", folder)

    # Patients: DNA change, protein change, type, and how many of the 6,112 patients carry it
    hcm = pd.DataFrame([{"c": r[1], "p": r[2], "type": r[3], "patients": int(r[4])} for r in table_rows(hcm_page)])
    # Population: DNA change, protein change, type, and how common it is in ExAC
    pop = pd.DataFrame([{"c": r[2], "p": r[3], "type": r[4], "freq": float(r[5])} for r in table_rows(pop_page)])

    # Keeps only missense changes (one amino acid swapped for another)
    hcm = hcm[hcm["type"] == "missense"].reset_index(drop = True)
    pop = pop[pop["type"] == "missense"].reset_index(drop = True)
    print(f"Patients: {len(hcm)} missense variants, {hcm['patients'].sum()} carriers | Population: {len(pop)} missense variants")
    return hcm, pop

# Scores every single possible missense MYH7 change
def myh7_missense_scores(matched, path):

    # Reads the csv if the path exists
    if Path(path).exists():
        return pd.read_csv(path)

    # Every possible change: 3 new letters per DNA letter, skipping 100 letters at each edge so every window fits
    seq = vus.region_sequence("MYH7")
    chrom, start, end = vus.REGIONS["MYH7"]
    rows = [{"gene": "MYH7", "chrom": int(chrom), "pos": start + i, "ref": seq[i].upper(), "alt": a.upper(), "name": "", "label": "Unknown"}
            for i in range(100, len(seq) - 100) for a in "ACGT" if a != seq[i].upper()]

    # Missense changes do not include silent mutations, so I only keep changes where the amino acid from ref is changed to alt
    d = case_study.codon_and_new_aa(vus.make_windows(pd.DataFrame(rows)))
    d = d[d["codon"].notna() & d["ref_aa"].notna() & (d["ref_aa"] != d["alt_aa"]) & (d["alt_aa"] != "*")]

    # Double checks the missense rule
    d = vus.assign_consequence(d.reset_index(drop = True), check = False)
    d = d[d["consequence"] == "missense"].reset_index(drop = True)

    # Dataframe splitting, model loading, feature scaling, and eval mode
    extra = explain.final_setup(matched, extra = d)
    models = explain.load_final_models(matched, extra)
    for m in models:
        m.eval()
    
    # One-hot encodes these variants
    X, F = encode_dataset(extra["extra_df"]["sequence"].tolist()), extra["F_extra"]
        
    # Gets the pathogenicity score, 2048 variants at a time to prevent a memory crash
    with torch.no_grad():
        d["score"] = torch.cat([explain.pathogenic_prob(models, X[i:i + 2048], F[i:i + 2048]) for i in range(0, len(d), 2048)]).numpy()

    # Turns the codon into an int, makes sure it's less than 1935 (otherwise it would be outside MYH7), then saves and returns
    d["codon"] = d["codon"].astype(int)
    d = d[d["codon"] <= 1935].drop(columns = ["sequence", "ref_sequence"])
    d.to_csv(path, index = False)
    return d

# Gives every possible MYH7 missense change a held-out score and says whether my data ever contained it
def held_out_scores(scores, matched, cv):

    # Turns chrom/pos/ref/alt into one ID per variant, like "11:47332146T>C"
    key = lambda df: df["chrom"].astype(str) + ":" + df["pos"].astype(int).astype(str) + df["ref"] + ">" + df["alt"]

    # Fetches the DNA windows, makes the c.names (IDs), and the ID columns are added to the df
    s = vus.make_windows(scores.copy())        
    s["c"] = report.hgvs_names(s)["c"].values
    s["key"] = key(s)
    
    split = {}

    # For all variants in each dataframe, for each key, record the name of its dataframe (so I knew it was in my labeled data)
    for name, part in zip(["train", "val", "test", "demo"], make_regions_split(matched, seed = 49, verbose = False)):
        for k in key(part):
            split[k] = name

    # All data that does not have "name" as part of split is marked as never seen
    s["split"] = s["key"].map(split).fillna("never in my data")

    # Get the cross validation scores, averages them out
    cv = cv.assign(key = key(cv), cv_score = 1 - cv["p_benign"])
    cv_mean = cv.groupby("key")["cv_score"].mean()

    # For variants the final models trained on, uses their saved cross-validation score (from a model that never saw them)
    # For all others, the final score
    trained = s["split"].isin(["train", "val", "test"])
    s["held_out"] = np.where(trained, s["key"].map(cv_mean), s["score"])

    return s[["c", "codon", "key", "split", "held_out"]]

# Patient rate vs population rate in each score band
def enrichment(hcm, pop, scores, label):

    # Matches the ACGV variants (HCM and population) to my model's held-out scores by c.name
    a = hcm.merge(scores, on = "c", how = "inner")
    b = pop.merge(scores, on = "c", how = "inner")

    rows = []
    for name, low, high in [("High (0.80 or more)", 0.80, 1.01), ("Middle", 0.20, 0.80), ("Low (under 0.20)", 0.0, 0.20)]:

        # The patient and population variants whose score falls in this band
        pa = a[(a["held_out"] >= low) & (a["held_out"] < high)]
        pb = b[(b["held_out"] >= low) & (b["held_out"] < high)]

        # How many HCM patients carry them in each band, and about how many of the 60,706 ordinary people do
        patient_carriers = pa["patients"].sum()
        population_carriers = 2 * pb["freq"].sum() * N_POPULATION  

        # How many times more common this band's variants are in HCM patients than in the population, and a 95% range for that
        ratio = (patient_carriers / N_PATIENTS) / (population_carriers / N_POPULATION)
        spread = 1.96 * np.sqrt(1 / patient_carriers + 1 / population_carriers)

        # Appends all metrics found
        rows.append({"band": name, "patient variants": len(pa), "patient carriers": int(patient_carriers),
                     "population variants": len(pb), "times more common": round(ratio, 1),
                     "95% low": round(ratio * np.exp(-spread), 1), "95% high": round(ratio * np.exp(spread), 1)})
        
    print(f"\n{label}: matched {len(a)} of {len(hcm)} patient variants and {len(b)} of {len(pop)} population variants")

    out = pd.DataFrame(rows)
    print(out.to_string(index = False))
    return out
  
    