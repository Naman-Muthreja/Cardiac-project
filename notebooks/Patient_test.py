# Patient_test.py checks my model against real patient variants, to see whether the variants that the model scores high are 
# much more common in HCM patients than in the typical population.
# Data: Atlas of Cardiac Genetic Variation (Walsh et al. 2017). Includes 6,112 HCM patients vs 60,706 ExAC reference people.
import re
from pathlib import Path
import numpy as np
import pandas as pd
import requests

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

    # Finds the <tr> tag on the page seperating by row, using .*? to grab information one row at a time on the page, re.S
    # lets the match cross link breaks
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

    # Gets MYH7 HCM variants, and from there filters for rare variants (1 in 10,000)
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