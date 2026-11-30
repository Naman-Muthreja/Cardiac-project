"""
Tests Dr. Jongming Sung's idea: Does my model still work without its position features? In other words, the results of this
script will show either that the model relies to much on "hot spots" where pathogenic patients are clustered, or that real
biology is being learned
"""


import pandas as pd
from sklearn.metrics import roc_auc_score
import train, explain

# The feature groups to remove, taken from the same groups the reports use. Includes “no position” (removing all position-related 
# features) and “no location” (everything in “no position” plus exon number and titin region)
G = explain.GROUPS
DROPS = {"no position": G["Position in the protein"] + G["Position along the gene"],
         "no location": G["Position in the protein"] + G["Position along the gene"] + G["Exon number and NMD"] + G["Titin region"]}

# Reruns cross-validation without the given columns, by swapping the original train script for a version that deletes them
def cv_without(matched, columns):
    original = train.build
    def build_without(df, **kwargs):
        table = original(df, **kwargs)
        return table.drop(columns = [c for c in columns if c in table.columns])
    train.build = build_without
    try:
        return train.cross_validate(matched, return_predictions = True)[3]
    finally:
        train.build = original

# Held-out AUC-ROC score for each kind of variant, with each variant's 3 seed scores averaged
def auc_by_kind(cv):

    # Sets up the data, including ID, score, groups, and the true variant classifications
    key = cv["chrom"].astype(str) + ":" + cv["pos"].astype(str) + cv["ref"] + ">" + cv["alt"]
    v = cv.assign(key = key, score = 1 - cv["p_benign"], kind = cv["gene"] + "/" + cv["consequence"])
    v = v.groupby("key").agg(kind = ("kind", "first"), label = ("label", "first"), score = ("score", "mean"))
    v["y"] = (v["label"] != "Benign").astype(int)

    # Finds the cross-validation AUC-ROC score (with 5 folds and 3 models) for the new table. 
    # It is sorted by gene and consequence groups. 
    out = {"all": roc_auc_score(v["y"], v["score"])}
    for kind in ["MYH7/missense", "MYBPC3/missense", "MYBPC3/noncoding", "TTN/nonsense"]:
        part = v[v["kind"] == kind]
        out[kind] = roc_auc_score(part["y"], part["score"])

    return pd.Series(out).round(3)