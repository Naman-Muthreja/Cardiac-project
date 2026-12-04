"""
Creates the poster figures using libraries like matplotlib, with my real data (found by poster_data.py)
"""
import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, PathPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import Affine2D


# Clearly separates the tables and figures with two different folders
DATA = os.path.join("results", "poster")
FIGS = os.path.join(DATA, "figs")
os.makedirs(FIGS, exist_ok = True)

# Different colors that can be used, and a color spectrum from blue to red showing benign to pathogenic
NAVY, BLUE, RED, PINK = "#1F4F8F", "#2E62A6", "#C81D2C", "#FFB3BA"
INK, MUTED, GREY, LIGHT_GREY, PALE = "#0E1E36", "#5B6577", "#9AA3B2", "#C9D0DA", "#EEF1F5"
RISK = LinearSegmentedColormap.from_list("risk", [BLUE, "#F5F5F5", RED])

# Font family, font size, color, and axes are labeled black, with no top or right axes
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 16, "text.color": INK,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.2,
                     "xtick.labelsize": 15, "ytick.labelsize": 15, "axes.labelsize": 15})

# Reads one file by its file name
def load(name):
    return pd.read_csv(os.path.join(DATA, name))

# Makes sure the units being used are inches, establishes the axes, plots the figure, and returns the figure and axes
def canvas(w, h):
    fig = plt.figure(figsize = (w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax

# Called whenever a figure needs to be saved, saves at 220 dpi for high resolution, and closes the fig to save space
def save(fig, name, transparent = False):
    fig.savefig(os.path.join(FIGS, name + ".png"), dpi = 220, transparent = transparent, facecolor = "none" if transparent else "white")
    plt.close(fig)
    print("saved", name)

# Creates a horizontal bar showing how many variants are present in each gene and consequence for labeled data and VUS
def vus_bars(w = 10.65, h = 2.96):

    matched = pd.read_csv(os.path.join("data", "processed", "matched_seed42.csv"))
    labeled = (matched["gene"] + "/" + matched["consequence"]).value_counts()
    vus = load("vus_calls.csv")["kind"].value_counts()
    kinds = [("MYH7/missense", "MYH7 missense"), ("MYBPC3/missense", "MYBPC3 missense"),
             ("MYBPC3/noncoding", "MYBPC3 noncoding"), ("TTN/nonsense", "TTN stop codons")]
    rows = [(name, int(labeled.get(k, 0)), int(vus.get(k, 0))) for k, name in kinds]

    fig = plt.figure(figsize = (w, h))
    names_width = 2.4         # space on the left for the row names
    legend_height = 0.55      # space on the top for the legend
    ax = fig.add_axes([names_width / w, 0, 1 - names_width / w, 1 - legend_height / h])

    # Arange() is flipped so the first row from the list is at the top
    y = np.arange(4)[::-1]

    # Draws one row per pass, and for each pass, sets the bars (VUS and data), text, colors, and sizes
    for yi, (name, n_labeled, n_vus) in zip(y, rows):
        ax.barh(yi + 0.2, n_labeled, 0.35, color = NAVY)
        ax.barh(yi - 0.2, n_vus, 0.35, color = LIGHT_GREY)
        ax.text(n_labeled + 25, yi + 0.2, f"{n_labeled:,}", va = "center", fontsize = 15, fontweight = "bold", color = NAVY)
        ax.text(n_vus + 25, yi - 0.2, f"{n_vus:,}", va = "center", fontsize = 15, fontweight = "bold", color = MUTED)

    # Sets down each row at heights 3,2,1,0, removes the small dash marks, defines the length, and removes the bottom line
    ax.set_yticks(y, [r[0] for r in rows], fontsize = 16)
    ax.tick_params(axis = "y", length = 0)
    ax.set_xlim(0, 2850)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)  

    fig.legend([Rectangle((0, 0), 1, 1, color = NAVY), Rectangle((0, 0), 1, 1, color = LIGHT_GREY)],
    ["Labeled in my data", "VUS"], loc = "upper left", bbox_to_anchor = (2.44 / w, 1.03),
    ncol = 2, frameon = False, fontsize = 15.5)
    save(fig, "05_vus_bars")

# Illustrates how a dataset leakage that resulted in a lookup table being able to score just as high as my model was fixed
def leakage(w = 10.65, h = 2.93):

    # Row name, AUC on the first dataset, AUC after rebuilding, color
    rows = [("Simple genetic-code rule", 0.931, 0.500, GREY), ("My CNN", 0.931, 0.736, RED)]

    # Sizes in inches
    names_width = 2.7         
    scale_height = 0.7        
    legend_height = 0.55     
    right_margin = 0.35       
    dot = 240                 

    # Plots the figure, adds axes
    fig = plt.figure(figsize = (w, h))
    ax = fig.add_axes([names_width / w, scale_height / h, 1 - (names_width + right_margin) / w, 1 - (scale_height + legend_height) / h])
    

    # An arrow from the old AUC to the new one, a hollow dot for old, a filled dot for new, and both numbers
    for y, (name, before, after, color) in zip([1, 0], rows):
        ax.annotate("", xy = (after, y), xytext = (before, y),
                    arrowprops = dict(arrowstyle = "-|>", mutation_scale = 20, color = color, lw = 2.5, shrinkA = 9, shrinkB = 9))

            
        ax.scatter(before, y, s = dot, facecolor = "white", edgecolor = color, lw = 2.5, zorder = 3)
        ax.scatter(after, y, s = dot, color = color, zorder = 3)
        
        ax.text(before, y + 0.3, f"{before:.3f}", ha = "center", fontsize = 15, color = color)
        ax.text(after, y + 0.3, f"{after:.3f}", ha = "center", fontsize = 16, fontweight = "bold", color = color)

    # Row names on the left, a dashed line at 0.5 (a coin flip equivalent score), and the AUC scale at the bottom
    ax.set_yticks([1, 0], [r[0] for r in rows], fontsize = 16)
    ax.tick_params(axis = "y", length = 0)
    ax.spines["left"].set_visible(False)
    ax.axvline(0.5, color = LIGHT_GREY, lw = 1.5, ls = "--", zorder = 0)
    ax.text(0.505, -0.45, "chance", fontsize = 14, color = MUTED, va = "center")
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("binary AUC (disease vs benign)")

    # The key at the top right: hollow dot = first dataset, filled dot = rebuilt
    fig.legend([Line2D([], [], marker = "o", ls = "", ms = 11, mfc = "white", mec = INK, mew = 2),
                Line2D([], [], marker = "o", ls = "", ms = 11, color = INK)], ["first dataset", "rebuilt, matched 1 : 1"],
               loc = "upper right", bbox_to_anchor = (1, 1), ncol = 2, frameon = False, fontsize = 15)
    save(fig, "07_leakage")