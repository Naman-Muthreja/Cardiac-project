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
from matplotlib.patches import Rectangle, Circle, PathPatch, Polygon
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import Affine2D


# Clearly separates the tables and figures with two different folders
DATA = os.path.join("results", "poster")
FIGS = os.path.join(DATA, "figs")
os.makedirs(FIGS, exist_ok = True)

# Different colors that can be used, and a color spectrum from blue to red showing benign to pathogenic
NAVY, BLUE, RED, PINK = "#1F4F8F", "#2E62A6", "#C81D2C", "#FFB3BA"
INK, MUTED, GREY, LIGHT_GREY, PALE = "#0E1E36", "#5B6577", "#9AA3B2", "#C9D0DA", "#010202"
BEN_BG, VUS_BG, PATH_BG = "#DCE6F2", "#EFF1F4", "#F7DADD"
RISK = LinearSegmentedColormap.from_list("risk", [BLUE, "#F5F5F5", RED])

# Font family, font size, color, and axes are labeled black, with no top or right axes
plt.rcParams.update({"font.family": ["Inter 18pt", "Inter", "DejaVu Sans"], "font.size": 16, "text.color": INK,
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
    ax.set_xlim(0, 2700)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)  

    fig.legend([Rectangle((0, 0), 1, 1, color = NAVY), Rectangle((0, 0), 1, 1, color = LIGHT_GREY)],
    ["Labeled in my data", "VUS"], loc = "upper left", bbox_to_anchor = (2.44 / w, 1.03),
    ncol = 2, frameon = False, fontsize = 15.5)
    save(fig, "vus_bars")

# Illustrates how a dataset leakage that resulted in a lookup table being able to score just as high as my model was fixed
def leakage(w = 10.65, h = 2.93):

    # Row name, AUC on the first dataset, AUC after rebuilding, color
    rows = [("Simple genetic-code rule", 0.931, 0.500, GREY), ("My CNN", 0.931, 0.736, RED)]

    # Sizes in inches
    names_width = 2.85        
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
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Binary AUC (disease vs benign)")

    # The key at the top right: hollow dot = first dataset, filled dot = rebuilt
    fig.legend([Line2D([], [], marker = "o", ls = "", ms = 11, mfc = "white", mec = INK, mew = 2),
                Line2D([], [], marker = "o", ls = "", ms = 11, color = INK)], ["First dataset", "Rebuilt, matched 1 : 1"],
               loc = "upper right", bbox_to_anchor = (1, 1), ncol = 2, frameon = False, fontsize = 15)
    save(fig, "leakage")

# Shows how random splitting compares to my way of using genomic blocks
def block_split(w = 10.65, h = 2.83):
    folds = load("myh7_folds.csv")
    shades = ["#0B2545", "#3A5072", "#6A7D98", "#9DABBE", "#D0D7E0"]

    # Position along the gene for MYH7 (reversed becuase MYH7 is on the reverse strand)
    x = ((folds["pos"].max() - folds["pos"]) / (folds["pos"].max() - folds["pos"].min())).values
    order = np.argsort(x)

    # Finds the block edges, by concatenating 0, the mid point between every value but the first and every value but the last, 
    # and 1
    edges = np.concatenate([[0], (x[order][1:] + x[order][:-1]) / 2, [1]])

    # Sizes in inches
    names_width = 2.0
    right_margin = 0.1
    top_note = 0.4
    bottom_note = 0.4
    strip_gap = 0.2
    bar_width = w - names_width - right_margin
    strip = (h - top_note - bottom_note - strip_gap) / 2
    top_y = h - top_note - strip
    bottom_y = top_y - strip_gap - strip

    fig, ax = canvas(w, h)

    # For the top (the random split), use a normal weight and "random_fold" column, and for the bottom, bolden it 
    # and use "fold" column
    for y0, column, name, weight in [(top_y, "random_fold", "Random split", "normal"),
                                     (bottom_y, "fold", "Genomic blocks\n(what I used)", "bold")]:

        # Inside of that for loop, iterates over each variant, getting the left and right boundaries, and the fold 
        # assigned to that variant.
        for a, b, fold in zip(edges[:-1], edges[1:], folds[column].values[order]):

            # Creates the colored rectangle, by using the left corner, the width of the rectangle, the height ("strip"), and color
            ax.add_patch(Rectangle((names_width + a * bar_width, y0), (b - a) * bar_width + 0.005, strip, color = shades[int(fold)], lw = 0))

        # Creates the text nearby the color block. Instead of doing this 3 different times, I use “ax”, and then supply 
        # different strings for “ax”.
        ax.text(names_width - 0.15, y0 + strip / 2, name, ha = "right", va = "center", fontsize = 16, fontweight = weight)

    # Supplies the three values for ax and where to keep them. I supply these values with parameters matching x, y, the text, 
    # centering, font size, and color respectively.
    ax.text(names_width, h - top_note / 2, f"{len(folds)} MYH7 variants in 5 folds, one shade per fold", va = "center", fontsize = 14, color = MUTED)
    ax.text(names_width, bottom_note / 2, "start of gene", va = "center", fontsize = 14, color = MUTED)
    ax.text(names_width + bar_width, bottom_note / 2, "end of gene", ha = "right", va = "center", fontsize = 14, color = MUTED)
    save(fig, "block_split")

# Function that can turn a DNA letter into any shape, color, and size. It will help make the next figure, which will
# stretch out the DNA letters in the sequence based on the number of credits per letter. 
def letter(ax, ch, x, y, w, h, color):

    # Turns a letter, like "T", into an outline shape at size 1
    path = TextPath((0, 0), ch, size = 1, prop = FontProperties(family = "DejaVu Sans", weight = "bold"))

    # Gets the dimensions of the box, translates it, and scales it based on the width and height
    box = path.get_extents()
    shape = Affine2D().translate(-box.x0, -box.y0).scale(w / box.width, h / box.height).translate(x, y)

    # Draws the box, and matches the color
    ax.add_patch(PathPatch(shape.transform_path(path), color = color, lw = 0))


def baseline_logo(w = 10.65, h = 3.06):

    # Loads the csv file of the letters 
    credit = load("r403q_letters.csv")
    seq = load("r403q_window.csv")["sequence"][0]

    # Because 201 letters is too much to display at once, I only display letters 82-119 (not included), and set equal distances between each
    lo, hi = 82, 119
    fig, ax = canvas(w, h)
    left = 1.55
    cell = (w - left - 0.12) / (hi - lo)
    row_h = (h - 0.75) / 2

    
    for r, (column, name, note) in enumerate([("mine", "My baseline", "{} of DNA credit on the change"), ("zeros", "All zeros\n(standard)", "{} on the change")]):

        # Find the bottom position, add up the credits, find the share, and pick a percent format
        y0 = h - 0.04 - (r + 1) * row_h
        v = credit[column].values
        share = abs(v[100]) / abs(v).sum()
        note = note.format(f"{share:.0%}" if share >= 0.01 else f"{share:.1%}")

        # Rescales the attribution values
        v = v / v[lo:hi].max()

        # Draws a gray line underneath the stretched DNA letters 
        ax.plot([left, w - 0.12], [y0, y0], color = LIGHT_GREY, lw = 1)

        # For each letter, make sure the height does not exceed the maximum value (the most stretched it can get), make sure it
        #  is above the minimum value, and draws it. If it is the variant letter, draw it red.
        for i in range(lo, hi):
            height = (row_h - 0.42) * min(v[i], 1)
            if height > 0.004:
                letter(ax, seq[i], left + (i - lo) * cell + 0.012, y0 + 0.01, cell - 0.024, height, RED if i == 100 else NAVY)
        ax.text(left - 0.13, y0 + 0.3, name, ha = "right", va = "center", fontsize = 16, fontweight = "bold" if r == 0 else "normal")
        ax.text(w - 0.12, y0 + row_h - 0.4, note, ha = "right", va = "center", fontsize = 14, color = RED if r == 0 else MUTED,
                fontweight = "bold" if r == 0 else "normal")

    # Write the plain DNA sequence underneath    
    for i in range(lo, hi):
        ax.text(left + (i - lo + 0.5) * cell, 0.17, seq[i], ha = "center", va = "center", fontsize = 12,
                color = RED if i == 100 else MUTED, fontweight = "bold" if i == 100 else "normal")
    save(fig, "baseline_logo")


def ig_path(w = 8.60, h = 4.47):
    fig, ax = canvas(w, h)

    # With LaTeX, draw out the IG formula by hand for the image, and centerize
    with plt.rc_context({"mathtext.fontset": "cm"}):
        ax.text(w / 2, h - 0.5, r"$\mathrm{credit}_i = (x_i - x'_i) \times \int_0^1 \frac{\partial F(x' + \alpha (x - x'))}{\partial x_i}\, d\alpha$",
                ha = "center", va = "center", fontsize = 20)

    # Load the credits, sequence before, and sequence after
    window = load("r403q_window.csv")
    before = window["ref_sequence"][0][95:104]
    after = window["sequence"][0][95:104]

    # Starting position of the grid and grid formatting
    slot = (w - 0.5) / 5
    y0 = h - 1.75
    cell = (slot - 0.16) / 9

    # Iterates each grid of 0.25
    for k, a in enumerate([0, 0.25, 0.5, 0.75, 1]):

        # Calculate the horizontal grid position
        x0 = 0.33 + k * slot

        # Iterates over the 9 DNA positions
        for i in range(9):

            # Over each DNA base
            for r, base in enumerate("ACGT"):

                # Calculaes the interpolated value as alpha changes
                amount = (before[i] == base) + a * ((after[i] == base) - (before[i] == base))

                # Marks the variant position as red, else uses pale color
                color = np.array(matplotlib.colors.to_rgb(RED if i == 5 else NAVY))
                pale = np.array(matplotlib.colors.to_rgb(PALE))

                # Creates a rectangle patch illustration at the top of the figure, with gray meaning 0, 1 meaning pathogenic,
                # and a mix of the two colors being 0.5.
                ax.add_patch(Rectangle((x0 + i * cell, y0 + (3 - r) * 0.13), cell - 0.015, 0.115, color = (1 - amount) * pale + amount * color, lw = 0))

        # Labels the panel        
        ax.text(x0 + (slot - 0.16) / 2, y0 + 0.66, f"α = {a:g}", ha = "center", fontsize = 14, fontweight = "bold")

    # Loads the variant, and finds the score of the variant at the start and end of the IG path
    path = load("r403q_path.csv")
    s0, s1 = path["score"].iloc[0], path["score"].iloc[-1]

    # Adds the axes, and fills the area under the score curve, indicating it with color pink to show how much the score changed
    a2 = fig.add_axes([0.78 / w, 0.62 / h, 1 - 1.05 / w, (y0 - 1.1) / h])
    a2.fill_between(path["alpha"], s0, path["score"], color = PINK, alpha = 0.7, lw = 0)

    # Labels the starting score with blue, and ending score with red
    a2.plot(path["alpha"], path["score"], color = RED, lw = 2.6)
    a2.text(0.03, s0 + 0.12, f"{s0:.2f}", fontsize = 13.5, color = BLUE, fontweight = "bold")
    a2.text(0.98, s1 - 0.03, f"{s1:.2f}", fontsize = 13.5, color = RED, fontweight = "bold", ha = "right", va = "top")

    # Sets the graph limits, and adds labels
    a2.set_xlim(0, 1)
    a2.set_ylim(0.2, 1.02)
    a2.tick_params(labelsize = 12.5)
    a2.set_xlabel("α (baseline → variant)", fontsize = 13)
    a2.set_ylabel("Score", fontsize = 13)
    save(fig, "ig_path")

# Depicts the AUC-ROC score by "kind" (Gene + Consequence)
def auc_by_kind(w = 7.33, h = 4.60):
    rows = [("All kinds", 0.765, (0.741, 0.786)), ("MYBPC3 noncoding", 0.91, None), ("MYH7 missense", 0.79, None),
            ("TTN stop codons", 0.74, None), ("MYBPC3 missense", 0.53, None)]

    # Plots the figure, with correct axes and array positions
    fig = plt.figure(figsize = (w, h))
    ax = fig.add_axes([2.25 / w, 0.17, 1 - 2.5 / w, 0.78])
    ys = np.array([4.2, 3, 2, 1, 0])

    # For each line, draw the dot, add the confidence interval, center, and write the group name
    for y, (name, auc, ci) in zip(ys, rows):
        ax.axhline(y, color = PALE, lw = 1.2, zorder = 0)
        if ci:
            ax.plot(ci, [y, y], color = NAVY, lw = 3.2)
        ax.scatter(auc, y, s = 260, color = NAVY, zorder = 3)
        ax.text(auc, y + 0.27, f"{auc:.3f}" if ci else f"{auc:.2f}", ha = "center", fontsize = 15.5, fontweight = "bold")
        ax.text(0.392, y, name, ha = "right", va = "center", fontsize = 15.5, fontweight = "bold" if ci else "normal")

    # Adds the 0.5 axis line of random guessing, sets the limits, makes the spines inivisble, and adds a label
    ax.axvline(0.5, color = LIGHT_GREY, lw = 1.5, ls = "--", zorder = 0)
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(-0.6, 4.9)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Cross-validated AUC-ROC score")
    save(fig, "auc_by_kind")

# My model (filled dot) vs other tools (hollow dot) on the same variants and folds
def benchmark(w = 9.51, h = 4.60):

    # Scores for my model vs the other tools, with the difference between them shown
    rows = [("CADD (all kinds)", 0.749, 0.683, "+0.066"), ("CADD (TTN stop codons)", 0.741, 0.668, "+0.073"),
            ("Exon use, PSI (TTN)", 0.742, 0.692, "+0.050"), ("Curators' rule (TTN)", 0.742, 0.681, "+0.060"),
            ("CADD (hard variants)", 0.703, 0.519, "+0.184"), ("REVEL (missense)", 0.776, 0.755, "tie"),
            ("AlphaMissense (missense)", 0.776, 0.790, "tie"), ("CADD (missense)", 0.776, 0.730, "tie")]

    # Plots as a matplotlib figure
    fig = plt.figure(figsize = (w, h))
    ax = fig.add_axes([3.2 / w, 0.15, 1 - 4.25 / w, 0.75])

    # Creates a visual gap between the first 5 comparisons and last 3 ones, which are ties
    ys = np.arange(8)[::-1].astype(float)
    ys[5:] -= 0.45

    # Iterates over each comparison in the group of all rows
    for y, (name, mine, theirs, diff) in zip(ys, rows):

        # Searches to see if the model is better
        better = diff != "tie"

        # Use pink if better, and pale if it's a tie. 
        ax.plot([theirs, mine], [y, y], color = PINK if better else PALE, lw = 4, zorder = 1)

        # Draws the dots for both
        ax.scatter(theirs, y, s = 170, facecolor = "white", edgecolor = GREY, lw = 2, zorder = 3)
        ax.scatter(mine, y, s = 210, color = RED if better else NAVY, zorder = 4)

        # Adds the text and difference label
        ax.text(0.488, y, name, ha = "right", va = "center", fontsize = 14.5)
        ax.text(0.86, y, diff, va = "center", fontsize = 15, fontweight = "bold" if better else "normal", color = RED if better else MUTED)

    # Sets axes, comparison lines, removes spine, adds the graph ticks, and the label
    ax.axhline(ys[4] - 0.72, color = LIGHT_GREY, lw = 1.1, xmin = -0.57, xmax = 1.17, clip_on = False)
    ax.set_xlim(0.49, 0.85)
    ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("AUC, same variants and folds")

    # Legend to show what colors/circles mean
    fig.legend([Line2D([], [], marker = "o", ls = "", ms = 12, color = RED), Line2D([], [], marker = "o", ls = "", ms = 11, mfc = "white", mec = GREY, mew = 2)],
               ["my model", "other tool"], loc = "upper left", bbox_to_anchor = (3.19 / w, 1.01), ncol = 2, frameon = False, fontsize = 14.5)
    save(fig, "benchmark")


# Visualizes the 95% confidence intervals for how common HCM variants are across my model's low (0.0 -- 0.20), 
# medium (0.20 -- 0.80), and high (0.80+) score groups. 
def patients(w = 11.22, h = 4.70):

    # Reads the csv of patients, categorizes in groups based on pathogenicity score
    table = pd.read_csv(os.path.join("results", "patient_test_never_seen.csv"))
    names = [("High", "score 0.80 or more", RED), ("Middle", "0.20 to 0.80", GREY), ("Low", "under 0.20", BLUE)]

    # Plots the figures and adds axes
    fig = plt.figure(figsize = (w, h))
    ax = fig.add_axes([1.95 / w, 0.18, 1 - 4.55 / w, 0.76])

    # Runs over each row in the zip file of different score regions
    for y, (name, sub, color), (_, row) in zip([2, 1, 0], names, table.iterrows()):

        # Find how many times more common HCM patients are in that region
        ratio, lo, hi = row["times more common"], row["95% low"], row["95% high"]
        big = name == "High"

        # Plots the graph, and adds labels that describe the ratio and confidence interval with numbers
        ax.plot([lo, hi], [y, y], color = color, lw = 4.5, solid_capstyle = "round")
        ax.scatter(ratio, y, s = 480 if big else 340, marker = "s", color = color, zorder = 3)
        ax.text(0.86, y + 0.12, name, ha = "right", va = "center", fontsize = 17, fontweight = "bold", color = color)
        ax.text(0.86, y - 0.22, sub, ha = "right", va = "center", fontsize = 13, color = MUTED)
        ax.text(32, y + 0.12, f"{ratio:.1f}×", va = "center", fontsize = 40 if big else 22, fontweight = "bold", color = color, clip_on = False)
        ax.text(32, y - 0.33, f"95% CI {lo:.1f} to {hi:.1f}", va = "center", fontsize = 13, color = MUTED, clip_on = False)

    # Sets the xscale to logarithimic, sits the x limit, 
    ax.set_xscale("log")
    ax.set_xlim(0.9, 22)
    ax.axvline(1, color = INK, lw = 1.5, zorder = 0)

    # Adds a label, x ticks, y limit, y ticks
    ax.text(1.06, -0.55, "1× (Same rate as the reference population)", fontsize = 13, color = MUTED, va = "center")
    ax.set_xticks([1, 2, 5, 10, 20], ["1×", "2×", "5×", "10×", "20×"])
    ax.minorticks_off()
    ax.set_ylim(-0.75, 2.55)
    ax.set_yticks([])

    # Removes the spine, adds label, saves figure
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("times more common in 6,112 HCM patients (log scale)", fontsize = 14.5)
    save(fig, "patients")

# Counts the confident held-out calls (score 0.90 or more, or 0.10 or less), right and wrong, with and without a report warning
def confident_calls():
    calls = pd.read_csv(os.path.join("results", "trust_test_cv.csv"))
    calls = calls[(calls["score"] >= 0.90) | (calls["score"] <= 0.10)]
    right = (calls["score"] >= 0.90) == (calls["y"] == 1)
    warned = calls["warnings"].notna()
    return {"clean": (int((right & ~warned).sum()), int((~right & ~warned).sum())),
            "warned": (int((right & warned).sum()), int((~right & warned).sum()))}

# Draws one waffle on an inch canvas. It includes filled navy circles for right calls, and hollow red circles for wrong calls
def waffle(ax, x0, top, right, wrong, pitch):
    i = np.arange(right + wrong)
    x = x0 + (i % 15 + 0.5) * pitch
    y = top - (i // 15 + 0.5) * pitch
    size = (0.7 * pitch * 72) ** 2
    ax.scatter(x[:right], y[:right], s = size, color = NAVY, lw = 0)
    ax.scatter(x[right:], y[right:], s = size, facecolor = "white", edgecolor = RED, lw = 1.8)

# Every confident held-out call, split by whether the report showed a warning
def warnings_waffle(w = 11.22, h = 4.70):
    counts = confident_calls()
    fig, ax = canvas(w, h)

    # Sizes in inches
    pitch = 0.235            
    top = h - 1.0           
    lefts = [0.15, 5.95]   

    # One waffle per pass
    for x0, (key, title) in zip(lefts, [("clean", "No warning"), ("warned", "Warning shown")]):
        right, wrong = counts[key]

        # Calls on waffle, and adds a text label with tht title and the amount of correctly classified variants for that group
        waffle(ax, x0, top, right, wrong, pitch)
        ax.text(x0, h - 0.12, title, va = "top", fontsize = 18, fontweight = "bold")
        ax.text(x0, h - 0.5, f"{right} of {right + wrong} right ({right / (right + wrong):.0%})", va = "top", fontsize = 16, fontweight = "bold", color = NAVY)

    # How many of all the confident mistakes got a warning
    caught, missed = counts["warned"][1], counts["clean"][1]

    # 15/row, finds the approx number of correct per row
    rows_right = int(np.ceil(sum(counts["warned"]) / 15))

    # Adds the label showing the amount of confident mistakes caught by this check
    y_note = (top - rows_right * pitch) / 2
    ax.text(lefts[1], y_note, f"{caught} of {caught + missed}", va = "center", fontsize = 30, fontweight = "bold", color = RED)
    ax.text(lefts[1] + 1.95, y_note, "confident mistakes were\ncaught by a warning", va = "center", fontsize = 14)

    # The key at the top right
    ax.legend([Line2D([], [], marker = "o", ls = "", ms = 10, color = NAVY), Line2D([], [], marker = "o", ls = "", ms = 10, mfc = "white", mec = RED, mew = 1.8)],
              ["right", "wrong"], loc = "upper right", bbox_to_anchor = (w - 0.1, h - 0.05), bbox_transform = ax.transData,
              ncol = 2, frameon = False, fontsize = 14)
    save(fig, "warnings_waffle")

# A small copy of the no-warning waffle with a see-through background
def mini_waffle(w = 2.30, h = 2.10):
    right, wrong = confident_calls()["clean"]
    fig, ax = canvas(w, h)
    pitch = h / 15.5
    waffle(ax, (w - 15 * pitch) / 2, h - 0.25 * pitch, right, wrong, pitch)
    save(fig, "tile_waffle", transparent = True)


# The 10 reason groups shown as rows of the heat map, in order from top to bottom
REASONS = ["Position along the gene", "Position in the protein", "Amino-acid change", "Splice-site distance", "DNA letters",
           "Exon number and NMD", "Heart use of this TTN exon", "TTN isoforms", "Titin region", "Mutation-rate signals"]

# IG heat map with one column per held-out variant, one row per reason, grouped by kind of variant
def ig_heatmap(w = 22.90, h = 4.20):

    # Loads the dataset, seperates into variant kinds, and classifies pathogenic/benign
    d = load("ig_heldout.csv")
    kinds = [("TTN/nonsense", "TTN stop codons"), ("MYH7/missense", "MYH7 missense"), ("MYBPC3/noncoding", "MYBPC3 noncoding"),
             ("MYBPC3/missense", "MYBPC3\nmissense"), ("other", "other\nkinds")]
    d["kind"] = np.where(d["kind"].isin([k for k, _ in kinds[:4]]), d["kind"], "other")
    d["disease"] = (d["label"] != "Benign").astype(int)

    columns, labels, blocks = [], [], []

    # For each kind of variant, sort it by disease and score (descending), and append where each group starts
    for k, name in kinds:
        block = d[d["kind"] == k].sort_values(["disease", "score"], ascending = False)
        blocks.append((name, len(columns), len(block)))

        # Adds the group's credits to the list and 6 blank columns
        columns += list(block[REASONS].values) + [np.full(len(REASONS), np.nan)] * 6
        labels += list(block["disease"]) + [np.nan] * 6

    # Adds the columns, draws plot, and uses proper indenting and axes
    grid = np.array(columns).T
    fig = plt.figure(figsize = (w, h))
    left, right = 2.6 / w, 0.95 / w
    ax = fig.add_axes([left, 0.04, 1 - left - right, 1 - 1.21 / h])

    # Linear segmented color map from blue to white to red to show the magnitude of the credits per reason.
    cmap = LinearSegmentedColormap.from_list("ig", [BLUE, "#FFFFFF", RED])

    # For each cell (one reason, one variant), color it from -0.25 (very blue, benign) to 0.25 (very red, pathogenic)
    image = ax.imshow(np.ma.masked_invalid(grid), aspect = "auto", cmap = cmap, vmin = -0.25, vmax = 0.25, interpolation = "nearest")

    # Set the y ticks, parameters, and adds no ticks to x
    ax.set_yticks(range(len(REASONS)), REASONS, fontsize = 14)
    ax.tick_params(axis = "y", length = 0)
    ax.set_xticks([])

    # Remove the box outline
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Add a thin box above the heat map showing the true label distribution for the variants, colored
    strip = fig.add_axes([left, 1 - 0.79 / h, 1 - left - right, 0.16 / h])
    strip.imshow(np.ma.masked_invalid(np.array(labels, dtype = float)[None, :]), aspect = "auto",
                 cmap = LinearSegmentedColormap.from_list("lab", [BLUE, RED]), interpolation = "nearest")
    strip.axis("off")

    fig.text(left - 0.08 / w, 1 - 0.71 / h, "label", ha = "right", va = "center", fontsize = 13, color = MUTED)

    # Start with the middle, add text showing the count only if it fits, and add the respective group name
    # (e.g. MYBPC3 noncoding, MYH7 Missense)
    for name, start, n in blocks:
        middle = left + (1 - left - right) * (start + n / 2) / len(labels)
        title = name if "\n" in name else f"{name}  ({n})"
        fig.text(middle, 1 - 0.57 / h, title, ha = "center", va = "bottom", fontsize = 13.5 if n > 30 else 11.5, fontweight = "bold")   

    # Using the same colors, draw a bar showing the graph's key, with the outline invisible    
    bar = fig.colorbar(image, cax = fig.add_axes([1 - right + 0.22 / w, 0.10, 0.17 / w, 0.62]))
    bar.set_ticks([-0.25, 0, 0.25], labels = ["−25", "0", "+25"])
    bar.outline.set_visible(False)

    # Labels the key, and saves the heatmap
    fig.text(1 - right + 0.62 / w, 0.41, "IG credit (points)", rotation = 90, va = "center", fontsize = 12.5, color = MUTED)
    save(fig, "ig_heatmap")

# Proline rod case study demonstration
def rod_swarm(w = 8.20, h = 2.97):

    # Loads the csv of saved scores, and classifies into groups
    rod = load("rod_scores.csv")
    groups = [("HCM, adds a proline", rod[rod["rod_proline"] & (rod["label"] != "Benign")], RED),
              ("HCM, other change", rod[~rod["rod_proline"] & (rod["label"] != "Benign")], "#E38A93"),
              ("Benign", rod[rod["label"] == "Benign"], BLUE)]

    # Adds the figure and axes
    fig = plt.figure(figsize = (w, h))
    ax = fig.add_axes([2.25 / w, 0.72 / h, 1 - 2.4 / w, 1 - 0.84 / h])

    # Uses a random number generator to scatter variants at a score group that may otherwise overlap with each other
    rng = np.random.default_rng(3)
    for y, (name, g, color) in zip([2, 1, 0], groups):
        ax.scatter(g["score"], y + rng.uniform(-0.22, 0.22, len(g)), s = 34, color = color, lw = 0)

        # Added the group name and count underneath the group name
        ax.text(-0.04, y + 0.1, name, ha = "right", va = "center", fontsize = 14, fontweight = "bold" if y == 2 else "normal")
        ax.text(-0.04, y - 0.25, f"n = {len(g)}", ha = "right", va = "center", fontsize = 12, color = MUTED)

    # Adds the axis vertical line at 0.80 with label with x and y limits
    ax.axvline(0.8, color = INK, lw = 1.2, ls = "--")
    ax.text(0.81, 2.55, "0.80", fontsize = 12, va = "center")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.5, 2.75)

    # No ticks or spine, label, and save
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("MYH7 held-out score (cross-validation)", fontsize = 14)
    save(fig, "rod_swarm")

# Final model's score for every possible MYH7 missense change. One column per amino acid, one row per new amino acid
def myh7_heatmap(w = 14.30, h = 5.50):

    # Reads the csv including all MYH7 changes scored by the final models
    d = pd.read_csv(os.path.join("results", "myh7_all_missense_scores.csv"))
    d = d[d["alt_aa"].notna() & d["ref_aa"].notna()]
    amino = list("PGAVLIMFWYCSTNQDEKRH")

    # Creates a 20 x 1935 grid, with 20 amino acids and 1935 positions to fit an amino acid in MYH7.
    grid = np.full((20, 1935), np.nan)

    # For the same amino acid and position, average the score and reset index
    for r in d.groupby(["codon", "alt_aa"])["score"].mean().reset_index().itertuples():

        # Checks that the amino acid in list "amino", then writes down the score
        if r.alt_aa in amino:
            grid[amino.index(r.alt_aa), int(r.codon) - 1] = r.score

    # Plots the figure, adds the distance and indentation, and axes
    fig = plt.figure(figsize = (w, h))
    left, right, top = 0.6 / w, 1.25 / w, 0.5 / h
    ax = fig.add_axes([left, 0.13, 1 - left - right, 0.82 - top])

    # Colors each change based on the amount of credits
    image = ax.imshow(grid, aspect = "auto", cmap = RISK, vmin = 0, vmax = 1, interpolation = "nearest")

    # Sets the ticks for the x and y axis, adds labels on the right to identify the amino acid, constructs a box around proline
    # variants, and shows labels for the x and y axis.
    ax.set_yticks(range(20), amino, fontsize = 12.5)
    ax.get_yticklabels()[0].set(fontweight = "bold", color = RED, fontsize = 17)
    ax.add_patch(Rectangle((838, -0.5), 1097, 1, fill = False, ec = INK, lw = 2.4))
    ax.set_xticks([1, 500, 1000, 1500, 1935], ["1", "500", "1,000", "1,500", "1,935"])
    ax.set_xlabel("MYH7 amino acid")
    ax.set_ylabel("new amino acid", fontsize = 14)
    ax.tick_params(axis = "y", length = 0) 

    # Makes the spine for left and bottom invisble
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(False)

    # Thin box for the domain bar
    bar = fig.add_axes([left, 0.13 + 0.82 - top + 0.012, 1 - left - right, top * 0.82])

    # The motor domain (head), and coiled-coil rod are highlighted underneath their respective position ranges.
    for a, b, name, color in [(85, 778, "Motor domain (head)", NAVY), (839, 1935, "Coiled-coil rod (tail)", BLUE)]:
        bar.add_patch(Rectangle((a, 0), b - a, 1, color = color))
        bar.text((a + b) / 2, 0.5, name, ha = "center", va = "center", color = "white", fontsize = 15, fontweight = "bold")

    # Adds a key on the right and saves
    bar.set_xlim(-0.5, 1934.5)
    bar.axis("off")
    cbar = fig.colorbar(image, cax = fig.add_axes([1 - right + 0.16 / w, 0.13, 0.18 / w, 0.82 - top]))
    cbar.set_ticks([0, 0.5, 1])
    cbar.outline.set_visible(False)
    fig.text(1 - right + 0.95 / w, 0.13 + (0.82 - top) / 2, "model score", rotation = 90, va = "center", fontsize = 13, color = MUTED)
    save(fig, "myh7_heatmap")

# Shows the hypothesis 2 test
def h2_dots(w = 10.65, h = 2.81):

    # Reads the csv, finds the important spots for MYH7, reads the h2_results csv
    d = pd.read_csv(os.path.join("results", "h2_variants.csv"))
    d = d[d["gene"] == "MYH7"]
    spots = pd.read_csv(os.path.join("results", "myh7_all_missense_scores.csv"))[["chrom", "pos", "ref", "alt", "codon"]]
    d = d.merge(spots, on = ["chrom", "pos", "ref", "alt"], how = "inner")
    test = pd.read_csv(os.path.join("results", "h2_results.csv")).iloc[0]

    # Differentiates between the domains, adds a plot of the figure and axes
    motor = d["domain"] == "Motor domain"
    rod = d["domain"] == "Coiled-coil rod"
    fig = plt.figure(figsize = (w, h))
    ax = fig.add_axes([0.98 / w, 0.30, 1 - 1.13 / w, 0.64])

    # Creates scatterplots of how the model ranks lever arm and outside (gray), the rod (blue) and red dots (motor)
    ax.scatter(d[~motor & ~rod]["codon"], d[~motor & ~rod]["protein_level"], s = 30, color = GREY, alpha = 0.8, lw = 0)
    ax.scatter(d[rod]["codon"], d[rod]["protein_level"], s = 30, color = BLUE, alpha = 0.75, lw = 0)
    ax.scatter(d[motor]["codon"], d[motor]["protein_level"], s = 30, color = RED, alpha = 0.8, lw = 0)

    # Iterates over each median, positions and color
    for median, (a, b), color in [(test["median_a"], (85, 778), RED), (test["median_b"], (779, 1935), BLUE)]:

        # Adds the median line and median text label
        ax.plot([a, b], [median, median], color = color, lw = 3)
        ax.text(b - 10, median + 0.05, f"median {median * 100:+.0f}", ha = "right", fontsize = 13.5, fontweight = "bold", color = color,
                bbox = dict(fc = "white", ec = "none", alpha = 0.85, pad = 1))

    # Writes the p-value for the Mann-Whitney U test using scientific notation
    power = int(np.floor(np.log10(test["p"])))
    ax.text(90, 1.08, f"Mann-Whitney p = {test['p'] / 10 ** power:.0f} × 10$^{{{power}}}$", fontsize = 13.5, va = "center", color = INK)

    # Adds the axes lines, x-limit, y-limit, and ticks for the credits
    ax.axhline(0, color = INK, lw = 0.9)
    ax.set_xlim(0, 1935)
    ax.set_ylim(-0.38, 1.2)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_yticks([-0.25, 0, 0.25, 0.5, 0.75, 1.0], ["−25", "0", "+25", "+50", "+75", "+100"])
    ax.set_ylabel("protein credit (pts)", fontsize = 14)

    # Paints two boxes underneath the main scatterplots, showing the motor domain and coiled-coil rod domain
    bar = fig.add_axes([0.98 / w, 0.135, 1 - 1.13 / w, 0.07])
    for a, b, name, color in [(85, 778, "Motor domain", RED), (839, 1935, "Coiled-coil rod", BLUE)]:
        bar.add_patch(Rectangle((a, 0), b - a, 1, color = color))
        bar.text((a + b) / 2, 0.5, name, ha = "center", va = "center", color = "white", fontsize = 14, fontweight = "bold")
    bar.set_xlim(0, 1935)
    bar.axis("off")

    fig.text(0.98 / w, 0.04, "MYH7 amino acid 1 to 1,935", fontsize = 13, color = MUTED)
    save(fig, "h2_dots")

# Shows how much credit IG gives the splice site for each MYBPC3 intron variant, based on how far into the intron it is
def splice(w = 10.65, h = 2.41):

    # Loads the csv of MYBPC3 splice variants, keeps only the variants inside an intron, and turns the distance back into 
    # a number of letters
    d = load("mybpc3_splice.csv")
    d = d[d["intronic"] > 0.5].copy()
    d["letters"] = np.round(np.expm1(d["intron_dist"])).clip(lower = 1)

    # Plots the figure and adds the axes
    fig = plt.figure(figsize = (w, h))
    ax = fig.add_axes([1.05 / w, 0.62 / h, 1 - 1.35 / w, (h - 0.75) / h])

    # Plots benign (blue) and HCM (red) variants, with a small random spread left and right so dots at the same distance don't stack
    rng = np.random.default_rng(1)
    for label, color in [("Benign", BLUE), ("HCM", RED)]:
        g = d[d["label"] == label]
        ax.scatter(g["letters"] * np.exp(rng.uniform(-0.12, 0.12, len(g))), g["Splice-site distance"], s = 38, color = color, alpha = 0.8, lw = 0)

    # Sets the x axis to a log scale, and shades the canonical splice site, which is 1 to 2 letters into the intron, with pink. 
    # I chose a log scale because the area of focus is x=1 and x=2, and a linear scale would make that hard to see
    ax.set_xscale("log")
    ax.set_xlim(0.7, 700)
    ax.axvspan(0.7, 2.5, color = PINK, alpha = 0.45, lw = 0)
    ax.text(1.32, -0.16, "canonical\nsplice site", ha = "center", va = "center", fontsize = 12, color = RED, fontweight = "bold")

    # Sets the y-limit and ticks (splice credit and distance), as well as the labels.
    ax.set_ylim(-0.32, 0.56)
    ax.set_yticks([-0.2, 0, 0.2, 0.4], ["−20", "0", "+20", "+40"])
    ax.set_ylabel("Splice credit (pts)", fontsize = 13)
    ax.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Letters into the intron", fontsize = 13, labelpad = 1)
    ax.axhline(0, color = INK, lw = 0.8)

    # The key at the top right
    ax.legend([Line2D([], [], marker = "o", ls = "", ms = 9, color = RED), Line2D([], [], marker = "o", ls = "", ms = 9, color = BLUE)],
              ["HCM", "benign"], loc = "upper right", frameon = False, fontsize = 13, ncol = 2)
    save(fig, "splice")

# Shows every TTN stop codon along titin, with the model predicting a variant as DCM going up and model predicting the variant as
# benign going down, with the line length as the score
def titin(w = 10.65, h = 2.11):

    # Loads the csv, and the 4 regions of titin as fractions of the protein, with each being assigned a color
    t = load("ttn_barcode.csv")
    regions = [("Z-disk", 0, 0.03, "#7F98C0"), ("I-band", 0.03, 0.436, "#9DB2D2"), ("A-band", 0.436, 0.935, NAVY), ("M-band", 0.935, 1, "#7F98C0")]
    fig, ax = canvas(w, h)

    # Sizes in inches
    left, width, mid, band = 0.9, w - 1.02, h / 2, 0.30
    reach = h / 2 - band / 2 - 0.10

    # Draws each region of the bar, and only labels the regions that are wide enough to fit their name
    for name, a, b, color in regions:
        ax.add_patch(Rectangle((left + a * width, mid - band / 2), (b - a) * width, band, color = color))
        if b - a > 0.1:
            ax.text(left + (a + b) / 2 * width, mid, name, ha = "center", va = "center", color = "white", fontsize = 14.5, fontweight = "bold")

    # Splits into DCM and benign, then drawing DCM up in red, and benign down in blue. How up/down it goes depends on the score
    dcm, benign = t[t["label"] != "Benign"], t[t["label"] == "Benign"]
    ax.vlines(left + dcm["x"] * width, mid + band / 2 + 0.03, mid + band / 2 + 0.03 + reach * dcm["score"], color = RED, lw = 0.8, alpha = 0.6)
    ax.vlines(left + benign["x"] * width, mid - band / 2 - 0.03, mid - band / 2 - 0.03 - reach * benign["score"], color = BLUE, lw = 0.8, alpha = 0.6)

    # Adds the names and counts on the left
    ax.text(left - 0.1, mid + 0.5, f"DCM\n{len(dcm)}", ha = "right", va = "center", color = RED, fontsize = 14, fontweight = "bold")
    ax.text(left - 0.1, mid - 0.5, f"Benign\n{len(benign)}", ha = "right", va = "center", color = BLUE, fontsize = 14, fontweight = "bold")
    save(fig, "titin")

# Shows all of the ClinVar VUS as dots, one block per kind, colored if my model made a confident call with no warning
def vus_dots(w = 10.65, h = 3.30):

    # Loads the csv, the kinds in order, and the order to sort the calls (disease first, then benign, then the rest)
    v = load("vus_calls.csv")
    kinds = [("MYH7/missense", "MYH7 missense"), ("MYBPC3/missense", "MYBPC3 missense"), ("MYBPC3/noncoding", "MYBPC3 noncoding"), ("TTN/nonsense", "TTN stop codons")]
    order = {"disease": 0, "benign": 1, "other": 2}

    # Sizes in inches. Shrinks the dot spacing until all 4 blocks fit in the height of the figure
    label_h = 0.30
    pitch = 0.12
    while sum(np.ceil((v["kind"] == k).sum() / int((w - 0.02) / pitch)) for k, _ in kinds) * pitch + 4 * label_h + 0.18 > h - 0.02:
        pitch -= 0.001
    per_row = int((w - 0.02) / pitch)

    fig, ax = canvas(w, h)
    y = h - 0.01

    # One block per pass: sorts the VUS, counts the confident calls, and writes the block's name and counts
    for kind, name in kinds:
        g = v[v["kind"] == kind].assign(o = lambda t: t["call"].map(order)).sort_values(["o", "score"], ascending = [True, False])
        n_dis, n_ben = int((g["call"] == "disease").sum()), int((g["call"] == "benign").sum())
        ax.text(0.01, y - label_h / 2, name, va = "center", fontsize = 13.5, fontweight = "bold")
        ax.text(w - 3.21, y - label_h / 2, f"{len(g):,} VUS", ha = "right", va = "center", fontsize = 13, color = MUTED)
        if n_dis + n_ben:
            ax.text(w - 1.33, y - label_h / 2, f"{n_dis} disease,", ha = "right", va = "center", fontsize = 13, color = RED, fontweight = "bold")
            ax.text(w - 0.01, y - label_h / 2, f"{n_ben} benign", ha = "right", va = "center", fontsize = 13, color = BLUE, fontweight = "bold")
        else:
            ax.text(w - 0.01, y - label_h / 2, "no confident calls", ha = "right", va = "center", fontsize = 13, color = MUTED, fontweight = "bold")
        y -= label_h

        # Each variant kind has red dots to represent pathogenic variants, blue dots for benign variants, and gray dots for VUS variants.
        for i, call in enumerate(g["call"]):
            color = RED if call == "disease" else BLUE if call == "benign" else LIGHT_GREY
            ax.add_patch(Circle((0.01 + (i % per_row + 0.5) * pitch, y - (i // per_row + 0.5) * pitch), pitch * 0.4, color = color, lw = 0))

        # Moves down past this block's rows to start the next block
        y -= int(np.ceil(len(g) / per_row)) * pitch + 0.06

    save(fig, "vus_dots")

# The color key under the 3D myosin (blue means tolerated, red means disease-causing)
def color_key(w = 3.20, h = 0.18):
    fig = plt.figure(figsize = (w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.linspace(0, 1, 600)[None, :], aspect = "auto", cmap = RISK)
    ax.axis("off")
    save(fig, "color_key")

# The 2 extra shades that make a flat rectangle read as a 3D block: a lit top face and a shaded right face
DEEP, LIT = "#17406F", "#4C7CB5"


# Draws one layer of the network as a 3D block. dx and dy are how far back the box leans, same for every block
# so they all look like they are sitting on the same table
def prism(ax, x, y, w, h, dx = 0.20, dy = 0.16, face = NAVY, top = LIT, side = DEEP):
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         facecolor = side, edgecolor = "none", zorder = 2))
    ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         facecolor = top, edgecolor = "none", zorder = 2))
    ax.add_patch(Rectangle((x, y), w, h, facecolor = face, edgecolor = "none", zorder = 3))


# A plain arrow from one point to another, used for both the straight ones and the 2 slanted ones into the join
def diag(ax, x0, y0, x1, y1):
    ax.annotate("", xy = (x1, y1), xytext = (x0, y0), zorder = 4,
                arrowprops = dict(arrowstyle = "-|>,head_width=0.22,head_length=0.45",
                                  color = MUTED, lw = 2.2, shrinkA = 0, shrinkB = 0))


# The 3 real structures laid out side by side, replacing the drawn sarcomere. Reads the pictures poster_3d.py made
def proteins(w = 10.65, h = 3.3):
    fig, ax = canvas(w, h)
    panels = [("myh7_struct.png", "\u03b2-myosin (MYH7)"),
              ("mybpc3_struct.png", "MyBP-C C5 (MYBPC3)"),
              ("ttn_struct.png", "Titin I27 (TTN)")]
    slot = w / 3

    # The band the pictures live in. The titles sit above it, so nothing can ever land on a structure
    low, high = 0.15, 2.80

    for i, (name, title) in enumerate(panels):
        img = plt.imread(os.path.join(FIGS, name))
        ih, iw = img.shape[0], img.shape[1]

        # Shrinks the picture until it fits inside its third, using whichever of width or height runs out first,
        # so the 3 structures keep their real shapes instead of being squashed
        box_w, box_h = slot - 0.5, high - low
        scale = min(box_w / iw, box_h / ih)
        pw, ph = iw * scale, ih * scale

        # Centers each picture in its third both ways, since the 3 come out different shapes
        x0 = i * slot + (slot - pw) / 2
        y0 = low + (box_h - ph) / 2
        ax.imshow(img, extent = [x0, x0 + pw, y0, y0 + ph], zorder = 2)
        ax.text(i * slot + slot / 2, 3.20, title, fontsize = 17, color = INK, ha = "center", va = "top", weight = "bold")

    # Imshow changes the axes, so the canvas is set back to inches afterwards
    ax.set_aspect("auto")
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    save(fig, "proteins")

# Draws an image showing the Cardiac CNN model, with the input, layers, and output
def cnn(w = 13.6, h = 4.3):
    fig, ax = canvas(w, h)
    CELL, STEP = 0.16, 0.18
    gx = 0.30

    # Used for centering
    TOP_MID, BOT_MID = 3.50, 1.45

    ax.text(0.05, 4.26, "DNA branch", fontsize = 19, color = NAVY, weight = "bold", va = "top")
    gtop = 3.90
    rows = {"A": 0, "C": 1, "G": 2, "T": 3}

    # Light blue background with custom sizing
    ax.add_patch(Rectangle((gx, gtop - 4 * STEP + 0.02), 11 * STEP - 0.02, 4 * STEP - 0.02,
                           facecolor = "#E7EEF8", edgecolor = "none", zorder = 1))

    # For each DNA and its row number, write down the DNA letters, in their corresponding positions
    for L, r in rows.items():
        ax.text(gx - 0.10, gtop - r * STEP - CELL / 2, L, fontsize = 11, color = INK, ha = "right", va = "center")

    # Adds a square to represent each letter
    for i, ch in enumerate("TTCACCTGAGG"):
        ax.add_patch(Rectangle((gx + i * STEP, gtop - rows[ch] * STEP - CELL), CELL, CELL,
                               facecolor = RED if i == 5 else NAVY, edgecolor = "none", zorder = 3))
        ax.text(gx + i * STEP + CELL / 2, 2.98, ch, fontsize = 12, color = RED if i == 5 else INK,
                ha = "center", va = "bottom", weight = "bold")
    ax.text(gx, 2.74, "201 letters, one-hot encoded", fontsize = 13, color = INK, va = "bottom")

    # For each text label, create an appropriately sized prism to visualize the layer
    for x, bw, bh, t1, t2 in [(2.95, 0.74, 1.15, "Conv1D", "16 filters, 11 wide"),
                              (4.70, 0.74, 1.15, "Conv1D", "16 filters, 7 wide"),
                              (6.45, 0.74, 0.58, "Max pool", "16 values")]:
        prism(ax, x, TOP_MID - bh / 2, bw, bh)
        ax.text(x + bw / 2, 2.86, t1 + "\n" + t2, fontsize = 13, color = INK, ha = "center", va = "top", linespacing = 1.4)

    # Draws a picture connecting the layers together with lines    
    for x0 in [2.45, 4.20, 5.95]:
        diag(ax, x0, TOP_MID, x0 + 0.45, TOP_MID)

    # Colors and a key that shows what color each letter is, for the grid
    ax.text(0.05, 2.12, "Feature branch", fontsize = 19, color = NAVY, weight = "bold", va = "bottom")
    SH = [NAVY, "#5F8BB7", "#A8C4E0", "#DCE8F4"]
    key = {"D": 0, "M": 1, "L": 2, "P": 3}

    # Creates a 7x7 squuare grid, adds squares with varied blue colors to represent the 49 features
    grid = ["DPMLPDL", "LMPDMLP", "PLDMLPM", "MDLPDML", "LPMLPLD", "DLPMMDP", "MPDLPML"]
    ftop = 1.95
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            ax.add_patch(Rectangle((gx + c * STEP, ftop - r * STEP - CELL), CELL, CELL,
                                   facecolor = SH[key[ch]], edgecolor = "none", zorder = 2))
    ax.text(gx, 0.45, "49 features", fontsize = 13, color = INK, va = "top")

    # Draw each layer, add its label, and connect them with lines
    for x, bw, bh, t1, t2 in [(2.95, 0.68, 0.95, "Linear", "49 \u2192 32"),
                              (4.70, 0.68, 0.58, "Linear", "32 \u2192 16")]:
        prism(ax, x, BOT_MID - bh / 2, bw, bh)
        ax.text(x + bw / 2, 0.89, t1 + "\n" + t2, fontsize = 13, color = INK, ha = "center", va = "top", linespacing = 1.4)
    for x0 in [2.45, 4.20]:
        diag(ax, x0, BOT_MID, x0 + 0.45, BOT_MID)

    # Creates the prism that the other prisms all connect to (final layer)
    prism(ax, 8.35, 2.475 - 0.525, 0.70, 1.05, face = INK, top = "#3F6DA3", side = "#060E1C")
    ax.text(8.70, 1.82, "Join 32\nLinear \u2192 3", fontsize = 13, color = INK, ha = "center", va = "top", linespacing = 1.4)
    diag(ax, 7.25, TOP_MID, 8.30, 2.80)
    diag(ax, 5.45, BOT_MID, 8.30, 2.15)

    ox, ow = 10.05, 3.35
    ax.text(ox + ow / 2, 3.95, "R403Q output", fontsize = 18, color = INK, ha = "center", va = "bottom", weight = "bold")

    # All the layers become an output, with the percent chance of each class displayed, and a bar to show that visually
    for i, (nm, pc, frac, col) in enumerate([("HCM", "97%", 0.97, RED), ("DCM", "<1%", 0.004, NAVY),
                                             ("Benign", "3%", 0.03, NAVY)]):
        by = 3.48 - i * 0.52
        ax.add_patch(Rectangle((ox, by), ow, 0.40, facecolor = "#E7EEF8", edgecolor = "none", zorder = 2))
        ax.add_patch(Rectangle((ox, by), max(ow * frac, 0.035), 0.40, facecolor = col, edgecolor = "none", zorder = 3))
        tc = "white" if i == 0 else INK
        ax.text(ox + 0.12, by + 0.20, nm, fontsize = 15, color = tc, va = "center", weight = "bold", zorder = 4)
        ax.text(ox + ow - 0.12, by + 0.20, pc, fontsize = 15, color = tc, ha = "right", va = "center", weight = "bold", zorder = 4)

    # Connects the final layer to the output with a line, adds a label, and saves
    diag(ax, 9.20, 2.475, 9.98, 2.475)
    ax.text(ox + ow / 2, 2.18, "Score = 1 \u2212 P(benign),\naveraged over 3 models",
            fontsize = 13, color = INK, ha = "center", va = "top", linespacing = 1.4)
    save(fig, "cnn")

# Compares how well six explanation methods satisfy the Completeness Axiom, with IG in red
def xai_completeness(w = 7.34, h = 3.60):

    # Names, methods, and loading results
    d = load("xai_compare.csv").sort_values("median gap")
    short = {"Integrated Gradients": "Integrated\nGradients", "gradient x input": "gradient\nx input",
             "SmoothGrad": "Smooth\nGrad", "KernelSHAP": "Kernel\nSHAP"}
    meth = [short.get(m, m) for m in d["method"]]
    gap = d["median gap"].to_numpy()

    # Mine is red, the five others are grey 
    col = [RED if m == "Integrated Gradients" else GREY for m in d["method"]]

    # Sizes in inches
    names_height = 1.02
    label_width = 1.70
    right_margin = 0.25

    # Plots the figure and adds axes
    fig = plt.figure(figsize = (w, h))
    ax = fig.add_axes([label_width / w, names_height / h,
                       1 - (label_width + right_margin) / w, 1 - (names_height + 0.33) / h])

    # Log axis is used, with a minimum floor so it can be drawn
    floor = 3e-4
    g = [max(v, floor) for v in gap]
    ax.bar(range(len(g)), g, 0.62, color = col, zorder = 3)

    # Prints the real number above each bar
    for i, v in enumerate(gap):
        ax.text(i, g[i] * 1.5, ("%.4f" % v) if v < 0.01 else ("%.2f" % v), ha = "center",
                fontsize = 15, fontweight = "bold", color = RED if col[i] == RED else MUTED)

    # Log scale, limits, ticks, labels, grid, and saving
    ax.set_yscale("log")
    ax.set_ylim(floor, 40)
    ax.set_yticks([0.001, 0.01, 0.1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"])
    ax.set_xticks(range(len(meth)), meth, fontsize = 14)
    ax.get_xticklabels()[0].set_color(RED)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.tick_params(axis = "x", length = 0)
    ax.set_ylabel("Completeness gap\nLog scale, lower is better", fontsize = 14.5)
    ax.grid(axis = "y", color = LIGHT_GREY, lw = 0.9, zorder = 0)
    save(fig, "xai_completeness")

# What one of my scores is worth as ACMG evidence, per gene and variant kind
def acmg_strength(w = 10.65, h = 6.25):

    d = load("acmg_tiers.csv").set_index("cell")
    rows = [(c, int(d.loc[c, "BP4_pts"]), int(d.loc[c, "PP3_pts"]),
             "assay" if c == "MYBPC3 splice region" else None)
            for c in ["TTN stop codons", "MYBPC3 splice region", "MYH7 missense"]]

    fig = plt.figure(figsize = (w, h))
    ax = fig.add_axes([3.05 / w, 1.00 / h, 1 - 3.35 / w, 1 - 1.95 / h])

    # The three ACMG zones
    for x0, x1, c in [(-7, -0.5, BEN_BG), (-0.5, 5.5, VUS_BG), (5.5, 10, PATH_BG)]:
        ax.axvspan(x0, x1, color = c, zorder = 0)
    for xm, t in [(-3.75, "Likely benign"), (2.5, "Uncertain (VUS)"), (7.75, "Likely pathogenic")]:
        ax.text(xm, 1.035, t, transform = ax.get_xaxis_transform(), ha = "center",
                va = "bottom", fontsize = 15, color = MUTED)
    ax.axvline(0, color = INK, lw = 1.6, zorder = 4)

    ypos, labels, y = [], [], 0
    for name, ben, path, extra in rows:
        ax.barh(y, ben, 0.46, color = NAVY, zorder = 3)
        ax.barh(y, path, 0.46, color = RED, zorder = 3)
        ax.text(ben - 0.22, y, str(ben), ha = "right", va = "center",
                fontsize = 19, weight = "bold", color = NAVY)
        ax.text(path + 0.22, y, "+" + str(path), ha = "left", va = "center",
                fontsize = 19, weight = "bold", color = RED)
        ypos.append(y); labels.append(name)

        if extra == "assay":
            y -= 0.66
            ax.barh(y, 2, 0.46, color = "none", edgecolor = RED, lw = 2.4,
                    hatch = "///", zorder = 3)
            ax.text(2.22, y, "+2", ha = "left", va = "center",
                    fontsize = 19, weight = "bold", color = RED)
            ypos.append(y)
            labels.append("base-editing splicing assay\nin human heart cells")
        y -= 1.18

    # Setting the ticks, parameters, and showing how my results compare to the real-life lab assay
    ax.set_yticks(ypos, labels, fontsize = 16)
    for t, l in zip(ax.get_yticklabels(), labels):
        if l.startswith("base-editing"):
            t.set_fontsize(13); t.set_color(MUTED); t.set_style("italic")
    ax.tick_params(axis = "y", length = 0)
    ax.set_ylim(min(ypos) - 0.85, max(ypos) + 0.75)
    ax.set_xlim(-7, 10)
    ax.set_xticks([-6, -4, -2, 0, 2, 4, 6, 8, 10])
    ax.tick_params(axis = "x", labelsize = 14, colors = MUTED)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(LIGHT_GREY)
    ax.set_xlabel("ACMG evidence points that my model contributes",
                  fontsize = 15, color = INK, labelpad = 8)

    # Bracket pointing to the lab assay
    ax.plot([3.52, 3.52], [-1.18, -1.84], color = RED, lw = 2.4, zorder = 5)
    ax.plot([3.25, 3.52], [-1.18, -1.18], color = RED, lw = 2.4, zorder = 5)
    ax.plot([3.25, 3.52], [-1.84, -1.84], color = RED, lw = 2.4, zorder = 5)
    ax.text(3.75, -1.19, "Same evidence tier\nas a wet-lab assay",
            fontsize = 16, weight = "bold", color = RED, va = "top", linespacing = 1.25)
    ax.text(3.75, -1.93, "Yamamoto et al. Table S3:\nOddsPath 8.0, PS3_moderate.\n",
            fontsize = 11.5, color = MUTED, va = "top", linespacing = 1.3)
    save(fig, "acmg_strength")