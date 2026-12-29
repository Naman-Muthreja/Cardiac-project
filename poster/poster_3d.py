# poster_3d.py makes the 3 PyMOL pictures for the poster: the DNA around R403Q, the full myosin colored by my model's
# scores, and a close-up of the rod with the HCM proline variants. 
import os
import numpy as np
import pandas as pd
import requests
from pymol import cmd


# Where the pictures are saved
DATA = os.path.join("results", "poster")
FIGS = os.path.join(DATA, "figs")
MODEL = os.path.join(DATA, "myh7_full_model.pdb")
SOLVED = os.path.join("results", "8ACT.pdb")

# Written how pyMol wants them
NAVY, BLUE, RED, PALE = "0x1F4F8F", "0x2E62A6", "0xC81D2C", "0xF5F5F5"

# Amino acids scoring 0.25 or less are fully blue, 0.95 or more fully red
LOW, HIGH = 0.25, 0.95

# Gets the MYH7 protein sequence (1,935 amino acids) from UniProt, entry P12883
def myh7_sequence():
    fasta = requests.get("https://rest.uniprot.org/uniprotkb/P12883.fasta", timeout = 30).text

    # The first line of a fasta file is a name, so it is skipped and the rest is joined into one string
    return "".join(fasta.split("\n")[1:])


# Downloads the solved structure of the two myosin heads and the start of the tail (PDB 8ACT)
def get_solved():
    if not os.path.exists(SOLVED):
        r = requests.get("https://files.rcsb.org/download/8ACT.pdb", timeout = 60)
        r.raise_for_status()
        with open(SOLVED, "w") as f:
            f.write(r.text)


# Gets the alpha carbon of every amino acid in a selection, which gives one 3D point per amino acid
def ca(selection):
    return cmd.get_coords(f"({selection}) and name CA")


# The solved structure stops partway down the tail, so this builds the rest of the rod as a straight helix
# and lines it up so it continues from where the solved tail end
def place_rod(seq, chain, start, end_point, axis):
    name = f"rod{chain}"

    # Builds a perfect helix (ss = 1) out of the rest of the sequence, numbered from where the solved part stops
    cmd.fab(seq[start - 1:], name, ss = 1, resi = start, chain = chain)
    atoms, helix = cmd.get_coords(name), ca(name)

    # Finds which way the new helix points (its long direction), and flips it if it points backwards
    center = helix.mean(axis = 0)
    direction = np.linalg.svd(helix - center)[2][0]
    if np.dot(helix[-1] - helix[0], direction) < 0:
        direction = -direction

    # Makes a rotation that turns the helix's direction onto the direction of the solved tail
    v, c = np.cross(direction, axis), np.dot(direction, axis)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    rotation = np.eye(3) + k + k @ k * ((1 - c) / np.dot(v, v))

    # Rotates every atom, then slides the helix so its first amino acid sits just past the end of the solved tail
    atoms = (atoms - center) @ rotation.T
    first = (helix[0] - center) @ rotation.T
    cmd.load_coords(atoms - first + end_point + axis * 1.5, name)


# Puts the solved heads and the built rod together, and stores each amino acid's average score in the B-factor column
# (a spare number every atom has in a PDB file), so PyMOL can color by it later
def build_model():
    get_solved()
    seq = myh7_sequence()

    # Loads the solved structure, and removes water, extra molecules and hydrogens
    cmd.load(SOLVED, "m")
    cmd.remove("solvent or hetatm or hydro")

    # Finds the direction of the solved tail from both chains, and makes sure it points away from the heads
    tail = np.vstack([ca("m and chain A and resi 860-906"), ca("m and chain B and resi 860-898")])
    axis = np.linalg.svd(tail - tail.mean(axis = 0))[2][0]
    if np.dot(ca("m and chain A and resi 900-906").mean(0) - ca("m and chain A and resi 860-866").mean(0), axis) < 0:
        axis = -axis

    # Chain A's solved part ends at amino acid 906 and chain B's at 898, so each rod starts right after that
    place_rod(seq, "A", 907, ca("m and chain A and resi 906")[0], axis)
    place_rod(seq, "B", 899, ca("m and chain B and resi 898")[0], axis)
    cmd.create("full", "m or rodA or rodB")
    cmd.delete("m rodA rodB")

    # Averages my model's score over every possible missense change at each amino acid (codon)
    scores = pd.read_csv(os.path.join("results", "myh7_all_missense_scores.csv"))
    mean = scores[scores["alt_aa"].notna()].groupby("codon")["score"].mean()

    # Sets every atom's B-factor to -1 first (no score), then puts the average score on the two myosin chains
    cmd.alter("full", "b = -1")
    cmd.alter("full and chain A+B", "b = mean_score.get(int(resi), -1)", space = {"mean_score": mean.to_dict()})
    cmd.save(MODEL, "full")
    cmd.delete("all")


# Cuts away the empty see-through border around a picture so it is easy to place in PowerPoint
def crop(path):
    from PIL import Image
    image = Image.open(path)
    image.crop(image.getchannel("A").getbbox()).save(path)

# Picture settings used by all 3 images: see-through background, soft light, and no shadows
def look():
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("ray_shadows", 0)
    cmd.set("antialias", 2)
    cmd.set("ambient", 0.45)
    cmd.set("direct", 0.6)
    cmd.set("specular", 0.1)


# The full myosin: surfaces for the heads, thick tubes for the rod, and each amino acid colored blue (tolerated) to red (disease)
def myosin(width = 3000, height = 1250):
    cmd.reinitialize()
    cmd.load(MODEL, "f")
    cmd.hide("everything")

    # Heads (amino acids 1 to 906) as a surface, and the rod (907 to 1935) as thick cylinders
    cmd.show("surface", "chain A+B and resi 1-906")
    cmd.set("cartoon_cylindrical_helices", 1)
    cmd.set("cartoon_helix_radius", 4.5)
    cmd.show("cartoon", "chain A+B and resi 907-1935")

    # The light chains (C to F) are other proteins that hold onto myosin, so they are shown in grey
    cmd.show("surface", "chain C+D+E+F")
    cmd.color("grey85", "chain C+D+E+F")

    # Colors by score from blue to red, and grey for amino acids with no score
    cmd.spectrum("b", f"{BLUE} {PALE} {RED}", "chain A+B and b > -0.5", minimum = LOW, maximum = HIGH)
    cmd.color("grey70", "chain A+B and b < -0.5")
    cmd.set("surface_color", -1)
    cmd.set("cartoon_color", -1)
    look()

    # Turns the camera so the heads are on the right and the rod reaches left
    cmd.orient("f")
    cmd.zoom("chain A+B and resi 1-906", 0)
    cmd.turn("y", 180)
    cmd.move("x", 125)
    cmd.move("z", -250)
    path = os.path.join(FIGS, "myosin_3d.png")
    cmd.png(path, width = width, height = height, dpi = 300, ray = 1)
    cmd.delete("all")
    crop(path)
    print("saved myosin_3d")

# A close-up of amino acids 1572 to 1612 of the rod, with the HCM proline variants as red balls
def rod(width = 6000, height = 2750):
    cmd.reinitialize()
    cmd.load(MODEL, "f")
    cmd.create("rod", "chain A+B and resi 1572-1612")
    cmd.delete("f")
    cmd.hide("everything")

    # Works out the helix shape and shows it as a ribbon colored by score
    cmd.dss("rod")
    cmd.show("cartoon", "rod")
    cmd.spectrum("b", f"{BLUE} {PALE} {RED}", "rod and b > -0.5", minimum = LOW, maximum = HIGH)
    cmd.set("cartoon_color", -1)

    # Finds the HCM proline variants in this stretch, and puts a red ball on each of those amino acids
    r = pd.read_csv(os.path.join(DATA, "rod_scores.csv"))
    hcm = r[r["rod_proline"] & (r["label"] != "Benign") & r["codon"].between(1572, 1612)]["codon"].astype(int)
    balls = "rod and name CA and resi " + "+".join(map(str, hcm))
    cmd.show("spheres", balls)
    cmd.set("sphere_scale", 1.55, balls)
    cmd.color(RED, balls)
    look()

    # Tilts the camera a little so the helices look 3D instead of flat
    cmd.set("field_of_view", 35)
    cmd.orient("rod")
    cmd.turn("x", 15)
    cmd.turn("y", 40)
    cmd.zoom("rod", 1)
    path = os.path.join(FIGS, "rod_3d.png")
    cmd.png(path, width = width, height = height, dpi = 300, ray = 1)
    cmd.delete("all")
    crop(path)
    print("saved rod_3d")

# Dna() creates a 3D visualization of R403Q DNA, with sticks representing the bonds between corresponding bases, 
# organized in a double helix shape. Red represents the variant.
def dna(width = 6500, height = 2250):
    cmd.reinitialize()

    # The window is 201 letters with the variant at letter 100, so 90 to 111 keeps 10 letters on each side of it
    seq = pd.read_csv(os.path.join(DATA, "r403q_window.csv"))["sequence"][0][90:111]

    # Builds a perfect B-form DNA double helix from those letters
    cmd.fnab(seq, name = "dna", mode = "DNA", form = "B", dbl_helix = 1)
    cmd.remove("hydro")
    cmd.hide("everything")

    # Shows the backbone as a tube and the bases (the letters) as sticks
    cmd.set("cartoon_ring_mode", 3)
    cmd.set("cartoon_nucleic_acid_mode", 4)
    cmd.set("cartoon_tube_radius", 0.9)
    cmd.show("cartoon", "dna")
    backbone = "name P+OP1+OP2+O5'+O3'+C5'+C4'+C3'+C2'+C1'+O4'"
    cmd.show("sticks", f"dna and not ({backbone})")
    cmd.set("stick_radius", 0.28)
    cmd.color(NAVY, "dna")
    cmd.color("0xE4EAF2", f"dna and not ({backbone})")

    # Finds the middle letter on the first strand (number 11 of 21) and its partner on the other strand, which runs backwards
    chains = cmd.get_chains("dna")
    first = sorted({int(a.resi) for a in cmd.get_model(f"dna and chain {chains[0]}").atom})
    second = sorted({int(a.resi) for a in cmd.get_model(f"dna and chain {chains[1]}").atom})

    # PyMOL needs a backslash before negative numbers, so this adds one
    resi = lambda n: str(n).replace("-", "\\-")
    pair = f"(dna and chain {chains[0]} and resi {resi(first[10])}) or (dna and chain {chains[1]} and resi {resi(second[-11])})"

    # Colors that base pair red and makes it a little thicker so it stands out
    cmd.color(RED, pair)
    cmd.set("cartoon_ring_color", RED, pair)
    cmd.set("stick_radius", 0.42, pair)
    look()
    cmd.set("direct", 0.7)
    cmd.orient("dna")
    cmd.zoom("dna", 1)
    path = os.path.join(FIGS, "dna_3d.png")
    cmd.png(path, width = width, height = height, dpi = 300, ray = 1)
    cmd.delete("all")
    crop(path)
    print("saved dna_3d")

# The 3 proteins; solved structures. 8ACT is the myosin I already use above, IGXE is the cardiac-specific C5 domain of MyBP-C, 
# and 1TIT is the I27 spring domain from titin's I-band
STRUCTS = [("8ACT", "myh7", RED), ("1GXE", "mybpc3", RED), ("1TIT", "ttn", BLUE)]


# Downloads a PDB entryand gives back where it is saved
def get_pdb(code):
    path = os.path.join("results", code + ".pdb")
    if not os.path.exists(path):
        r = requests.get(f"https://files.rcsb.org/download/{code}.pdb", timeout = 60)
        r.raise_for_status()
        with open(path, "w") as f:
            f.write(r.text)
    return path


# Makes one picture per protein
def structures(width = 1400, height = 1700):
    for code, gene, color in STRUCTS:
        cmd.reinitialize()
        cmd.load(get_pdb(code), "raw")

        # 1GXE and 1TIT were solved by NMR, so the file holds several versions of the same protein stacked on top
        # of each other. Create copies just the first one, then delete the stack
        cmd.create("s", "raw", 1, 1)
        cmd.delete("raw")

        # 8ACT holds 2 whole myosins, so I keep one motor domain only
        if code == "8ACT":
            cmd.remove("not (chain A and resi 1-780)")

        # Drops water and anything that isn't protein so only the fold is left
        cmd.remove("solvent or not polymer")
        cmd.hide("everything")
        cmd.show("cartoon", "s")
        cmd.color(color, "s")
        look()

        # Orient turns the structure so its longest side lies across the picture, then zoom fills the frame
        cmd.orient("s")
        cmd.zoom("s", 3)
        out = os.path.join(FIGS, gene + "_struct.png")
        cmd.ray(width, height)
        cmd.png(out, dpi = 300)
        crop(out)
        print("saved", out)

# Builds the model once, then makes all 3 pictures 
def make_all():
    os.makedirs(FIGS, exist_ok = True)
    if not os.path.exists(MODEL):
        build_model()
    dna()
    myosin()
    rod()
    structures()