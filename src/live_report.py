"""
Live_report.py is for live report generation. Pick a demo variant or a VUS from the list, or type one,
 and the model scores it, explains it with Integrated Gradients and shows the full clinical report in a few seconds.

"""
import os
import sys
import html
import tempfile
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import explain
import report
import vus as V
import Revel_cadd_alphamissense_bench as bench

# Flask is for building the website
from flask import Flask, request

# Styles the live report page
APP_CSS ="""
.app { max-width: 720px; margin: 32px auto; background: #fff; padding: 40px 48px 48px; box-shadow: 0 1px 3px rgba(22,33,58,.18); }
.sub { color: var(--muted); margin: 6px 0 4px; max-width: 60ch; }
.app h2 { margin-top: 28px; }

.app h1 { font-family: inherit; font-weight: 700; font-size: 28px; }
.app h2 { font-family: inherit; font-weight: 600; font-size: 16px; }
select:focus, input:focus, button:focus { outline: 2px solid #4F86C6; outline-offset: 1px; }

form { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
select, input { font-family: inherit; font-size: 14px; padding: 8px 10px; border: 1px solid #B8C0CC; border-radius: 4px; background: #fff; color: var(--ink); }
#pick { flex: 1 1 360px; }

button { font-family: inherit; font-size: 14px; font-weight: 600; padding: 9px 16px; border: 0; border-radius: 4px; background: #4F86C6; color: #fff; cursor: pointer; }
button:hover { background: #4374AE; }
button:disabled { background: var(--muted); cursor: wait; }

.drop { flex: 1 1 100%; display: block; border: 1px solid #C9D1DC; border-radius: 6px; background: #F7F9FC; padding: 28px; text-align: center; cursor: pointer; }
.drop.over { border-color: #4F86C6; background: #EEF3FA; }
.drop input { display: none; }
.drop strong { display: block; font-size: 15px; }
.drop span { color: var(--muted); font-size: 12px; }

.results li { margin: 4px 0; }
.results .no { color: var(--muted); }
"""

# Javascript for the project is used for drop-zone highlighting, the chosen file's name, and a "working" note on the buttons
APP_JS = """
const drop = document.getElementById('drop'), file = document.getElementById('file');
['dragenter', 'dragover'].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove('over'); }));

drop.addEventListener('drop', ev => { file.files = ev.dataTransfer.files; file.dispatchEvent(new Event('change')); });
file.addEventListener('change', () => { if (file.files.length) document.getElementById('dropname').textContent = file.files[0].name; });

document.querySelectorAll('form').forEach(f => f.addEventListener('submit', () => {
  const b = f.querySelector('button'); b.disabled = true; b.textContent = 'Working...'; }));
document.querySelectorAll('button').forEach(b => b.dataset.label = b.textContent);

window.addEventListener('pageshow', () => document.querySelectorAll('button').forEach(b => { b.disabled = false; b.textContent = b.dataset.label; }));
window.addEventListener('dragover', ev => ev.preventDefault());
window.addEventListener('drop', ev => ev.preventDefault());
"""

# Path directories, and app
ROOT = os.path.join(HERE, "..")
app = Flask(__name__)
STATE = {}

def load():

    # Reads the csv of the variants, seperates the data into different dfs (train, test, demo),  gets the feature tables, 
    # loads the three trained models, and gets the tool scores (REVEL, CADD, AlphaMissense)
    matched = pd.read_csv(os.path.join(ROOT, "data", "processed", "matched_seed42.csv"))
    setup = explain.final_setup(matched)
    models = explain.load_final_models(matched, setup)
    tools = bench.check_tool_scores(matched, bench.fetch_tool_scores(matched))

    # Reads the CSV of held out predictions, to find the AUC-ROC score for the report
    cv = pd.read_csv(os.path.join(ROOT, "results", "cv_predictions.csv"))

    # Puts several items into the STATE dictionary, build_context() to build the context for the clinical report generation 
    # (like warnings), typical_benign() for the typical benign variant, and feature names
    STATE.update(matched = matched, setup = setup, models = models, ctx = report.build_context(matched, setup, cv, tools),
                 typical = explain.typical_benign(setup["F_fit"], setup["fit_df"]),
                 names = list(setup["raw"](setup["test_df"]).columns))

    # For each of the demo variants, write down the Demo Variant number, and the genomic information
    choices = [("demo", i, f"Demo Variant #{i + 1:03d}: {r.gene} {r.chrom}:{r.pos} {r.ref}>{r.alt}")
                for i, r in enumerate(setup["demo_df"].itertuples())]

    # If the vus_scores.csv path exists, read it, and find the 40 highest and lowest scoring VUS variants
    path = os.path.join(ROOT, "results", "vus_scores.csv")
    if os.path.exists(path):
        STATE["vus"] = pd.read_csv(path)

        # Gets the tool scores (REVEL, CADD, AlphaMissense) for the VUS variants, drops duplicates, and rebuilds context
        vus_tools = bench.tool_scores_for(STATE["vus"], os.path.join(ROOT, "data", "external", "tool_scores_vus.csv"))
        all_tools = pd.concat([tools, vus_tools], ignore_index = True).drop_duplicates(subset = ["chrom", "pos", "ref", "alt"])
        STATE["ctx"] = report.build_context(matched, setup, cv, all_tools)

        # 40 highest and lowest scoring VUS variant scores
        top = STATE["vus"].sort_values("score", ascending = False).head(40)
        bottom = STATE["vus"].sort_values("score", ascending = True).head(40)

        # Adds those 40 highest and lowest scoring VUS variants to "choices", and then add "choices" as part of dictionary STATE
        choices += [("vus", i, f"VUS {r.clinvar_id}: {r.gene} {r.chrom}:{r.pos} {r.ref}>{r.alt}") 
                    for i, r in zip(top.index, top.itertuples())]
        choices += [("vus", i, f"VUS {r.clinvar_id}: {r.gene} {r.chrom}:{r.pos} {r.ref}>{r.alt}") 
                    for i, r in zip(bottom.index, bottom.itertuples())]
    
    STATE["choices"] = choices

def one_report(row, show_truth):

    # Creates the feature table with all 49 input features for the current variant
    setup = explain.final_setup(STATE["matched"], extra = row)

    # Gets the IG score for the variant, the baseline IG score, and the per-model score 
    ig, _ = explain.explain(STATE["models"], setup["extra_df"], setup["F_extra"], STATE["typical"], STATE["names"])

    # Writes the report, adds it as a temporary file to throw away after the file is read
    with tempfile.TemporaryDirectory() as tmp:
        files = report.write_reports(row, ig, setup, STATE["ctx"], tmp, show_truth = show_truth, prefix = "L")

        # Opens the page and reads it
        page = open(os.path.join(tmp, files[0][1]), encoding = "utf-8").read()

    # Returns the report and the output of seen_before()
    return page.replace('<main class="page">', seen_before(row) + '<main class="page">', 1)

def seen_before(row):
    gene, pos, ref, alt = row.loc[0, "gene"], int(row.loc[0, "pos"]), row.loc[0, "ref"], row.loc[0, "alt"]

    # Loops over all the dataframes (train, test, demo), and checks to see which one the current variant is in
    for part, df in [("training", STATE["setup"]["fit_df"]), ("test", STATE["setup"]["test_df"]), ("demo", STATE["setup"]["demo_df"])]:
        hit = df[(df["gene"] == gene) & (df["pos"] == pos) & (df["ref"] == ref) & (df["alt"] == alt)]

        # For the variant, checks the dataframe and assesses whether the score is a fair test
        if len(hit):
            note = {"training": "The models trained on this exact variant, so this score is not a fair test.",
                    "test": "This variant was held out from training, so this score is a fair test.",
                    "demo": "This variant was never used in training, so this score is a fair test."}[part]
            return (f"<div class='flag'><strong> In my labeled data ({part} set, labeled {hit['label'].iloc[0]})</strong> "
                    f"{note}</div>")
        
    return ""

# A typed in variant becomes a one-row table with a gene and consequence
def typed_variant(gene, pos, ref, alt):

    # Gets the genomic regions of each gene (MYH7, MYBPC3, TTN), which includes the chromosome number, start position, 
    # and end position.
    chrom = V.REGIONS[gene][0]
    
    # Flags when the user types a reference or alternate base not including “A”, “C”, “T”, or “G”, and when the position isn’t a digit
    ref, alt = str(ref).strip().upper(), str(alt).strip().upper()
    if ref not in ("A", "C", "G", "T") or alt not in ("A", "C", "G", "T") or ref == alt:
        raise ValueError("Ref and alt must each be one letter (A, C, G or T), and different from each other.")
    if not str(pos).strip().isdigit():
        raise ValueError(f"The position must be a whole number, like 23429278 (you typed {pos}).")
    
    # Makes one row for the variant, including the gene, chrom, pos, ref (uppercase), alt (uppercase)
    row = pd.DataFrame([{"gene": gene, "chrom": int(chrom), "pos": int(pos), "ref": ref.upper(), "alt": alt.upper(),
                         "name": "", "label": "Unknown"}])

    
    # Try making the 201-bp genomic window
    try:
        row = V.make_windows(row)

    # If make_windows() did not work, raise an error to the user
    except AssertionError as e:
        raise ValueError(f"Outside of the gene or wrong letter typed, so it cannot create the report.")

    # Using code in vus.py, assigns the consequence of the variant (nonsense, synonymous, )
    row = V.assign_consequence(row, check = False)

    # Gets the gene and consequence of the variant, and if the variant cannot be scored by the model (e.g. MYH7 Synonymous),
    # raises a message to the user explaining that the model cannot score said variant
    cell = f"{gene}/{row.loc[0, 'consequence']}"
    if cell not in STATE["typical"]:
        raise ValueError(f"The model was never trained on {cell} variants, so it will not score this one.")
    return row

# Routes flask for when "/" is in the url
@app.route("/")

# Display for the HML site
def home():

    # Turns each choice from load() into one dropdown option. Each choice is (kind, row number, text):
    # the value "kind:row" is what gets sent when it is picked, and the text is what the user sees.
    # All 174 options are joined into one string. Also adds a type a variant portion and file dropping portion.
    options = "".join(f"<option value='{kind}:{i}'>{html.escape(text)}</option>" for kind, i, text in STATE["choices"])

    return f"""<!doctype html><html lang='en'><head><meta charset='utf-8'><title>CardiacCNN live demo</title>
    <style>{report.CSS}{APP_CSS}</style></head><body><main class='app'>
    <h1>CardiacCNN live demo</h1>
    <p class='sub'>Scores SNVs in genes MYH7, MYBPC3 or TTN and explains the score with a generated report.</p>

    <h2>Pick a variant from my data</h2>
    <form action='/report' method='get'><select id='pick' name='pick'>{options}</select>
    <button type='submit'>Make the report</button></form>

    <h2>Type a variant</h2>
    <form action='/report' method='get'>
    <select name='gene'><option>MYH7</option><option>MYBPC3</option><option>TTN</option></select>
    <input name='pos' placeholder='GRCh38 position' size='14'><input name='ref' placeholder='ref' size='3'>
    <input name='alt' placeholder='alt' size='3'><button type='submit'>Make the report</button></form>

    <h2>Drop in a file</h2>
    <form action='/upload' method='post' enctype='multipart/form-data'>
    <label class='drop' id='drop'><input type='file' name='file' accept='.csv' id='file'>
    <strong id='dropname'>Drop a CSV file here, or click to choose one</strong>
    <span>Columns must be gene, pos, ref, alt.</span></label>
    <button type='submit'>Check the file</button></form>
    <script>{APP_JS}
    
    </script></main></body></html>"""

# This will run the function make_report() every time “/report” is received, which is when the user clicks one 
# of the drop down options or when the variant is typed
@app.route("/report")
def make_report():

    # If the request includes pick (meaning it is a variant option)
    try:
        if request.args.get("pick"):

            # Splits the code into df and index (like demo, 1)
            kind, i = request.args["pick"].split(":")

            # If a demo variant was the one selected, take its row by searching the demo df, and return the clinical report
            if kind == "demo":
                row = STATE["setup"]["demo_df"].iloc[[int(i)]].reset_index(drop = True)
                return one_report(row, show_truth = True)

            # If the variant is VUS, send it to typed_variant() for genomic window construction, and use loc instead of iloc
            # to search using the row's index number. Then, create a report for the variant
            v = STATE["vus"].loc[int(i)]
            row = typed_variant(v["gene"], v["pos"], v["ref"], v["alt"])
            row.loc[0, "name"] = v["name"] 
            return one_report(row, show_truth = False)

        # If the variant is typed, send it to typed_variant() and return a generated clinical report
        row = typed_variant(request.args["gene"], request.args["pos"], request.args["ref"], request.args["alt"])
        return one_report(row, show_truth = False)

    # If there is an error, return that the report could not be made
    except (AssertionError, ValueError, KeyError) as e:
        return f"<p>Could not make this report: {html.escape(str(e))}</p><p><a href='/'>Back</a></p>", 400

# Runs when a CSV file is given. Checks every variant in it and links it to a report
@app.route("/upload", methods = ["POST"])
def upload():

    # Tries to read the user-uploaded CSV file, and raises an error if the file could not be read.
    try:
        table = pd.read_csv(request.files["file"], dtype = str)
    except Exception:
        return "<p>Could not read that file. Use a CSV with the columns gene, pos, ref, alt.</p><p><a href='/'>Back</a></p>", 400
    table.columns = [c.strip().lower() for c in table.columns]

    # Makes sure that gene, pos, ref, alt is in table.columns, otherwise raises an error
    if not {"gene", "pos", "ref", "alt"} <= set(table.columns):
        return "<p>The file needs the columns gene, pos, ref and alt.</p><p><a href='/'>Back</a></p>", 400

    # Iterates 50 rows at a time
    items = []
    for r in table.head(50).itertuples():

        # Gets the gene, pos, ref, alt, and makes it text
        gene, pos, ref, alt = str(r.gene).strip().upper(), str(r.pos).strip(), str(r.ref).strip().upper(), str(r.alt).strip().upper()
        text = html.escape(f"{gene} {pos} {ref}>{alt}")

        # Makes sure the gene can be scored by the model
        try:
            if gene not in V.REGIONS:
                raise ValueError("the gene must be MYH7, MYBPC3 or TTN")

            # If all of the conditions are met, it runs typed_variant() to assign the consequence of a variant, and appends this 
            # information to “items”.
            typed_variant(gene, pos, ref, alt)
            items.append(f"<li><a href='/report?gene={gene}&pos={pos}&ref={ref}&alt={alt}'>{text}</a></li>")

        # If any variant was not scored, gives the variant and explains why
        except (AssertionError, ValueError, KeyError) as e:
            items.append(f"<li class='no'>{text}: not scored ({html.escape(str(e))})</li>")

    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Your variants</title><style>{report.CSS}"
            f"{APP_CSS}</style></head><body><main class='app'><h1>Your variants</h1><p class='sub'>Click a variant to make its report.</p>"
            f"<ul class='results'>{''.join(items)}</ul><p><a href='/'>Back</a></p></main></body></html>")
        
# Only run if this is the main script being ran
if __name__ == "__main__":
    load()
    app.run(debug = False)


