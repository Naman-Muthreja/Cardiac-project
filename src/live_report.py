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

# Path directories, and app
ROOT = os.path.join(HERE, "..")
app = Flask(__name__)
STATE = {}

