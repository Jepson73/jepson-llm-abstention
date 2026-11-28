"""Load a model through common.load_model (patched by launch.py) and exit: measures load time + memory."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import load_model  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--load_in_4bit", action="store_true")
a = ap.parse_args(); load_model(a.model, load_in_4bit=a.load_in_4bit); print("[load_only] loaded")
