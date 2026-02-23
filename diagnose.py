"""Diagnostic script to find the best cellpose parameters for your image."""
from cellpose import models, core, io
import numpy as np

img = io.imread('20241105_NDB1_20241105_194800_001.png')
print(f"Image shape: {img.shape}, dtype: {img.dtype}")
print(f"Value range: {img.min()} - {img.max()}")

model = models.CellposeModel(gpu=True)

configs = [
    {"label": "diameter=30 (default)",    "diameter": 30, "flow_threshold": 0.4, "cellprob_threshold": 0.0, "min_size": 15, "max_size_fraction": 0.4},
    {"label": "diameter=0 (auto)",        "diameter": 0,  "flow_threshold": 0.4, "cellprob_threshold": 0.0, "min_size": 15, "max_size_fraction": 0.4},
    {"label": "diameter=15",              "diameter": 15, "flow_threshold": 0.4, "cellprob_threshold": 0.0, "min_size": 15, "max_size_fraction": 0.4},
    {"label": "diameter=10",              "diameter": 10, "flow_threshold": 0.4, "cellprob_threshold": 0.0, "min_size": 15, "max_size_fraction": 0.4},
    {"label": "d=30, flow=0 (disabled)",  "diameter": 30, "flow_threshold": 0,   "cellprob_threshold": 0.0, "min_size": 15, "max_size_fraction": 0.4},
    {"label": "d=30, flow=0, maxsz=1",   "diameter": 30, "flow_threshold": 0,   "cellprob_threshold": 0.0, "min_size": 5,  "max_size_fraction": 1.0},
    {"label": "d=30, cellprob=-2, flow=0, maxsz=1", "diameter": 30, "flow_threshold": 0, "cellprob_threshold": -2, "min_size": 5, "max_size_fraction": 1.0},
    {"label": "d=15, cellprob=-2, flow=0, maxsz=1", "diameter": 15, "flow_threshold": 0, "cellprob_threshold": -2, "min_size": 5, "max_size_fraction": 1.0},
    {"label": "d=0, flow=0, maxsz=1",    "diameter": 0,  "flow_threshold": 0,   "cellprob_threshold": 0.0, "min_size": 5,  "max_size_fraction": 1.0},
]

# First run: show cellprob stats
print("\n--- Cell probability stats (diameter=30) ---")
masks, flows, styles = model.eval(img, diameter=30)
cellprob = flows[2]
print(f"  Cellprob range: {cellprob.min():.2f} to {cellprob.max():.2f}")
print(f"  Pixels above  0: {(cellprob > 0).sum():>8} ({100*(cellprob > 0).sum()/cellprob.size:.1f}%)")
print(f"  Pixels above -2: {(cellprob > -2).sum():>8} ({100*(cellprob > -2).sum()/cellprob.size:.1f}%)")
print(f"  Pixels above -6: {(cellprob > -6).sum():>8} ({100*(cellprob > -6).sum()/cellprob.size:.1f}%)")

# Parameter sweep
print("\n--- Parameter sweep ---")
print(f"{'Config':<45} {'Cells':>6}")
print("-" * 55)
for cfg in configs:
    label = cfg.pop("label")
    d = cfg.pop("diameter")
    masks, flows, styles = model.eval(img, diameter=d if d > 0 else None, **cfg)
    print(f"{label:<45} {masks.max():>6}")
