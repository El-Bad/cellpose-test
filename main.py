"""
Cellpose segmentation script.

Usage:
    uv run python main.py                              (batch: all images in input/)
    uv run python main.py <image_path>
    uv run python main.py photo.png --diameter 20
    uv run python main.py photo.png --cellprob -2 --flow 0.4 --niter 2000
    uv run python main.py --all                        (batch with all output types)

Args:
    --diameter   Expected cell diameter in pixels (0 = auto-detect, default 15)
    --cellprob   Cell probability threshold (default -2, lower = more sensitive, range -6 to 6)
    --flow       Flow error threshold (default 0.6, lower = stricter on shape, 0 = off)
    --niter      Dynamics iterations (default 0 = auto. Higher e.g. 2000 helps separate clumps)
    --min_size   Min cell size in pixels (default 7, lower keeps small cells)
    --all        Save all output types (original, cellprob, flows, masks, outlines, segmentation)

Output folders (under output/):
    outlines/       Outlines overlaid on original (default)
    segmentation/   Colored mask overlay on original (--all)
    original/       Original image (--all)
    cellprob/       Cell probability heatmap (--all)
    flows/          Predicted flow field (--all)
    masks/          Raw colored masks (--all)
"""

import sys
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from cellpose import models, core, io, plot, utils, transforms


def parse_float_arg(name, default):
    if name in sys.argv:
        idx = sys.argv.index(name)
        return float(sys.argv[idx + 1])
    return default


def save_individual_images(img, masks, flows, base_name, save_all=False):
    """Save each output as a separate image file in per-type folders."""

    output_dir = "output"

    # Define output types: (folder, filename_suffix, always_save)
    # always_save=True means saved by default, False means only with --all
    def ensure_dir(folder):
        path = os.path.join(output_dir, folder)
        os.makedirs(path, exist_ok=True)
        return path

    # 1. Original image (--all only)
    if save_all:
        d = ensure_dir("original")
        out = os.path.join(d, f"{base_name}_original.png")
        plt.figure(figsize=(10, 10))
        plt.imshow(img if img.ndim == 2 else img,
                   cmap="gray" if img.ndim == 2 else None)
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close()
        print(f"  Saved: {out}")

    # 2. Cell probability map (--all only)
    if save_all:
        d = ensure_dir("cellprob")
        out = os.path.join(d, f"{base_name}_cellprob.png")
        cellprob = flows[2]
        plt.figure(figsize=(10, 10))
        plt.imshow(cellprob, cmap="inferno")
        plt.colorbar(shrink=0.7, label="Cell probability")
        plt.title("Cell Probability Map")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {out}")

    # 3. Flow field (--all only)
    if save_all:
        d = ensure_dir("flows")
        out = os.path.join(d, f"{base_name}_flows.png")
        flow_rgb = flows[0]
        plt.figure(figsize=(10, 10))
        plt.imshow(flow_rgb)
        plt.title("Predicted Flows")
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close()
        print(f"  Saved: {out}")

    # 4. Masks colored (--all only)
    if save_all:
        d = ensure_dir("masks")
        out = os.path.join(d, f"{base_name}_masks.png")
        plt.figure(figsize=(10, 10))
        mask_rgb = plot.mask_rgb(masks)
        plt.imshow(mask_rgb)
        plt.title(f"Masks ({masks.max()} cells)")
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close()
        print(f"  Saved: {out}")

    # 5. Outlines overlaid on original (always saved)
    d = ensure_dir("outlines")
    out = os.path.join(d, f"{base_name}_outlines.png")
    plt.figure(figsize=(10, 10))
    outlines = utils.outlines_list(masks)
    plt.imshow(img if img.ndim == 2 else img,
               cmap="gray" if img.ndim == 2 else None)
    for o in outlines:
        plt.plot(o[:, 0], o[:, 1], color="red", linewidth=0.5)
    plt.title(f"Outlines ({masks.max()} cells)")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"  Saved: {out}")

    # 6. Mask overlay on original / segmentation (--all only)
    if save_all:
        d = ensure_dir("segmentation")
        out = os.path.join(d, f"{base_name}_segmentation.png")
        plt.figure(figsize=(10, 10))
        overlay = plot.mask_overlay(img if img.ndim == 2 else img[..., :3], masks)
        plt.imshow(overlay)
        plt.title(f"Segmentation ({masks.max()} cells)")
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close()
        print(f"  Saved: {out}")


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
INPUT_DIR = "input"


def get_input_images():
    """Return list of image paths from the input/ folder."""
    if not os.path.isdir(INPUT_DIR):
        return []
    return [
        os.path.join(INPUT_DIR, f)
        for f in sorted(os.listdir(INPUT_DIR))
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ]


def process_image(image_path, model, diameter, cellprob_threshold,
                  flow_threshold, niter, min_size, max_size_fraction, save_all):
    """Run segmentation on a single image and save outputs."""
    t_start = time.perf_counter()

    print(f"\nLoading image: {image_path}")
    img = io.imread(image_path)
    print(f"Image shape: {img.shape}")

    print(f"Running segmentation:")
    print(
        f"  diameter={diameter}, cellprob={cellprob_threshold}, flow={flow_threshold}")
    print(
        f"  niter={niter}, min_size={min_size}, max_size_fraction={max_size_fraction}")
    t_seg = time.perf_counter()
    masks, flows, styles = model.eval(
        img,
        diameter=diameter if diameter > 0 else None,
        cellprob_threshold=cellprob_threshold,
        flow_threshold=flow_threshold,
        niter=niter,
        min_size=min_size,
        max_size_fraction=max_size_fraction,
    )
    seg_time = time.perf_counter() - t_seg
    print(f"Found {masks.max()} cells. (segmentation: {seg_time:.2f}s)")

    base_name = os.path.splitext(os.path.basename(image_path))[0]
    print(f"Saving output images...")
    if save_all:
        print("  (--all: saving all output types)")
    else:
        print("  (saving outlines only, use --all for everything)")
    t_save = time.perf_counter()
    save_individual_images(img, masks, flows, base_name, save_all=save_all)
    save_time = time.perf_counter() - t_save

    total_time = time.perf_counter() - t_start
    print(f"  Timing: segmentation {seg_time:.2f}s, saving {save_time:.2f}s, total {total_time:.2f}s")


def main():
    diameter = parse_float_arg("--diameter", 15)
    cellprob_threshold = parse_float_arg("--cellprob", -2)
    flow_threshold = parse_float_arg("--flow", .6)
    niter = int(parse_float_arg("--niter", 0)) or None  # 0 = auto
    min_size = int(parse_float_arg("--min_size", 7))
    max_size_fraction = parse_float_arg("--max_size", 1.0)
    save_all = "--all" in sys.argv

    # Determine image list: explicit path(s) or batch from input/
    image_paths = []
    skip_next = False
    for i, arg in enumerate(sys.argv[1:], 1):
        if skip_next:
            skip_next = False
            continue
        if arg.startswith("--"):
            if arg != "--all":  # flags with a value argument
                skip_next = True
            continue
        image_paths.append(arg)

    if not image_paths:
        # Batch mode: process all images in input/
        image_paths = get_input_images()
        if not image_paths:
            os.makedirs(INPUT_DIR, exist_ok=True)
            print(f"No images provided and no images found in {INPUT_DIR}/")
            print(f"Usage:")
            print(f"  uv run python main.py <image_path> [options]")
            print(f"  uv run python main.py                        (batch: processes all images in {INPUT_DIR}/)")
            sys.exit(1)
        print(f"Batch mode: found {len(image_paths)} image(s) in {INPUT_DIR}/")

    use_gpu = core.use_gpu()
    print(f"GPU available: {use_gpu}")

    print("Loading Cellpose model...")
    t_model = time.perf_counter()
    model = models.CellposeModel(gpu=use_gpu)
    print(f"Model loaded in {time.perf_counter() - t_model:.2f}s")

    t_total = time.perf_counter()
    total = len(image_paths)
    for i, image_path in enumerate(image_paths, 1):
        print(f"\n[{i}/{total}] ", end="")
        process_image(image_path, model, diameter, cellprob_threshold,
                      flow_threshold, niter, min_size, max_size_fraction, save_all)

    elapsed = time.perf_counter() - t_total
    print(f"\nDone. Processed {total} image(s) in {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
