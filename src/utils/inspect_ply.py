"""Inspect .ply point clouds: counts, attributes, extents, units, density.

Handles plain XYZ(+RGB) clouds and 3D Gaussian Splatting exports (opacity/scale/rot).
Usage: python scripts/inspect_ply.py <file.ply> [...] [--plots OUTDIR]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

SH_C0 = 0.28209479177387814


def pct(a, qs=(1, 5, 50, 95, 99)):
    return {f"p{q}": float(np.percentile(a, q)) for q in qs}


def nn_spacing(xyz, n_sample=20000, seed=0):
    rng = np.random.default_rng(seed)
    tree = cKDTree(xyz)
    idx = rng.choice(len(xyz), min(n_sample, len(xyz)), replace=False)
    d, _ = tree.query(xyz[idx], k=2)
    return d[:, 1]


def inspect(path, plot_dir=None):
    ply = PlyData.read(str(path))
    v = ply["vertex"].data
    props = list(v.dtype.names)
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    out = {"file": str(path), "n_points": len(xyz), "properties": props,
           "comments": ply.comments}

    finite = np.all(np.isfinite(xyz), 1)
    nonzero = np.any(xyz != 0, 1)
    valid = finite & nonzero
    out["n_valid"] = int(valid.sum())
    out["n_zero_or_nan"] = int((~valid).sum())
    P = xyz[valid]

    out["min"] = P.min(0).tolist()
    out["max"] = P.max(0).tolist()
    out["extent"] = (P.max(0) - P.min(0)).tolist()
    out["axis_percentiles"] = {ax: pct(P[:, i]) for i, ax in enumerate("xyz")}
    out["range_from_origin"] = pct(np.linalg.norm(P, axis=1))

    sp = nn_spacing(P)
    out["nn_spacing"] = pct(sp)

    out["has_rgb"] = all(c in props for c in ("red", "green", "blue"))
    out["has_normals"] = all(c in props for c in ("nx", "ny", "nz"))
    if out["has_normals"]:
        n = np.stack([v["nx"], v["ny"], v["nz"]], 1)[valid]
        out["normals_all_zero"] = bool(np.allclose(n, 0))
    is_splat = "opacity" in props
    out["is_gaussian_splat"] = is_splat
    if is_splat:
        op = 1 / (1 + np.exp(-v["opacity"][valid]))
        sc = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1)[valid])
        out["opacity"] = pct(op)
        out["frac_opacity_gt_0.5"] = float((op > 0.5).mean())
        out["splat_max_scale"] = pct(sc.max(1))
        out["splat_min_scale"] = pct(sc.min(1))
        out["splat_anisotropy_max_over_min"] = pct(sc.max(1) / np.maximum(sc.min(1), 1e-9))

    # organized-frame check (Azure Kinect NFOV unbinned = 640x576)
    if len(xyz) == 640 * 576:
        out["organized_guess"] = "640x576 (Azure Kinect NFOV unbinned)"

    if plot_dir is not None:
        make_plots(path, P, v, valid, is_splat, plot_dir)
    return out


def make_plots(path, P, v, valid, is_splat, plot_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(P), min(300000, len(P)), replace=False)
    Q = P[idx]
    if is_splat:
        c = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1)[valid][idx] * SH_C0 + 0.5
    elif "red" in v.dtype.names:
        c = np.stack([v["red"], v["green"], v["blue"]], 1)[valid][idx] / 255.0
    else:
        c = None
    c = None if c is None else np.clip(c, 0, 1)

    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    for ax, (i, j), name in zip(axs, [(0, 1), (0, 2), (1, 2)], ["XY", "XZ", "YZ"]):
        ax.scatter(Q[:, i], Q[:, j], s=0.2, c=c if c is not None else "k", linewidths=0)
        ax.set_aspect("equal")
        ax.set_title(f"{Path(path).stem} {name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"{Path(path).parent.name}_{Path(path).stem}_views.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--plots", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    results = []
    for f in a.files:
        r = inspect(f, a.plots)
        results.append(r)
        print(json.dumps(r, indent=1, default=float))
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
