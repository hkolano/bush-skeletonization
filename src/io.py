"""Loaders that turn each scan format into a common Cloud in metres."""
from dataclasses import dataclass, field

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


@dataclass
class Cloud:
    """Point cloud in metres with optional colour and per-point / per-cloud extras."""
    xyz: np.ndarray                             # (N,3) float64, metres
    rgb: np.ndarray | None = None               # (N,3) float in [0,1], or None
    attrs: dict = field(default_factory=dict)   # per-point arrays, each length N
    meta: dict = field(default_factory=dict)    # whole-cloud info (e.g. raw depth grid)

    def subset(self, keep):
        """Return a new Cloud with only the points selected by a mask or index array."""
        return Cloud(self.xyz[keep], None if self.rgb is None else self.rgb[keep],
                     {k: v[keep] for k, v in self.attrs.items()}, self.meta)


def read_ply(path):
    """Read a PLY file; return (N,3) float64 xyz and the raw vertex record array."""
    v = PlyData.read(str(path))["vertex"].data
    return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64), v


def match_exact(query, source, tol=1e-6):
    """Index into `source` for each `query` point; raise if any point is not an exact copy.

    CloudCompare cuts keep source coordinates exactly, so this recovers what the
    export dropped (Azure pixel index, splat opacity, ...).
    """
    dist, idx = cKDTree(source).query(query, workers=-1)
    n_bad = int(np.sum(dist > tol))
    if n_bad:
        raise ValueError(f"{n_bad} points don't match the source (max {dist.max():.3g}); "
                         "was the cut shifted or re-projected?")
    return idx
