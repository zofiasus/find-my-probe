"""
The tracks traced in napari (brainglobe-segmentation), saved by brainreg next to the registration:
    <name>.points   clicked points, atlas voxels (AP, DV, ML)          [Save]
    <name>.npy      fitted spline, atlas µm (AP, DV, ML), top -> tip   [To brainrender]
    <name>.csv      region at each spline point                        [Trace tracks, Summarise on]
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineError

_HOW = {".points": "press Save in napari", ".npy": "press To brainrender in napari",
        ".csv": "press Trace tracks in napari with Summarise ticked"}


def check(cfg, verbose=True):
    """Stop unless every track named in the config is complete and belongs to this registration."""
    d = cfg.need_tracks_dir()
    settings = cfg.brainreg_dir / "brainreg.json"
    if settings.is_file():
        used = json.loads(settings.read_text()).get("atlas")
        if used != cfg.atlas:
            raise PipelineError(f"The brain was registered to '{used}' but {cfg.path.name} says histology.atlas = '{cfg.atlas}'.")
    names = [t for p in cfg.probes.values() for t in p.tracks]
    problems = [f"{n}{ext}  ({how})" for n in names for ext, how in _HOW.items() if not (d / f"{n}{ext}").is_file()]
    if problems:
        present = sorted({p.stem for p in d.glob("[!.]*") if p.suffix in _HOW})
        raise PipelineError(f"Track files missing in\n  {d}\n  " + "\n  ".join(problems)
                            + f"\n  Tracks in that folder: {present}\n  Track names come from probes.<probe>.tracks in {cfg.path.name}.")
    for probe in cfg.probes.values():
        for n in probe.tracks:
            pts, spline = points_um(cfg, n), spline_um(cfg, n)
            if len(pts) < 2:
                raise PipelineError(f"Track {n} has {len(pts)} clicked point(s); at least 2 are needed.")
            if spline[0, 1] > spline[-1, 1]:
                raise PipelineError(f"Track {n} runs upwards (its first point is deeper than its last). "
                                    "Trace from the brain surface down to the tip.")
            off = np.linalg.norm(pts[:, None] - spline[None], axis=2).min(axis=1).max()
            if off > 150:                                    # files of one trace: under 60 µm on every track so far
                raise PipelineError(f"Track {n}: the fitted line ({n}.npy) is up to {off:.0f} µm away from the clicked points "
                                    f"({n}.points), so it was made from an older trace. In napari press Trace tracks, "
                                    "then Save and To brainrender.")
            if verbose:
                csv = pd.read_csv(d / f"{n}.csv")
                print(f"  {probe.name:8s} {n:16s} {len(pts):3d} points, {length_um(spline):5.0f} µm, "
                      f"{csv['Region acronym'].iloc[0]} -> {csv['Region acronym'].iloc[-1]}")
    for probe in cfg.probes.values():
        if len(probe.tracks) > 1 and verbose:
            steps = np.diff(across_um([spline_um(cfg, n) for n in probe.tracks]))
            print(f"  {probe.name}: from each shank to the next: " + ", ".join(f"{s:.0f}" for s in np.abs(steps)) + " µm")
            if not (np.all(steps > 0) or np.all(steps < 0)) or np.any(np.abs(steps) < 150) or np.any(np.abs(steps) > 400):
                print(f"  WARNING: the tracks of {probe.name} are not side by side in the order of the config, about "
                      "250 µm apart (the shank spacing). Check that each track has the right name, shank 0 first.")
    unused = sorted({p.stem for p in d.glob("[!.]*.npy")} - set(names))
    if unused and verbose:
        print(f"  tracks in the folder that the config does not use: {', '.join(unused)}")


def points_um(cfg, name):
    """Clicked points of a track in atlas µm, order AP, DV, ML."""
    return pd.read_hdf(cfg.tracks_dir / f"{name}.points").to_numpy(float) * cfg.atlas_res_um


def spline_um(cfg, name):
    """Fitted spline of a track in atlas µm (AP, DV, ML), top -> tip."""
    return np.load(Path(cfg.tracks_dir) / f"{name}.npy").astype(float)


def across_um(splines):
    """Where each track sits across the probe (µm, along the line the shanks are lined up on)."""
    centres = np.array([s.mean(axis=0) for s in splines])
    along = np.linalg.svd(np.vstack([s - s.mean(axis=0) for s in splines]), full_matrices=False)[2][0]   # shank direction
    off = centres - centres.mean(axis=0)
    off -= np.outer(off @ along, along)
    return off @ np.linalg.svd(off, full_matrices=False)[2][0]


def length_um(spline):
    return float(np.linalg.norm(np.diff(spline, axis=0), axis=1).sum())
