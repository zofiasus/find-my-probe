"""
Everything the IBL alignment GUI needs for each probe with ephys, in <output>/alignment/:
    <probe>/picks/xyz_picks_shankN.json   the traced track (clicked points); the GUI counts from 1: N = shank + 1
    <probe>/spike_sorting/                Kilosort sortings as ALF          (kilosort.py)
    <probe>/processed_ephys/              AP noise and LFP spectra as ALF    (survey.py)
    histology/                            links to the registered images
    <mouse>_<probe>_gui.yaml              the session file to open:  alignment-gui -y <that file>
The GUI writes its results to <probe>/gui_output/.
"""

import json

import numpy as np
import yaml
from iblatlas.atlas import AllenAtlas

from . import kilosort, survey, tracks
from .config import PipelineError, gui_file


def write_picks(cfg, probe, atlas):
    """Clicked points -> xyz_picks (µm, ML/AP/DV relative to bregma), surface first.

    The clicked points are used, not the fitted spline: the GUI fits its own trajectory.
    The GUI numbers shanks from 1: its shank N is shank N-1 here (track N-1 of the config).
    """
    out = cfg.probe_dir(probe.name) / "picks"
    gui_output = cfg.probe_dir(probe.name) / "gui_output"
    out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(probe.tracks):
        xyz = atlas.ccf2xyz(tracks.points_um(cfg, name), ccf_order="apdvml") * 1e6
        xyz = xyz[np.argsort(-xyz[:, 2])].round(1)
        n = len(probe.tracks)
        f = out / gui_file("xyz_picks", i, n)
        if f.is_file() and any((gui_output / gui_file(kind, i, n)).is_file() for kind in ("prev_alignments", "alignment_progress")):
            old = np.array(json.loads(f.read_text())["xyz_picks"])
            if old.shape != xyz.shape or not np.allclose(old, xyz, atol=0.2):
                raise PipelineError(
                    f"The traced track {name} ({probe.name} shank {i}) changed since this shank was aligned: the "
                    f"reference lines saved in\n  {gui_output}\n  were placed on the old trace. Move that folder away "
                    "(keep it as a record) and align the probe again, or put the old track back.")
        f.write_text(json.dumps({"xyz_picks": xyz.tolist()}, indent=2))
        tip = atlas.regions.get(atlas.get_labels(xyz[-1] / 1e6))["acronym"][0]
        print(f"  {probe.name} shank {i} (shank {i + 1} in the GUI) <- {name}: {len(xyz)} picks, deepest in {tip}")


def link_histology(cfg):
    """Links named so the GUI finds the green (GR) and red (RD) volumes in atlas space."""
    d = cfg.align_dir / "histology"
    d.mkdir(parents=True, exist_ok=True)
    for tag, src in (("GR", cfg.registered_background()), ("RD", cfg.registered_signal())):
        link = d / f"{cfg.mouse}_histology_{tag}.tiff"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(src)


def write_yaml(cfg, probe):
    # one probe per file: the GUI only splits a probe into its shanks when the file has one probe
    session = {"path": str(cfg.probe_dir(probe.name)), "probes": {probe.name: {"datasets": {
        "spike_sorting": {"path": "spike_sorting", "format": "alf"},
        "processed_ephys": {"path": "processed_ephys"},
        "picks": {"path": "picks"},
        "histology": {"path": "../histology"},
        "output": {"path": "gui_output"},
    }}}}
    f = cfg.gui_yaml(probe.name)
    f.write_text(f"# IBL alignment GUI session: {cfg.mouse}, probe {probe.name} ({probe.onix_name}).\n"
                 f"# Written by 'python -m pipeline gui-inputs {cfg.path.name}'. Open with: alignment-gui -y {f.name}\n"
                 + yaml.safe_dump(session, sort_keys=False))
    return f


def run(cfg, force=False):
    if not cfg.ephys_probes:
        raise PipelineError(f"{cfg.path.name} has no probe with ephys (ephys section + probes.<probe>.onix_name), "
                            "so there is nothing to align. Use 'figures' to plot the traced tracks.")
    tracks.check(cfg, verbose=False)
    n_shanks = len(survey.recordings(cfg)) // 2
    for probe in cfg.ephys_probes.values():
        if len(probe.tracks) != n_shanks:
            raise PipelineError(f"Probe {probe.name} has {len(probe.tracks)} track(s) in the config but the survey "
                                f"recorded {n_shanks} shanks. One track per shank is needed, shank 0 first.")
    atlas = AllenAtlas(cfg.atlas_res_um)
    link_histology(cfg)
    for probe in cfg.ephys_probes.values():
        write_picks(cfg, probe, atlas)
        kilosort.convert(cfg, probe, force)
        survey.convert(cfg, probe, force)
        (cfg.probe_dir(probe.name) / "gui_output").mkdir(exist_ok=True)
        print(f"  ready:  alignment-gui -y {write_yaml(cfg, probe)}")
