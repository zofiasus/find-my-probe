"""
Write the config of a new mouse from a few answers (used by the 'New mouse' form of python -m pipeline gui).
The file is checked with the same rules as every config before it is saved, and an existing config
is never overwritten. Anything the form does not ask for can be added to the file afterwards
(see configs/example.yaml).
"""

import tempfile
from pathlib import Path

import yaml

from .config import REPO, PipelineError, load_config


def track_names(probe, shanks):
    """One track per shank, shank 0 first; a one-shank probe's track is named after the probe."""
    return [probe] if shanks == 1 else [f"{probe}_shank{i}" for i in range(shanks)]


def build(mouse, probes, output_dir=None, histology=None, ephys=None):
    """The config as a dict. probes: [{name, shanks, onix_name?, recording_config?}];
    histology: {brainreg_dir, raw_dir?, background_image?, signal_image?, ...}; ephys: {survey_dir, kilosort_dir?}.
    Empty values are left out."""
    clean = lambda d: {k: v for k, v in (d or {}).items() if v not in (None, "", [])}
    cfg = {"mouse": mouse}
    if output_dir:
        cfg["output_dir"] = str(output_dir)
    if histology:
        cfg["histology"] = clean(histology)
    if ephys:
        cfg["ephys"] = clean(ephys)
    cfg["probes"] = {}
    for p in probes:
        entry = {"tracks": track_names(p["name"], int(p["shanks"]))} if histology else {}
        entry.update(clean({"onix_name": p.get("onix_name"),
                            "recording_config": p.get("recording_config") if histology else None}))
        cfg["probes"][p["name"]] = entry
    return cfg


def write(cfg, folder=REPO / "configs"):
    """Check the config and save it as <folder>/<mouse>.yaml; return the path."""
    mouse = str(cfg.get("mouse") or "")
    if not mouse:
        raise PipelineError("Give the mouse a name.")
    text = (f"# {mouse}: written by the New mouse form (python -m pipeline gui). "
            "More options: configs/example.yaml\n" + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None,
                                                                   allow_unicode=True))
    with tempfile.TemporaryDirectory() as tmp:          # the same checks as every run, before anything is saved
        probe = Path(tmp) / f"{mouse}.yaml"
        probe.write_text(text)
        load_config(probe)
    path = Path(folder) / f"{mouse}.yaml"
    if path.exists():
        raise PipelineError(f"{path} exists already; a config is never overwritten. Edit it, or choose another name.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path
