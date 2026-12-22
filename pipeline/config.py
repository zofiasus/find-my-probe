"""
Mouse config: one YAML file per mouse (see configs/example.yaml). Everything a step needs to know
about a mouse comes from here; no mouse is named in the code.

Anything wrong with the config or with an input raises PipelineError with a message that says
what is wrong and what to do about it.
"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
# used when the config gives no output_dir: <root>/<mouse>/ inside this folder (ignored by git)
DEFAULT_OUTPUT_ROOT = REPO / "outputs"


class PipelineError(Exception):
    """A problem with the config or the input data that the user has to fix."""


def remove_macos_sidecars(folder):
    """Delete the hidden '._name' files macOS writes next to every file it creates on a network share.
    The alignment GUI takes them for data (they match its searches for picks and images) and fails to open."""
    folder = Path(folder)
    for f in [folder.with_name("._" + folder.name), *folder.rglob("._*")]:      # the folder's own one sits next to it
        if f.is_file() and os.path.lexists(f.with_name(f.name[2:])):
            f.unlink()


def gui_file(kind, shank, n_shanks):
    """Name of an alignment GUI file of one shank (0 = first): the GUI numbers its files from 1, and leaves the
    number out for a one-shank probe (xyz_picks.json, prev_alignments.json, alignment_progress.json)."""
    return f"{kind}.json" if n_shanks == 1 else f"{kind}_shank{shank + 1}.json"


def need_file(path, what, hint=""):
    """Return path if it is an existing file, else stop with a clear message."""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"Missing {what}:\n  {path}" + (f"\n  {hint}" if hint else ""))
    return path


def unmounted_drive(path):
    """The network drive (/Volumes/<name>) a path is on if that drive is not mounted, else None."""
    parts = Path(path).parts
    if parts[:2] == ("/", "Volumes") and len(parts) > 2 and not Path(*parts[:3]).is_dir():
        return Path(*parts[:3])


def need_dir(path, what, hint=""):
    """Return path if it is an existing folder, else stop with a clear message."""
    path = Path(path)
    if not path.is_dir():
        drive = unmounted_drive(path)
        mount = f"\n  The network drive {drive} is not mounted." if drive else ""
        raise PipelineError(f"Missing {what}:\n  {path}{mount}" + (f"\n  {hint}" if hint else ""))
    return path


def check_made_from(marker, **now):
    """Stop if a finished conversion (described by its provenance file `marker`) was made from other
    inputs than the config names `now`: e.g. after onix_name or a data folder was changed in the config."""
    marker = need_file(marker, "record of a finished conversion", "Run gui-inputs for this mouse first.")
    made = json.loads(marker.read_text())
    changed = [f"{k}: made from {made.get(k)}, the config now says {v}" for k, v in now.items() if made.get(k) != str(v)]
    if changed:
        probe_dir = marker.parents[1]
        raise PipelineError(
            f"{marker.parent} was not made from the data the config names now:\n  " + "\n  ".join(changed)
            + f"\n  The alignment saved in {probe_dir / 'gui_output'} was made on that old data too.\n"
            f"  Move {probe_dir} away (keep it as a record), then run gui-inputs and align again.")


@dataclass
class Probe:
    name: str
    tracks: list            # napari track names, shank 0 first ([] for a mouse without histology)
    shank_notes: list       # label per shank for the figures ("" = none)
    onix_name: str | None   # e.g. "ProbeA"; None = no ephys for this probe
    no_signal_above_um: list | None   # per shank: depth above the tip beyond which there is no neural signal
    single_track_plane: str           # how to cut a section through a one-track probe
    coronal_slice: int | None         # force a true coronal section at this atlas slice
    recording_config: Path | None = None   # probeinterface json of the experiment recordings (chosen electrodes)

    @property
    def has_ephys(self):
        return self.onix_name is not None


@dataclass
class Config:
    path: Path
    mouse: str
    out: Path
    brainreg_dir: Path | None   # None = no histology (yet): only survey-qc can run
    atlas: str
    raw_dir: Path | None
    background_image: str | None
    signal_image: str | None
    other_images: list
    voxel_um: list
    orientation: str | None
    probes: dict = field(default_factory=dict)
    survey_dir: Path | None = None
    kilosort_dir: Path | None = None
    layered_areas: list = field(default_factory=list)

    # ---- derived paths (all outputs carry the mouse id in their file name)
    @property
    def atlas_res_um(self):
        return int(re.fullmatch(r"allen_mouse_(\d+)um", self.atlas).group(1))

    @property
    def tracks_dir(self):
        return self.brainreg_dir / "segmentation" / "atlas_space" / "tracks"

    @property
    def align_dir(self):
        return self.out / "alignment"

    def probe_dir(self, probe):
        return self.align_dir / probe

    def gui_yaml(self, probe):
        return self.align_dir / f"{self.mouse}_{probe}_gui.yaml"

    @property
    def channel_table(self):
        return self.out / f"{self.mouse}_channel_locations.csv"

    @property
    def track_table(self):
        return self.out / f"{self.mouse}_track_locations.csv"

    @property
    def fig_dir(self):
        return self.out / "figures"

    @property
    def ephys_probes(self):
        return {k: p for k, p in self.probes.items() if p.has_ephys}

    def registered_background(self):
        """Background (registration) channel warped to the atlas."""
        return need_file(self.need_brainreg_dir() / "downsampled_standard.tiff", "registered background image",
                         "Run step 0 (register) first.")

    def registered_signal(self):
        """Probe-dye channel warped to the atlas (brainreg names it after the input file)."""
        d = self.need_brainreg_dir()
        if not self.signal_image:
            raise PipelineError(f"{self.path.name}: histology.signal_image is not set (the channel with the probe dye).")
        hits = sorted(d.glob(f"downsampled_standard_{Path(self.signal_image).stem}.tif*"))
        if len(hits) != 1:
            raise PipelineError(
                f"Expected one registered image matching 'downsampled_standard_{Path(self.signal_image).stem}.tiff' "
                f"in\n  {d}\n  found {len(hits)}: {[h.name for h in hits]}\n"
                f"  Check histology.signal_image in {self.path.name}; it must match the file given to brainreg.")
        return hits[0]

    def need_output_drive(self):
        drive = unmounted_drive(self.out)
        if drive:
            raise PipelineError(f"The results of {self.mouse} go to\n  {self.out}\n  but the network drive {drive} is "
                                f"not mounted. Mount it, or set output_dir in {self.path.name} to save somewhere else.")

    def need_histology(self, step):
        if self.brainreg_dir is None:
            raise PipelineError(
                f"{self.path.name} has no 'histology' section, so '{step}' cannot run: for this mouse only "
                "'survey-qc' works. Once the brain is imaged, add the histology section and the tracks of "
                "each probe (see configs/example.yaml).")

    def need_brainreg_dir(self):
        return need_dir(self.brainreg_dir, "brainreg output folder (histology.brainreg_dir)",
                        "Run step 0 (register) first, or fix the path in the config.")

    def need_tracks_dir(self):
        return need_dir(self.tracks_dir, "folder with the traced tracks",
                        "Trace the shanks in napari (step 1) and press Save and To brainrender.")


# ---------------------------------------------------------------- loading and checking
_TOP = {"mouse", "output_dir", "histology", "probes", "ephys", "layered_areas"}
_HIST = {"raw_dir", "background_image", "signal_image", "other_images", "voxel_um", "orientation",
         "atlas", "brainreg_dir"}
_PROBE = {"tracks", "shank_notes", "onix_name", "no_signal_above_um", "single_track_plane", "coronal_slice",
          "recording_config"}
_EPHYS = {"survey_dir", "kilosort_dir"}


def _keys(section, given, allowed, required, name):
    if not isinstance(given, dict):
        raise PipelineError(f"{name}: '{section}' must be a mapping (key: value lines), got {type(given).__name__}.")
    unknown = set(given) - allowed
    if unknown:
        raise PipelineError(f"{name}: unknown key(s) in '{section}': {sorted(unknown)}. Allowed: {sorted(allowed)}.")
    missing = [k for k in required if given.get(k) in (None, "", [])]
    if missing:
        raise PipelineError(f"{name}: '{section}' is missing required key(s): {missing}.")


def _path(value, base=None):
    """A path from the config; a relative one is read from the config's own folder."""
    if value in (None, ""):
        return None
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() or base is None else (base / p).resolve()


def load_config(path):
    """Read and check a mouse config. Only the config itself is checked here; whether the folders
    exist is checked by the step that needs them."""
    path = Path(path).expanduser().resolve()
    need_file(path, "config file", "Copy configs/example.yaml and fill it in.")
    name = path.name
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise PipelineError(f"{name} is not valid YAML:\n{e}") from None
    _keys("top level", raw, _TOP, ["mouse", "probes"], name)

    mouse = str(raw["mouse"])
    if not re.fullmatch(r"[A-Za-z0-9_-]+", mouse):
        raise PipelineError(f"{name}: mouse '{mouse}' may only contain letters, digits, '-' and '_' "
                            "(it goes into every output file name).")
    if path.stem not in (mouse, "example"):                  # a copied config with the old id would overwrite that mouse
        raise PipelineError(f"{name} says mouse: {mouse}. The config file must be named after its mouse "
                            f"({mouse}.yaml), so a copied config cannot write into another mouse's results.")

    has_hist = "histology" in raw
    if not has_hist and raw.get("ephys") is None:
        raise PipelineError(f"{name}: needs a 'histology' section, an 'ephys' section, or both.")
    h = raw.get("histology", {})
    if has_hist:
        _keys("histology", h, _HIST, ["brainreg_dir"], name)
    atlas = h.get("atlas", "allen_mouse_25um")
    if not re.fullmatch(r"allen_mouse_(10|25|50)um", str(atlas)):
        raise PipelineError(f"{name}: histology.atlas is '{atlas}'; supported: allen_mouse_10um / 25um / 50um.")
    voxel = h.get("voxel_um", [25, 25, 25])
    if not (isinstance(voxel, list) and len(voxel) == 3 and all(isinstance(v, (int, float)) and v > 0 for v in voxel)):
        raise PipelineError(f"{name}: histology.voxel_um must be three positive numbers, e.g. [25, 25, 25]; got {voxel}.")
    other = h.get("other_images") or []
    if not isinstance(other, list):
        raise PipelineError(f"{name}: histology.other_images must be a list.")

    e = raw.get("ephys")
    if e is not None:
        _keys("ephys", e, _EPHYS, ["survey_dir"], name)     # kilosort_dir is optional: a survey not sorted yet

    if not isinstance(raw["probes"], dict) or not raw["probes"]:
        raise PipelineError(f"{name}: 'probes' must list at least one probe.")
    probes, seen = {}, {}
    for pname, p in raw["probes"].items():
        pname = str(pname)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", pname):
            raise PipelineError(f"{name}: probe name '{pname}' may only contain letters, digits, '-' and '_'.")
        _keys(f"probes.{pname}", p, _PROBE, ["tracks"] if has_hist else ["onix_name"], name)
        if not has_hist and len(p) > 1:
            raise PipelineError(f"{name}: there is no 'histology' section, so probes.{pname} can only have "
                                f"onix_name; remove {sorted(set(p) - {'onix_name'})}.")
        tracks = p.get("tracks", [])
        if not isinstance(tracks, list) or not all(isinstance(t, str) for t in tracks):
            raise PipelineError(f"{name}: probes.{pname}.tracks must be a list of track names.")
        for t in tracks:
            if t in seen:
                raise PipelineError(f"{name}: track '{t}' is listed twice (probes {seen[t]} and {pname}).")
            seen[t] = pname
        n = len(tracks)
        notes = p.get("shank_notes") or [""] * n
        limits = p.get("no_signal_above_um")
        for key, val in (("shank_notes", notes), ("no_signal_above_um", limits)):
            if val is not None and (not isinstance(val, list) or len(val) != n):
                raise PipelineError(f"{name}: probes.{pname}.{key} needs one entry per track ({n}), got {val}.")
        plane = p.get("single_track_plane", "coronal")
        if plane not in ("coronal", "sagittal"):
            raise PipelineError(f"{name}: probes.{pname}.single_track_plane must be 'coronal' or 'sagittal', got '{plane}'.")
        onix = p.get("onix_name")
        if onix and e is None:
            raise PipelineError(f"{name}: probes.{pname} has onix_name '{onix}' but there is no 'ephys' section "
                                "(survey_dir, and kilosort_dir once the survey is sorted).")
        if limits is not None and not onix:
            raise PipelineError(f"{name}: probes.{pname}.no_signal_above_um only makes sense for a probe with ephys (onix_name).")
        if limits is not None and not all(isinstance(x, (int, float)) for x in limits):
            raise PipelineError(f"{name}: probes.{pname}.no_signal_above_um must be numbers (µm above the tip), got {limits}.")
        if not isinstance(p.get("coronal_slice"), (int, type(None))):
            raise PipelineError(f"{name}: probes.{pname}.coronal_slice must be a whole number (atlas slice), "
                                f"got {p['coronal_slice']!r}.")
        if p.get("recording_config") and not (onix and has_hist):
            raise PipelineError(f"{name}: probes.{pname}.recording_config needs a probe with ephys (onix_name) and tracks.")
        probes[pname] = Probe(pname, tracks, [str(x or "") for x in notes], onix, limits, plane, p.get("coronal_slice"),
                              _path(p.get("recording_config"), path.parent))
    if e is not None and not any(p.has_ephys for p in probes.values()):
        raise PipelineError(f"{name}: there is an 'ephys' section but no probe has an onix_name (e.g. ProbeA).")
    onix_names = [p.onix_name for p in probes.values() if p.has_ephys]
    if len(set(onix_names)) != len(onix_names):
        raise PipelineError(f"{name}: two probes share the same onix_name: {onix_names}.")

    layered = raw.get("layered_areas") or []
    if not isinstance(layered, list):
        raise PipelineError(f"{name}: layered_areas must be a list of area acronyms, e.g. [MOs, PL].")

    out = _path(raw.get("output_dir"), path.parent) or DEFAULT_OUTPUT_ROOT / mouse
    return Config(
        path=path, mouse=mouse, out=out, brainreg_dir=_path(h.get("brainreg_dir"), path.parent), atlas=atlas,
        raw_dir=_path(h.get("raw_dir"), path.parent), background_image=h.get("background_image"),
        signal_image=h.get("signal_image"), other_images=other, voxel_um=voxel,
        orientation=h.get("orientation"), probes=probes,
        survey_dir=_path(e["survey_dir"], path.parent) if e else None,
        kilosort_dir=_path(e.get("kilosort_dir"), path.parent) if e else None,
        layered_areas=[str(a) for a in layered],
    )
