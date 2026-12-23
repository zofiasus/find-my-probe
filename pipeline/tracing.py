"""
Open napari for one mouse, ready to trace or fix its tracks (README step 1):

    python -m pipeline trace configs/<MOUSE>.yaml

It loads the registered brain in atlas space with the track tracing tool (brainglobe-segmentation),
so the tracks saved before come back as layers with their names, and shows the dye channel in red.
Every saved track layer starts in 'move camera' mode, so a stray click does not add a point.

Before napari opens, the tracks folder is copied to tracks_backup/<date_time>/ next to it, because
Save in napari overwrites the saved tracks (no copy is made if the last one is the same).
"""

import filecmp
import fnmatch
import shutil
import time
from pathlib import Path

from .config import PipelineError

HINT = """
  The tracks named in the config: {names}
  Keys (with a track layer selected):  2 add points   3 select   4 move camera   Backspace delete the selected points
  When done: Trace tracks (Summarise ticked), Save, To brainrender, in that order. Then run:
    python -m pipeline check-tracks {config}
"""


def backup_tracks(tracks_dir):
    """Copy the saved tracks to tracks_backup/<date_time>/ next to them; return the copy (None if nothing to copy
    or the last copy is the same)."""
    tracks_dir = Path(tracks_dir)
    files = sorted(f.name for f in tracks_dir.glob("[!.]*") if f.is_file()) if tracks_dir.is_dir() else []
    if not files:
        return None
    root = tracks_dir.parent / "tracks_backup"
    last = max((d for d in root.glob("[!.]*") if d.is_dir()), default=None) if root.is_dir() else None
    if last is not None:
        same = filecmp.cmpfiles(tracks_dir, last, files, shallow=False)[0]
        if len(same) == len(files) and sorted(f.name for f in last.glob("[!.]*")) == files:
            return None
    dest = root / time.strftime("%Y-%m-%d_%H%M%S")
    part = root / f".copying_{dest.name}"           # hidden until complete, so a stopped copy never looks like a backup
    shutil.copytree(tracks_dir, part, ignore=shutil.ignore_patterns("._*", ".DS_Store"))
    part.rename(dest)
    return dest


def is_dye(layer_name, signal_image):
    """Is this napari layer the dye channel? The brainreg reader names a channel after its file, cut at the front
    ('903_..._red (downsampled)' for ds_sample_903_..._red.tif); the config may give the file as a pattern (*_red.tif)."""
    if not signal_image:
        return False
    part, stem = layer_name.split(" (")[0], Path(signal_image).stem
    return stem.endswith(part) or fnmatch.fnmatch(part, "*" + stem.rsplit("*", 1)[-1])


def run(cfg):
    import napari
    from brainglobe_segmentation.segment import SegmentationWidget
    from napari.layers import Image, Points

    d = cfg.need_brainreg_dir()
    if not (d / "brainreg.json").is_file():
        raise PipelineError(f"{d} has no brainreg.json: run step 0 (register) first, or fix histology.brainreg_dir.")
    copy = backup_tracks(cfg.tracks_dir)
    if copy:
        print(f"  copied the saved tracks to {copy}")

    mb = sum(f.stat().st_size for f in d.glob("downsampled_standard*.tiff")) / 1e6
    print(f"loading {mb:.0f} MB of images from {d}\n  (minutes on a slow network drive; the napari window opens when done)",
          flush=True)
    viewer = napari.Viewer(title=f"{cfg.mouse}: trace the tracks")
    widget = SegmentationWidget(viewer)
    viewer.window.add_dock_widget(widget, name="Region/track segmentation")
    # what the widget's 'Load project (atlas space)' button does after its folder dialog
    widget.plugin = "brainglobe-napari-io.brainreg_read_dir_atlas_space"
    widget.atlas_space = True
    widget.directory = d
    widget.load_brainreg_directory()

    for layer in viewer.layers:
        if isinstance(layer, Image) and is_dye(layer.name, cfg.signal_image):
            layer.colormap, layer.blending, layer.visible = "red", "additive", True
        elif isinstance(layer, Points):
            layer.mode = "pan_zoom"
    names = [t for p in cfg.probes.values() for t in p.tracks]
    print(HINT.format(names=", ".join(names), config=cfg.path))
    napari.run()
