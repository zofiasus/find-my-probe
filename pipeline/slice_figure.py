"""
A presentation figure: one coronal section of the histology with chosen areas marked, and a small 3D view
of the brain with those areas and the traced shanks of the probe.

    python -m pipeline.slice_figure configs/M00.yaml --probe mPFC --areas ACA PL [--shank 3]

Everything drawn is data:
    section       one physical coronal section of the brain as imaged (brainreg's downsampled.tiff, 25 µm
                  voxels, not warped), grey = background channel
    dye           the signal channel, shown above the level of the other hemisphere. A shank that leans
                  front to back crosses several sections, so the dye is the maximum over the few sections
                  the shank needs to cross the areas
    areas         the atlas regions as brainreg registered them to this brain (registered_atlas.tiff), in
                  the hemisphere of the probe, drawn as lighter blobs: their outlines are rounded (BLOB_UM)
    3D view       the atlas brain, the same areas, and a straight line fitted to each track traced in napari
The figure goes to <output>/figures/slice_figure/<mouse>_<probe>_slice.png, with a .txt that says what it shows
and a .svg of the same figure for editing (blobs, labels and scale bar are vector objects; the photos are embedded).
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy import ndimage

from . import tracks
from .config import PipelineError, load_config, need_file

AREA_COLORS = ["#3f7ad9", "#e6ae2c", "#3aa66b", "#b565c9"]    # first area, second area, ...
DYE_COLOR = np.array([1.0, 0.33, 0.28])
UP = 4                              # the 25 µm section is drawn 4x larger (smooth interpolation, no new detail)
DYE_FLOOR_PCT = 99.5                # dye is shown above this percentile of the hemisphere without a probe
BLOB_UM = 100                       # the area outlines are rounded with a Gaussian this wide


def to_sample(field, pts_um):
    """Atlas µm -> voxel of the imaged brain: the voxel whose atlas position (brainreg's deformation
    fields, mm) is nearest. Returns the voxels and how far off each is (µm)."""
    coarse = field[:, ::4, ::4, ::4]
    vox, err = [], []
    for p in np.atleast_2d(pts_um) / 1000.0:
        d = ((coarse - p[:, None, None, None]) ** 2).sum(0)
        c = np.array(np.unravel_index(np.argmin(d), d.shape)) * 4
        lo, hi = np.maximum(c - 6, 0), np.minimum(c + 7, field.shape[1:])
        d = ((field[:, lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] - p[:, None, None, None]) ** 2).sum(0)
        vox.append(np.array(np.unravel_index(np.argmin(d), d.shape)) + lo)
        err.append(float(np.sqrt(d.min()) * 1000))
    return np.array(vox), np.array(err)


def load(cfg):
    """The imaged brain (not warped) and the atlas registered to it."""
    d = cfg.need_brainreg_dir()
    hint = "Run step 0 (register) first."
    if not cfg.signal_image:
        raise PipelineError(f"{cfg.path.name}: histology.signal_image is not set (the channel with the probe dye).")
    red = sorted(d.glob(f"downsampled_{Path(cfg.signal_image).stem}.tif*"))
    if len(red) != 1:
        raise PipelineError(f"Expected one image 'downsampled_{Path(cfg.signal_image).stem}.tiff' in\n  {d}\n  found {len(red)}.")
    vol = {
        "green": tifffile.imread(need_file(d / "downsampled.tiff", "background image of the brain", hint)),
        "red": tifffile.imread(red[0]),
        "labels": tifffile.imread(need_file(d / "registered_atlas.tiff", "atlas registered to the brain", hint)),
        "hemi": tifffile.imread(need_file(d / "registered_hemispheres.tiff", "hemispheres registered to the brain", hint)),
        "field": np.stack([tifffile.imread(need_file(d / f"deformation_field_{i}.tiff", "deformation field", hint))
                           for i in range(3)]),
    }
    if len({v.shape[-3:] for v in vol.values()}) != 1:
        raise PipelineError(f"The images in {d} do not have the same shape; were they made by one registration?")
    return vol


def area_ids(atlas, acronym):
    try:
        return [atlas.structures[acronym]["id"]] + [atlas.structures[a]["id"] for a in atlas.get_structure_descendants(acronym)]
    except KeyError:
        raise PipelineError(f"'{acronym}' is not an area of the atlas {atlas.atlas_name}.") from None


def shank_path(cfg, vol, name, ids, res):
    """The traced track in the imaged brain: voxels (section, row, column), and for each point the index
    of the area it is in (-1 = none), read from the atlas registered to this brain."""
    spline = tracks.spline_um(cfg, name)[::8]
    vox, err = to_sample(vol["field"], spline)
    if err.max() > 2 * res:
        raise PipelineError(f"Track {name}: could not place it in the imaged brain (up to {err.max():.0f} µm off).")
    lab = vol["labels"][vox[:, 0], vox[:, 1], vox[:, 2]]
    area = np.full(len(vox), -1)
    for k, group in enumerate(ids):
        area[np.isin(lab, group)] = k
    return spline, vox, area


def length_um(spline, keep):
    step = np.r_[0, np.linalg.norm(np.diff(spline, axis=0), axis=1)]
    return float(step[keep].sum())


def straight(spline):
    """The straight line that fits a traced track best (a shank is straight; a hand-traced track wobbles),
    from the top of the track to its tip, and how far the track strays from it (µm)."""
    centre = spline.mean(0)
    along = np.linalg.svd(spline - centre, full_matrices=False)[2][0]
    t = (spline - centre) @ along
    line = centre + np.linspace(t[0], t[-1], len(spline))[:, None] * along
    off = (spline - centre) - np.outer(t, along)
    return line, float(np.linalg.norm(off, axis=1).max())


def render_inset(atlas_name, areas, colors, side, splines, folder):
    """Small 3D view from the side of the probe: brain, areas, shanks. Returns RGB on black."""
    import brainrender                       # imported here: opens a (hidden) VTK window
    from brainrender import Scene
    from brainrender.actors import Points

    brainrender.settings.OFFSCREEN = True
    brainrender.settings.SHOW_AXES = False
    brainrender.settings.BACKGROUND_COLOR = "black"
    brainrender.settings.ROOT_ALPHA = 0.5
    brainrender.settings.ROOT_COLOR = [1, 1, 1]
    scene = Scene(atlas_name=atlas_name, title=None, inset=False, screenshots_folder=folder, check_latest=False)
    for a, c in zip(areas, colors):
        scene.add_brain_region(a, alpha=0.75, color=c, hemisphere=side, silhouette=False)
    for sp in splines:                       # radius 60 µm: drawn wider than a shank (70 µm across) to stay visible
        scene.add(Points(sp[::4], colors="#ff3b30", radius=60, alpha=1))
    centre = np.vstack(splines).mean(0)
    z = -44000 if side == "left" else 33000                  # brainrender mirrors left-right: the left side is at -z
    cam = {"pos": (centre[0] - 5000, centre[1] - 9000, z), "viewup": (0, -1, 0),
           "focal_point": (6600, 3900, -5700), "clipping_range": (1000, 90000)}
    scene.render(camera=cam, zoom=1.75, interactive=False)
    name = "_slice_figure_inset.png"
    img = plt.imread(scene.screenshot(name=name, scale=2))[..., :3]
    scene.close()
    (Path(folder) / name).unlink(missing_ok=True)
    rows, cols = np.where(img.max(-1) > 0.02)                 # trim the empty border
    return img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def section_image(vol, s0, slab, probe_side):
    """Grey section with the dye on top, and the level above which the dye channel is shown."""
    green, red, labels, hemi = vol["green"][s0].astype(float), vol["red"][slab[0]:slab[1] + 1].max(0).astype(float), vol["labels"][s0], vol["hemi"][s0]
    brain = labels > 0
    lo, hi = np.percentile(green[brain], [1, 99.8])
    grey = 0.78 * np.clip((green - lo) / (hi - lo), 0, 1)             # tissue stays below white: room for the marks
    other = brain & (hemi != probe_side) & (hemi > 0)
    floor = np.percentile(red[other], DYE_FLOOR_PCT)
    top = np.percentile(red[brain & (hemi == probe_side)], 99.8)
    dye = np.clip((red - floor) / max(top - floor, 1), 0, 1) ** 0.6
    return grey, dye, floor


def draw(vol, s0, slab, masks, names, colors, inset, res, layers=False):
    """The figure. masks: one boolean image per area (probe hemisphere, section s0).
    layers (for the svg): the blobs are vector shapes between two pictures, the section below and the dye above,
    instead of being mixed into one picture. The colours come out the same as without layers."""
    probe_side = int(np.bincount(vol["hemi"][s0][np.any(masks, 0)]).argmax())
    grey, dye, _ = section_image(vol, s0, slab, probe_side)
    brain = vol["labels"][s0] > 0
    rows, cols = np.where(brain & (vol["hemi"][s0] == probe_side))
    mid = int(np.median(np.where(np.diff((vol["hemi"][s0] == probe_side).astype(int), axis=1) != 0)[1]))
    pad = int(300 / res)                                     # the hemisphere of the probe, a little past the midline
    r0, r1 = max(rows.min() - pad, 0), min(rows.max() + pad, grey.shape[0])
    c0, c1 = (mid - pad, cols.max() + pad) if cols.mean() > mid else (cols.min() - pad, mid + pad)
    c0, c1 = max(c0, 0), min(c1, grey.shape[1])
    big = lambda a, order: ndimage.zoom(a[r0:r1, c0:c1].astype(float), UP, order=order)
    G, D = np.clip(big(grey, 3), 0, 1), np.clip(big(dye, 1), 0, 1)
    M = [ndimage.gaussian_filter(big(m, 1), BLOB_UM / res * UP) > 0.5 for m in masks]      # blobs: rounded outlines, no line
    soft = [ndimage.gaussian_filter(m.astype(float), 0.5 * UP) for m in M]
    section = np.repeat(G[..., None], 3, -1)
    img = section
    for g in soft:
        # a blob starts just inside its rounded outline, so two areas that touch stay two blobs
        # (as a vector shape it has one edge: the middle of that soft edge)
        a = 0.3 * (g > 0.7 if layers else np.clip((g - 0.5) / 0.4, 0, 1))[..., None]
        img = img * (1 - a) + a
    dyed = lambda d: np.clip(img * (1 - 0.7 * d) + DYE_COLOR * d, 0, 1)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(6.5, 6.5 * h / w), facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1])
    if not layers:
        ax.imshow(dyed(D[..., None]), interpolation="bicubic")
    else:
        ax.imshow(section, interpolation="bicubic", zorder=0, gid="section")           # gid: the name of the object in the svg
        for g, n in zip(soft, names):
            ax.contourf(g, levels=[0.7, 2], colors="white", alpha=0.3, antialiased=True, zorder=1).set_gid(f"area_{n}")
        # the dye as a see-through picture on top: the least opaque one that gives the colours above over the layers below
        want = dyed(np.maximum(D, 1e-3)[..., None])
        alpha = np.where(want > img, (want - img) / np.maximum(1 - img, 1e-6), (img - want) / np.maximum(img, 1e-6)).max(-1, keepdims=True)
        rgb = np.clip((want - img * (1 - alpha)) / alpha, 0, 1)
        ax.imshow(np.dstack([rgb, np.clip(alpha, 0, 1) * (D[..., None] > 0)]), interpolation="bicubic", zorder=1.5, gid="dye")
        ax.set(xlim=(-0.5, w - 0.5), ylim=(h - 0.5, -0.5))
    ax.axis("off")
    for m, n, c in zip(M, names, colors):
        if m.any():
            r, cc = np.unravel_index(np.argmax(ndimage.distance_transform_edt(m)), m.shape)
            ax.text(cc, r, n, color=c, fontsize=17, fontweight="bold", ha="center", va="center", gid=f"label_{n}")
    # the empty lower corner on the lateral side holds the 3D view, the other lower corner the scale bar
    lateral_right = cols.mean() > mid
    iw = 0.36
    ih = iw * inset.shape[0] / inset.shape[1] * w / h
    box = fig.add_axes([1 - iw - 0.015 if lateral_right else 0.015, 0.012, iw, ih])
    box.imshow(np.dstack([inset, np.clip(inset.max(-1) * 3, 0.5, 1)]), gid="view_3d")       # black becomes a dark see-through box
    box.axis("off")
    bar = 1000 / res * UP
    x0 = 0.04 * w if lateral_right else 0.96 * w - bar
    ax.plot([x0, x0 + bar], [0.965 * h] * 2, color="white", lw=2.5, solid_capstyle="butt", gid="scale_bar")
    ax.text(x0 + bar / 2, 0.955 * h, "1 mm", color="white", fontsize=10, ha="center", va="bottom")
    return fig


def run(cfg, probe_name, areas, shank=None, out=None):
    from brainglobe_atlasapi import BrainGlobeAtlas

    if probe_name not in cfg.probes:
        raise PipelineError(f"{cfg.path.name} has no probe '{probe_name}' (it has: {', '.join(cfg.probes)}).")
    probe = cfg.probes[probe_name]
    tracks.check(cfg, verbose=False)
    atlas = BrainGlobeAtlas(cfg.atlas, check_latest=False)
    res = float(atlas.resolution[0])
    ids = [area_ids(atlas, a) for a in areas]
    colors = AREA_COLORS[:len(areas)]
    vol = load(cfg)
    out = Path(out) if out else cfg.fig_dir / "slice_figure"
    out.mkdir(parents=True, exist_ok=True)

    paths = [shank_path(cfg, vol, name, ids, res) for name in probe.tracks]
    print(f"  track length inside each area (µm), probe {probe_name}:")
    inside = []
    for i, (spline, vox, area) in enumerate(paths):
        each = [length_um(spline, area == k) for k in range(len(areas))]
        inside.append(each)
        print(f"    shank {i}: " + ", ".join(f"{a} {x:.0f}" for a, x in zip(areas, each))
              + f";  sections {vox[:, 0].min()}-{vox[:, 0].max()}")
    if shank is None:                                          # the shank with most of its scarcest area
        shank = min(range(len(paths)), key=lambda i: (-min(inside[i]), -sum(inside[i])))
    elif not 0 <= shank < len(paths):
        raise PipelineError(f"Probe {probe_name} has shanks 0 to {len(paths) - 1}, not {shank}.")
    spline, vox, area = paths[shank]
    sec = vox[area >= 0, 0]
    if sec.size == 0:
        raise PipelineError(f"The traced track of shank {shank} does not pass through {' or '.join(areas)}: nothing to show.")
    if min(inside[shank]) == 0:
        print(f"  WARNING: the traced track of shank {shank} does not pass through "
              f"{', '.join(a for a, x in zip(areas, inside[shank]) if x == 0)}.")

    side_id = int(np.bincount(vol["hemi"][tuple(vox.T)]).argmax())
    # brainglobe names the hemispheres by the atlas: larger left-right index = 'left'
    side = "left" if np.mean([p[0][:, 2].mean() for p in paths]) > atlas.shape_um[2] / 2 else "right"
    lines = [straight(tracks.spline_um(cfg, name)) for name in probe.tracks]
    stray = max(off for _, off in lines)
    inset = render_inset(cfg.atlas, areas, colors, side, [line for line, _ in lines], out)

    s0 = int(np.bincount(sec).argmax())                        # the section that holds most of the shank's way through the areas
    slab = (int(sec.min()), int(sec.max()))                    # the sections the shank needs to cross the areas
    n = slab[1] - slab[0] + 1
    masks = [np.isin(vol["labels"][s0], g) & (vol["hemi"][s0] == side_id) for g in ids]
    own = np.isin(vol["labels"][s0, vox[:, 1], vox[:, 2]], sum(ids, []))          # the track drawn onto this one section
    blobs = [ndimage.gaussian_filter(m.astype(float), BLOB_UM / res) > 0.5 for m in masks]   # how far the blobs are from the atlas
    _, _, floor = section_image(vol, s0, slab, side_id)
    fig = draw(vol, s0, slab, masks, areas, colors, inset, res)
    f = out / f"{cfg.mouse}_{probe_name}_slice.png"
    fig.savefig(f, dpi=300, facecolor="black")
    plt.close(fig)
    with plt.rc_context({"svg.fonttype": "none"}):             # the labels stay text
        fig = draw(vol, s0, slab, masks, areas, colors, inset, res, layers=True)
        fig.savefig(f.with_suffix(".svg"), dpi=300, facecolor="black")
    plt.close(fig)
    f.with_suffix(".txt").write_text(
        f"{f.name}\n\n"
        f"{f.with_suffix('.svg').name}: the same figure for editing. Vector objects: the area blobs (one edge, at the middle of "
        f"the soft edge they have in the png), the labels (text, font DejaVu Sans) and the scale bar. Embedded pictures (photos "
        f"cannot be vector), 300 dpi: the section, the dye on top of the blobs, the 3D view.\n"
        f"mouse {cfg.mouse}, probe {probe_name}, shank {shank} (0 = first track in the config)\n"
        f"section: coronal section {s0} of the imaged brain ({cfg.brainreg_dir / 'downsampled.tiff'}; {res:.0f} µm voxels, not warped), "
        f"drawn {UP}x larger; scale bar: 1 mm of the imaged brain = {1000 / res:.0f} voxels\n"
        f"grey: background channel ({cfg.background_image})\n"
        f"red: dye channel ({cfg.signal_image}), maximum over {n} section(s) ({slab[0]}-{slab[1]}, {n * res:.0f} µm), "
        f"shown above {floor:.0f} counts = the {DYE_FLOOR_PCT}th percentile of the other hemisphere\n"
        f"areas: {', '.join(areas)} of {cfg.atlas} as registered to this brain by brainreg, hemisphere of the probe only; "
        f"drawn as blobs: outlines rounded with a {BLOB_UM} µm Gaussian, no line, a hairline gap where areas touch; "
        + "; ".join(f"the {a} blob covers {100 * (m & b).sum() / max(m.sum(), 1):.0f}% of {a} in this section and "
                    f"{100 * (b & ~m).sum() / max(b.sum(), 1):.0f}% of it lies outside {a}" for a, m, b in zip(areas, masks, blobs))
        + f"; {int(np.any(blobs, 0)[vox[area >= 0, 1], vox[area >= 0, 2]].sum())} of the traced points inside the areas lie inside a blob\n"
        f"traced track of shank {shank} inside {'/'.join(areas)}: {int((area >= 0).sum())} of {len(area)} points; "
        f"{int((own & (area >= 0)).sum())} of those also lie inside the outlines of this section\n"
        f"3D view: atlas brain, {', '.join(areas)} ({side} hemisphere in brainglobe's naming), a straight line fitted to each of the {len(paths)} traced tracks "
        f"(the traces stray up to {stray:.0f} µm from their line; drawn 120 µm wide, a shank is 70 µm)\n"
        f"view: left-right as brainreg stored it; which side is the animal's real left or right is not checked here "
        f"(compare with the surgery notes)\n")
    print(f"  saved {f}\n  saved {f.with_suffix('.svg')}")


def main():
    ap = argparse.ArgumentParser(prog="python -m pipeline.slice_figure", description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("config", help="configs/<MOUSE>.yaml")
    ap.add_argument("--probe", required=True, help="probe name as in the config")
    ap.add_argument("--areas", nargs="+", required=True, help="atlas acronyms to mark, e.g. ACA PL")
    ap.add_argument("--shank", type=int, help="shank to show, 0 = first (default: the one that runs furthest through the areas)")
    ap.add_argument("--out", help="folder for the figure (default: <output>/figures/slice_figure)")
    a = ap.parse_args()
    try:
        cfg = load_config(a.config)
        print(f"[slice-figure] mouse {cfg.mouse}, probe {a.probe}, areas {', '.join(a.areas)}")
        run(cfg, a.probe, a.areas, a.shank, a.out)
    except PipelineError as e:
        sys.exit(f"ERROR: {e}")


if __name__ == "__main__":
    main()
