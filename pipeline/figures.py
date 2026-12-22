"""
Figures, made AFTER the ephys alignment from the channel table (probes without ephys are drawn
from their traced tracks instead). All go to <output>/figures/ with the mouse id in the name:

    <mouse>_probe_alignment.png / .pdf     3D brain with every channel coloured by Allen area, and
                                           each probe drawn to scale with the area of every channel;
                                           electrodes chosen for the recordings in magenta
    <mouse>_<probe>_section.png            atlas and histology cut along the plane of the probe,
                                           with the aligned shanks on top, and the probe drawn as above

Next to each shank of a probe with ephys, the drawing of the probe shows what the survey found there:
LFP power in the bands of BANDS_SHOWN (one colour strip per band) and every sorted unit at its depth
(across = firing rate, size = spike amplitude, colour = Bombcell label).

The figures number shanks from 0 (the tables keep 1 = first, see locations.py).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch, Polygon, Rectangle
from scipy import ndimage

from . import locations, survey
from .config import PipelineError
from .survey_qc import LABEL_COLORS

MIDLINE_ML_UM = locations.MIDLINE_ML_UM   # larger ML = the mouse's left (brainglobe 'asr')
SHANK_COLORS = ["#ff00ff", "#00e5ff", "#ffea00", "#ffffff", "#ff8c00", "#7fff00"]
PIXEL_UM = 10                 # resolution of the cut sections
MIN_LABEL_AREA_PX = 120       # smallest region piece that gets a text label
# camera in front of, to the left of and above the brain (brainrender: x = AP, y = DV, z = -ML)
ANGLED_CAMERA = {"pos": (-13400, -14000, -35300), "focal_point": (6600, 4000, -5700),
                 "viewup": (0, -1, 0), "clipping_range": (15000, 70000)}


RECORDING_COLOR = "magenta"      # electrodes chosen for the experiment recordings
# drawn next to each shank. The table has more bands
# (survey.BANDS) and the LFP / AP rms: add a column name here to show it.
BANDS_SHOWN = {"delta_power": "delta", "theta_power": "theta", "slow_gamma_power": "gamma", "ripple_power": "ripple"}
COLOR_RANGE = (2, 98)            # percentiles of a band over the probe that span the colour scale
FR_LO, FR_HI = 0.05, 100.0       # firing rates across the unit lane (Hz, log scale)
UNIT_NAMES = {"good": "single unit (Bombcell good)", "mua": "multi-unit (MUA)", "non_soma": "non-somatic"}
# x layout of the probe drawing: half-width of a shank, width of a band strip, of the unit lane, of a gap
SHANK_W, STRIP_W, UNIT_W, GAP = 0.34, 0.11, 0.6, 0.05
INCH_PER_X = 0.95                # figure inches per x unit of the probe drawing


def unit_colors(labels):
    return [LABEL_COLORS.get(l, "#e377c2") for l in labels]


def unit_size(amp_uv):
    """Marker area of a unit with that spike amplitude."""
    return np.clip(np.asarray(amp_uv, float) / 12, 4, 22) ** 2 / 6


def fr_pos(hz):
    """Where a firing rate sits across the unit lane: 0 (FR_LO) ... 1 (FR_HI), log scale."""
    return np.log10(np.clip(hz, FR_LO, FR_HI) / FR_LO) / np.log10(FR_HI / FR_LO)


def band_label(col):
    lo, hi = survey.BANDS[col]
    return f"{BANDS_SHOWN[col]} {lo}-{hi} Hz"


def chosen_runs(axial, chosen):
    """Index arrays of the runs of electrodes chosen for the recordings (a gap of more than 45 µm starts a new run)."""
    idx = np.where(chosen)[0]
    idx = idx[np.argsort(axial[idx], kind="stable")]
    return np.split(idx, np.where(np.diff(axial[idx]) > 45)[0] + 1) if len(idx) else []


def prepare(cfg, T):
    """Add the columns the drawings use: label, segment, color, usable."""
    T = T.copy()
    T["usable"] = T["signal_ok"] & T["in_atlas_brain"]
    # label drawn on the probe: the area, or the tract acronym where the area mapping says "root"
    T["label"] = np.where(T["area"] == "root", T["acronym"], T["area"])
    T.loc[~T["in_atlas_brain"], "label"] = "outside"
    layered = T["area"].isin(cfg.layered_areas) & (T["label"] != "outside")
    T["segment"] = np.where(layered, T["acronym"], T["label"])
    T["color"] = np.where(T["area"] == "root", T["acronym_color"], T["area_color"])   # tracts are grey in the atlas
    return T


def side_of(T):
    """'left', 'right' or 'both': where the points are (brainglobe naming)."""
    left = (T["ccf_ml_um"] > MIDLINE_ML_UM).mean()
    return "left" if left > 0.9 else "right" if left < 0.1 else "both"


# ---------------------------------------------------------------- 3D renders
def render_3d(T, atlas_name, folder, camera, name, zoom):
    import brainrender                       # imported here: opens a (hidden) VTK window
    from brainrender import Scene
    from brainrender.actors import Points

    brainrender.settings.OFFSCREEN = True
    brainrender.settings.SHOW_AXES = False
    scene = Scene(atlas_name=atlas_name, title=None, screenshots_folder=folder)
    known = set(scene.atlas.lookup_df["acronym"])
    in_brain = T[T["usable"] & ~T["area"].isin(["root", "void"])]
    for area in in_brain["area"].value_counts().index[:5]:           # faint meshes for orientation
        if area in known:
            g = in_brain[in_brain["area"] == area]
            scene.add_brain_region(area, alpha=0.1, color=g["area_color"].iloc[0],
                                   hemisphere=side_of(g), silhouette=False)
    for (usable, color), g in T.groupby(["usable", "color"]):
        xyz = g[["ccf_ap_um", "ccf_dv_um", "ccf_ml_um"]].to_numpy()
        scene.add(Points(xyz, colors=color if usable else "#9a9a9a", radius=45 if usable else 28,
                         alpha=1 if usable else 0.7))
    chosen = T.loc[T["in_recording"], ["ccf_ap_um", "ccf_dv_um", "ccf_ml_um"]].to_numpy()
    if len(chosen):                                         # electrodes chosen for the recordings: a halo round the track
        scene.add(Points(chosen, colors=RECORDING_COLOR, radius=85, alpha=0.3))
    scene.render(camera=camera, zoom=zoom, interactive=False)
    path = scene.screenshot(name=name, scale=2)
    scene.close()
    img = plt.imread(path)
    (folder / name).unlink(missing_ok=True)
    return img


# ---------------------------------------------------------------- probe drawn to scale
def _text_color(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "black" if 0.299 * r + 0.587 * g + 0.114 * b > 140 else "white"


def probe_layout(T, probe):
    """What is drawn next to each shank and the room it takes: (band columns, x step from one shank to
    the next, x limits). A probe without ephys has no survey: its shanks stand close together."""
    P = T[T["probe"] == probe.name]
    bands = [c for c in BANDS_SHOWN if c in P and P[c].notna().any()]
    side = GAP + len(bands) * STRIP_W + GAP + UNIT_W if bands else 0.3
    pitch = 2 * SHANK_W + side + (0.3 if bands else 0.02)
    return bands, pitch, (-0.6, (len(probe.tracks) - 1) * pitch + SHANK_W + side + 0.1)


def probe_inches(T, probe):
    """Width the drawing of a probe needs in a figure."""
    lo, hi = probe_layout(T, probe)[2]
    return max((hi - lo) * INCH_PER_X, 2.75)


def draw_probe(ax, T, probe, layered=(), units=None):
    """The shanks of one probe side by side, coloured by the area each site sits in. For a probe with
    ephys, right of each shank: one strip per LFP band of the survey, then its sorted units."""
    P = T[T["probe"] == probe.name]
    aligned = bool(P["aligned"].iloc[0])
    n = len(probe.tracks)
    bands, pitch, xlim = probe_layout(T, probe)
    top = P["axial_um"].max()
    w = SHANK_W
    # one colour scale per band for the whole probe, so the shanks compare (log power)
    scale = {c: (v, *np.nanpercentile(v, COLOR_RANGE)) for c in bands for v in [np.log10(P[c].where(P[c] > 0))]}
    for shank in range(n):
        i = shank * pitch                                   # x of this shank
        g = P[P["shank"] == shank].sort_values("axial_um")
        d = g["axial_um"].to_numpy()
        lab = g["segment"].to_numpy()
        half = np.median(np.diff(np.unique(d))) / 2         # half the site spacing
        starts = np.r_[0, np.where(lab[1:] != lab[:-1])[0] + 1, len(g)]
        for a, b in zip(starts[:-1], starts[1:]):           # one rectangle per run of the same area
            lo, hi = d[a] - half, d[b - 1] + half
            if lab[a] == "outside":
                ax.add_patch(Rectangle((i - w, lo), 2 * w, hi - lo, fc="white", ec="0.5", ls="--", lw=0.8))
                if hi - lo > 500:
                    ax.text(i, (lo + hi) / 2, "outside\natlas brain", ha="center", va="center", fontsize=6.5, color="0.4")
                continue
            c = g["color"].iloc[a]
            ax.add_patch(Rectangle((i - w, lo), 2 * w, hi - lo, fc=c, ec="k", lw=0.3))
            if hi - lo >= min(120 if g["area"].iloc[a] in layered else 170, 0.035 * top):   # short probes: smaller boxes still fit a label
                hatched = not g["signal_ok"].iloc[(a + b) // 2]    # where the label goes; black on a white box reads over the hatching
                ax.text(i, (lo + hi) / 2, lab[a], ha="center", va="center", fontsize=7, zorder=5,
                        color="black" if hatched else _text_color(c),
                        bbox=dict(fc="white", ec="none", alpha=0.8, pad=1) if hatched else None)
        bad = g[~g["signal_ok"] & g["in_atlas_brain"]]      # inside the atlas brain, no neural signal
        if len(bad):
            lo, hi = bad["axial_um"].min() - half, bad["axial_um"].max() + half
            ax.add_patch(Rectangle((i - w, lo), 2 * w, hi - lo, fc="white", alpha=0.55, ec="none"))
            ax.add_patch(Rectangle((i - w, lo), 2 * w, hi - lo, fc="none", ec="0.25", hatch="////", lw=0.6))
        for run in chosen_runs(d, g["in_recording"].to_numpy()):       # outline each run of chosen electrodes
            lo, hi = d[run].min() - half, d[run].max() + half
            ax.add_patch(Rectangle((i - w, lo), 2 * w, hi - lo, fc="none", ec=RECORDING_COLOR, lw=1.8, zorder=6))
            if hi - lo < 100:                               # a few electrodes on their own: too thin to see, add an arrow
                ax.plot(i - w - 0.07, (lo + hi) / 2, marker=">", color=RECORDING_COLOR, markersize=6, zorder=6,
                        clip_on=False)
        ax.add_patch(Polygon([(i - w, d[0] - half), (i + w, d[0] - half), (i, d[0] - half - 0.037 * top)],
                             fc="0.35", ec="k", lw=0.3))
        if bands:
            x0 = i + w + GAP                                # band strips start here
            xu = x0 + len(bands) * STRIP_W + GAP            # unit lane starts here
            row = np.round((d - d[0]) / (2 * half)).astype(int)
            for k, c in enumerate(bands):
                v, lo, hi = scale[c]
                # one value per electrode row (mean of its sites); rows without a site stay empty
                img = v[g.index].groupby(row).mean().reindex(range(row.max() + 1)).to_numpy()
                ax.imshow(img[:, None], extent=(x0 + k * STRIP_W, x0 + (k + 1) * STRIP_W - 0.012, d[0] - half,
                                                d[0] + (2 * len(img) - 1) * half),
                          origin="lower", aspect="auto", cmap="viridis", vmin=lo, vmax=hi, interpolation="nearest")
                ax.text(x0 + (k + 0.45) * STRIP_W, top * 1.012, BANDS_SHOWN[c], rotation=90, ha="center", va="bottom", fontsize=6)
            for hz in (0.1, 1, 10, 100):                    # faint guide lines of the firing-rate scale
                ax.plot([xu + UNIT_W * fr_pos(hz)] * 2, [d[0] - half, top], color="0.88", lw=0.6, zorder=0)
                ax.text(xu + UNIT_W * fr_pos(hz), d[0] - half - 0.008 * top, f"{hz:g}", ha="center", va="top", fontsize=5, color="0.3")
            ax.text(xu + UNIT_W / 2, d[0] - half - 0.03 * top, "Hz", ha="center", va="top", fontsize=5, color="0.3")
            none = units is not None and not (units["probe"] == probe.name).any()      # e.g. a survey that is not sorted
            ax.text(xu + UNIT_W / 2, top * 1.012, "no units\n(not sorted)" if none else "units", ha="center", va="bottom", fontsize=6)
            if units is not None:
                u = units[(units["probe"] == probe.name) & (units["shank"] == shank)]
                u = u.sort_values("label", key=lambda s: s == "good")      # single units on top
                ax.scatter(xu + UNIT_W * fr_pos(u["firing_rate_hz"]), u["axial_um"], s=unit_size(u["amp_uV"]),
                           c=unit_colors(u["label"]), alpha=0.6, lw=0)
            banks = g.groupby("bank")["axial_um"].agg(["min", "max"])
            if {"A", "B"} <= set(banks.index):              # the two halves are separate recordings: a step here is not anatomy
                y = (banks.loc["A", "max"] + banks.loc["B", "min"]) / 2
                ax.plot([x0, xu + UNIT_W], [y, y], color="0.3", ls=":", lw=0.8)
        unaligned = "n_lines" in g and (g["n_lines"] == 0).any()             # saved in the GUI without a reference line
        note = probe.shank_notes[shank]
        ax.text(i, top * 1.033, ("NOT aligned\n" if unaligned else "") + f"shank {shank}" + (f"\n({note})" if note else "\n"),
                ha="center", va="bottom", fontsize=8, color="crimson" if unaligned else "k")
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.02 * top - 0.037 * top, top * 1.1)
    ax.set_xticks([])
    ax.set_yticks(np.arange(0, top + 1, 1000 if top > 3000 else 500))
    ax.set_ylabel("Distance from probe tip (µm)" if aligned else "Distance from the end of the trace (µm)")
    for s in ["top", "right", "bottom"]:
        ax.spines[s].set_visible(False)


def area_handles(T):
    areas = T[T["label"] != "outside"].drop_duplicates("label").sort_values(["division", "label"])
    return [Patch(fc=r.color, ec="k", lw=0.3,
                  label=f"{r.label}  {r.area_name if r.area != 'root' else r['name']}"[:60])
            for _, r in areas.iterrows()]


def symbol_legend(fig, T, units):
    """Legend, bottom right, of everything on the probe drawings that is not an area."""
    items = []                                              # (handle, label)
    if (~T["signal_ok"] & T["in_atlas_brain"]).any():
        items.append((Patch(fc="white", ec="0.25", hatch="////"), "no neural signal: area from histology only"))
    if (~T["in_atlas_brain"]).any():
        items.append((Patch(fc="white", ec="0.5", ls="--"), "outside the atlas brain"))
    for label in [l for l in LABEL_COLORS if l in set(units["label"])] + sorted(set(units["label"]) - set(LABEL_COLORS)):
        items.append((plt.Line2D([], [], color=unit_colors([label])[0], marker="o", markersize=4, alpha=0.7, linewidth=0),
                      f"unit of the survey: {UNIT_NAMES.get(label, label)}"))
    if len(units):
        sizes = (60, 150, 260)                              # scatter sizes are areas, marker sizes diameters
        items.append((tuple(plt.Line2D([], [], marker="o", color="0.45", lw=0, markersize=(4 * unit_size(a) / np.pi) ** 0.5)
                            for a in sizes),
                      f"unit size = spike amplitude ({', '.join(map(str, sizes))} µV); "
                      f"across = firing rate, {FR_LO:g} to {FR_HI:g} Hz (log)"))
    if T["in_recording"].any():
        items.append((Patch(fc="none", ec=RECORDING_COLOR, lw=1.8), "electrodes chosen for the recordings"))
    if any(c in T and T[c].notna().any() for c in BANDS_SHOWN):
        items.append((plt.Line2D([], [], color="0.3", ls=":", lw=0.8), "bank change (two separate recordings)"))
    if items:
        fig.legend(*zip(*items), loc="lower right", bbox_to_anchor=(0.99, 0.005), fontsize=7.5, frameon=False,
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=0.8)}, handlelength=3.2)


def band_colorbar(fig, T, rect):
    """Colour scale of the band strips, with what the bands are."""
    bands = [c for c in BANDS_SHOWN if c in T and T[c].notna().any()]
    if not bands:
        return
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis"), cax=fig.add_axes(rect), orientation="horizontal", ticks=[0, 1])
    bar.ax.set_xticklabels(["low", "high"], fontsize=7)
    bar.ax.set_title("LFP power of the survey along each shank: " + ", ".join(band_label(c) for c in bands)
                     + f"\neach band on its own log scale ({COLOR_RANGE[0]} to {COLOR_RANGE[1]} % of its values on this probe)",
                     fontsize=7, loc="left")


def summary_figure(cfg, T, units):
    side = side_of(T)
    angled = dict(ANGLED_CAMERA)
    if side == "right":                                     # mirror the camera to the other side
        angled["pos"] = (*angled["pos"][:2], -2 * MIDLINE_ML_UM - angled["pos"][2])
    cfg.fig_dir.mkdir(parents=True, exist_ok=True)
    images = [render_3d(T, cfg.atlas, cfg.fig_dir, angled, "_render_angled.png", 1.9),
              render_3d(T, cfg.atlas, cfg.fig_dir, "sagittal" if side == "right" else "sagittal2", "_render_side.png", 1.8)]

    probes = list(cfg.probes.values())
    widths = [probe_inches(T, p) for p in probes]
    fig = plt.figure(figsize=(7.5 + sum(widths), 10.5))
    gs = fig.add_gridspec(2, 1 + len(probes), width_ratios=[6.25] + widths,
                          left=0.01, right=0.99, top=0.93, bottom=0.2, wspace=0.16, hspace=0.02)
    for k, img in enumerate(images):
        ax = fig.add_subplot(gs[k, 0])
        ax.imshow(img)
        ax.axis("off")
    fig.text(0.012, 0.955, "a", fontsize=16, fontweight="bold")
    what = "Recording channels" if T["aligned"].all() else "Recording channels / traced tracks"
    fig.text(0.03, 0.955, f"{what} in the Allen atlas ({cfg.mouse})", fontsize=12)
    for k, probe in enumerate(probes):
        ax = fig.add_subplot(gs[:, 1 + k])
        draw_probe(ax, T, probe, cfg.layered_areas, units)
        aligned = T.loc[T["probe"] == probe.name, "aligned"].iloc[0]
        ax.set_title(f"{probe.name} probe" + ("" if aligned else "\n(trace only)"), fontsize=12, pad=28)
        fig.text(ax.get_position().x0 - 0.035, 0.955, "bcdefgh"[k], fontsize=16, fontweight="bold")
    title = "Allen areas; grey = fibre tracts"
    if cfg.layered_areas:
        title = f"Allen areas (layers shown on the probe for {', '.join(cfg.layered_areas)} only); grey = fibre tracts"
    fig.legend(handles=area_handles(T), loc="lower left", bbox_to_anchor=(0.01, 0.005), ncol=5, fontsize=7,
               frameon=False, title=title, title_fontsize=8, alignment="left")
    symbol_legend(fig, T, units)
    band_colorbar(fig, T, [0.56, 0.135, 0.1, 0.011])
    out = cfg.fig_dir / f"{cfg.mouse}_probe_alignment.png"
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"  saved {out} and .pdf")


# ---------------------------------------------------------------- sections along the probe
AXIS_NAMES = [("anterior", "posterior"), ("dorsal", "ventral"), ("right", "left")]   # atlas axes AP, DV, ML


def direction_label(vec):
    """Name of the anatomical direction a vector mostly points to."""
    i = int(np.argmax(np.abs(vec)))
    return AXIS_NAMES[i][1] if vec[i] > 0 else AXIS_NAMES[i][0]


def norm01(img, lo=1, hi=99.7):
    vals = img[img > 0]
    if vals.size == 0:
        return np.zeros_like(img, dtype=float)
    a, b = np.percentile(vals, [lo, hi])
    return np.clip((img - a) / (b - a + 1e-9), 0, 1)


def fit_plane(shanks, single_track_plane):
    """Plane through all shanks: u = along the shanks (pointing ventral), v = across them, n = normal.
    One shank does not define a plane, so it is cut 'coronal' (plane contains the shank and the
    left-right axis) or 'sagittal' (shank and front-back axis)."""
    pts = np.vstack(shanks)
    centre = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centre, full_matrices=False)
    u, v, _ = vt
    if u[1] < 0:
        u = -u
    if len(shanks) == 1:
        axis = np.array([0.0, 0.0, 1.0]) if single_track_plane == "coronal" else np.array([1.0, 0.0, 0.0])
        v = axis - (axis @ u) * u
        v /= np.linalg.norm(v)
    if v[np.argmax(np.abs(v))] < 0:                 # stable orientation
        v = -v
    n = np.cross(u, v)
    if len(shanks) == 1:
        # same plane, drawn with the chosen atlas axis horizontal so the shank shows its real tilt
        v = axis - (axis @ n) * n
        v /= np.linalg.norm(v)
        u = np.cross(n, v)
        if u[1] < 0:
            u = -u
        n = np.cross(u, v)
    return centre, u, v, n


def cut(volume, res, centre, u, v, half, order):
    """Sample a volume on the plane through centre spanned by u and v (order 0 = labels, 1 = images)."""
    a = np.arange(-half, half, PIXEL_UM)
    A, B = np.meshgrid(a, a, indexing="ij")
    vox = (centre[:, None, None] + u[:, None, None] * A + v[:, None, None] * B) / res
    return ndimage.map_coordinates(volume, vox, order=order, cval=0, mode="constant")


def label_positions(section, structures):
    """One label per connected piece of each region, at its most interior pixel."""
    out = []
    for sid in np.unique(section):
        if sid == 0:
            continue
        pieces, k = ndimage.label(section == sid)
        for j in range(1, k + 1):
            piece = pieces == j
            if piece.sum() >= MIN_LABEL_AREA_PX:
                r, c = np.unravel_index(np.argmax(ndimage.distance_transform_edt(piece)), piece.shape)
                out.append((r, c, structures[sid]["acronym"]))
    return out


def section_figure(cfg, T, probe, atlas, green, red, units, shank=None):
    """Cut the atlas and the histology along the probe (or along one shank) and draw the shanks."""
    res = float(atlas.resolution[0])
    P = T[(T["probe"] == probe.name) & T["in_atlas_brain"]]
    shown = [shank] if shank is not None else sorted(P["shank"].unique())
    lines = [P[P["shank"] == s].sort_values("axial_um", ascending=False) for s in shown]   # top -> tip
    pts = [g[["ccf_ap_um", "ccf_dv_um", "ccf_ml_um"]].to_numpy() for g in lines]
    if any(len(p) < 2 for p in pts):
        raise PipelineError(f"Probe {probe.name}: a shank has no points inside the atlas brain, cannot cut a section.")

    if probe.coronal_slice is not None:             # true coronal section; the probe is projected onto it
        centre = np.vstack(pts).mean(axis=0)
        centre[0] = probe.coronal_slice * res
        u, v, n = np.eye(3)[1], np.eye(3)[2], np.eye(3)[0]
        what = f"a true coronal plane at atlas slice {probe.coronal_slice} (probe projected onto it)"
    else:
        centre, u, v, n = fit_plane(pts, probe.single_track_plane)
        what = (f"the plane of the {len(pts)} shanks" if len(pts) > 1
                else f"the shank ({probe.single_track_plane}-like plane)")

    half = 7000
    ann = cut(atlas.annotation, res, centre, u, v, half, order=0)
    rows, cols = np.nonzero(ann)
    if rows.size == 0:
        raise PipelineError(f"Probe {probe.name}: the section through the probe misses the atlas brain. "
                            "Check probes.<probe>.coronal_slice in the config.")
    r0, r1, c0, c1 = max(rows.min() - 10, 0), rows.max() + 10, max(cols.min() - 10, 0), cols.max() + 10
    ann = ann[r0:r1, c0:c1]
    g_img = cut(green, res, centre, u, v, half, order=1)[r0:r1, c0:c1]
    r_img = cut(red, res, centre, u, v, half, order=1)[r0:r1, c0:c1]
    edge = np.zeros(ann.shape, bool)
    edge[:-1, :] |= ann[:-1, :] != ann[1:, :]
    edge[:, :-1] |= ann[:, :-1] != ann[:, 1:]
    hist = np.dstack([norm01(r_img), norm01(g_img), np.zeros_like(r_img, dtype=float)])
    hist[edge] = (0.85, 0.85, 0.85)
    atlas_rgb = np.ones(ann.shape + (3,))
    for sid in np.unique(ann):
        if sid != 0:
            atlas_rgb[ann == sid] = np.array(atlas.structures[sid]["rgb_triplet"]) / 255
    atlas_rgb[edge] = (0.35, 0.35, 0.35)

    wide = probe_inches(T, probe)
    fig = plt.figure(figsize=(17.5 + wide, 8.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[8.2, 8.2, wide], left=0.03, right=0.99,
                          top=0.9, bottom=0.2, wspace=0.12)
    ax_h, ax_a, ax_p = (fig.add_subplot(gs[0, i]) for i in range(3))
    ax_h.imshow(hist, interpolation="nearest")
    ax_h.set_title("histology (red = probe dye, green = background) + atlas boundaries", fontsize=9)
    ax_a.imshow(atlas_rgb, interpolation="nearest")
    ax_a.set_title(f"Allen CCF regions and layers ({cfg.atlas})", fontsize=9)
    for rr, cc, text in label_positions(ann, atlas.structures):
        ax_a.text(cc, rr, text, fontsize=4, ha="center", va="center")

    handles = []
    for s, g, p in zip(shown, lines, pts):
        col = SHANK_COLORS[s % len(SHANK_COLORS)]
        d = p - centre
        pr, pc = (d @ u + half) / PIXEL_UM - r0, (d @ v + half) / PIXEL_UM - c0
        ok, rec = g["signal_ok"].to_numpy(), g["in_recording"].to_numpy()
        for ax in (ax_h, ax_a):
            for run in chosen_runs(g["axial_um"].to_numpy(), rec):
                # black-and-white casing: shows on both images, clashes with no shank colour
                few = np.ptp(g["axial_um"].to_numpy()[run]) < 100      # a few electrodes on their own: a dot
                ax.plot(pc[run], pr[run], color="k", linewidth=4, marker="o" if few else None, markersize=5,
                        path_effects=[pe.Stroke(linewidth=5.5, foreground="w"), pe.Normal()])
            ax.plot(pc, pr, color=col, linewidth=1.0, linestyle=(0, (1, 1.5)))      # all sites in the brain
            ax.plot(np.where(ok, pc, np.nan), np.where(ok, pr, np.nan), color=col, linewidth=1.6)
            ax.plot(pc[-1], pr[-1], "o", color=col, markersize=3)
        handles.append(plt.Line2D([], [], color=col, marker="o", markersize=3, linewidth=1.6, label=f"shank {s}"))
        print(f"    shank {s}: up to {np.abs(d @ n).max():.0f} µm off the section plane")
    handles[0].set_label(handles[0].get_label() + "  (dot = deepest site)")
    if (~P["signal_ok"]).any():
        handles.append(plt.Line2D([], [], color="0.7", linewidth=1.0, linestyle=(0, (1, 1.5)), label="dotted = no neural signal"))
    if P["in_recording"].any():
        handles.append(plt.Line2D([], [], color="k", linewidth=4, label="black casing = chosen for the recordings",
                                  path_effects=[pe.Stroke(linewidth=5.5, foreground="w"), pe.Normal()]))
    ax_h.legend(handles=handles, loc="lower right", fontsize=6, facecolor="0.15", labelcolor="w", framealpha=0.8)
    for ax in (ax_h, ax_a):
        h, w = ann.shape
        fg = "k" if ax is ax_a else "w"
        ax.plot([w * 0.04, w * 0.04 + 1000 / PIXEL_UM], [h * 0.96] * 2, color=fg, linewidth=2)
        ax.text(w * 0.04, h * 0.95, "1 mm", fontsize=6, color=fg)
        ax.set_xlabel(f"← {direction_label(-v)}        {direction_label(v)} →", fontsize=8)
        ax.set_ylabel(f"← {direction_label(u)}        {direction_label(-u)} →", fontsize=8)   # reads bottom to top
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-0.5, w - 0.5)
        ax.set_ylim(h - 0.5, -0.5)

    draw_probe(ax_p, T, probe, cfg.layered_areas, units)
    Tp = T[T["probe"] == probe.name]
    fig.legend(handles=area_handles(Tp), loc="lower left", bbox_to_anchor=(0.03, 0.005), ncol=6, fontsize=7,
               frameon=False, title="Allen areas along the probe; grey = fibre tracts", title_fontsize=8, alignment="left")
    symbol_legend(fig, Tp, units[units["probe"] == probe.name])
    band_colorbar(fig, Tp, [0.56, 0.135, 0.1, 0.012])
    state = "aligned channels" if Tp["aligned"].iloc[0] else "traced track, not aligned"
    one = f", shank {shank}" if shank is not None else ""
    fig.suptitle(f"{cfg.mouse} {probe.name} probe{one} ({state}): section cut along {what}, "
                 f"viewed from {direction_label(-n)}", fontsize=11)   # (AP, DV, ML to the left) is a left-handed frame: the viewer stands at -n
    out = cfg.fig_dir / f"{cfg.mouse}_{probe.name}{f'_shank{shank}' if shank is not None else ''}_section.png"
    fig.savefig(out, dpi=250)
    plt.close(fig)
    print(f"  saved {out}")


def run(cfg, per_shank=False):
    from brainglobe_atlasapi import BrainGlobeAtlas

    T = prepare(cfg, locations.table_for_figures(cfg))
    cfg.fig_dir.mkdir(parents=True, exist_ok=True)
    units = locations.units(cfg)
    green = tifffile.imread(cfg.registered_background())
    red = tifffile.imread(cfg.registered_signal())
    atlas = BrainGlobeAtlas(cfg.atlas, check_latest=False)
    for name, img in (("background", green), ("signal", red)):
        if img.shape != atlas.annotation.shape:
            raise PipelineError(f"The registered {name} image has shape {img.shape} but the atlas {cfg.atlas} is "
                                f"{atlas.annotation.shape}. Is histology.atlas the atlas the brain was registered to?")
    summary_figure(cfg, T, units)
    for probe in cfg.probes.values():
        print(f"  {probe.name}:")
        section_figure(cfg, T, probe, atlas, green, red, units)
        if per_shank and len(probe.tracks) > 1:
            for s in range(len(probe.tracks)):
                section_figure(cfg, T, probe, atlas, green, red, units, shank=s)
