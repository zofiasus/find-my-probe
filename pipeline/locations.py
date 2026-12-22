"""
Where every recording channel sits in the Allen atlas, after the ephys alignment.

channel_table(): one row per channel of every probe with ephys, written to
    <output>/<mouse>_channel_locations.csv  and  .pqt
It applies the reference lines saved in the alignment GUI with the GUI's own code
(EphysAlignment), so the result is what the GUI's Upload writes, for all shanks in one file.

Columns
    mouse, probe, bank (A = lower, B = upper recording)
    shank                           1 = first track of the config, counted as the alignment GUI and the survey
                                    sorting count. The FIGURES and the messages count from 0: shank 1 here
                                    is "shank 0" there. (Other tools read this column as 1 ... 4: do not
                                    change it without telling the people who use the table.)
    channel                         index in the ALF files (recording index * 384 + device channel)
    lateral_um, axial_um            site position on the probe (axial = µm above the tip)
    ccf_ap_um, ccf_dv_um, ccf_ml_um Allen CCF coordinates (µm; as brainglobe / brainrender / napari)
    hemisphere                      left / right, as brainglobe names the sides (and as the figures do)
    bregma_ml_um, bregma_ap_um, bregma_dv_um   same point relative to bregma, as the IBL atlas library and
                                    the alignment GUI give it. NOTE: that library names the sides the other
                                    way round: bregma_ml_um is POSITIVE in the hemisphere called left here.
    region_id, acronym, name        Allen region at that point (with cortical layer)
    area, area_name                 same without layers / small subdivisions (Beryl mapping)
    division                        coarse division (Cosmos mapping: Isocortex, HPF, TH, CNU ...)
    area_color, acronym_color       Allen atlas colour (hex)
    in_atlas_brain                  False where the point is outside the atlas brain
    signal_ok                       False above probes.<probe>.no_signal_above_um (no neural signal there)
    spike_rate_hz                   Kilosort spikes/s (non-noise clusters) with their peak on this channel
    alignment, n_lines              per shank: where its reference lines came from (uploaded = the GUI's Upload,
                                    in_progress = Shift+S) and how many there are. 0 lines = NOT aligned: the
                                    channels are placed from the trace alone (deepest traced point = probe tip)
    in_recording                    True for the electrodes chosen in probes.<probe>.recording_config
                                    (all False when the config gives none)
    delta_power ... ripple_power    LFP power of the survey in each band (µV²; bands in survey.BANDS)
    lfp_rms_uV, ap_rms_uV           LFP (< 300 Hz) and AP-band (300-6000 Hz, after common reference) rms of the survey

Shank numbering: the code, the figures and the messages count shanks from 0. What other tools read
or write counts from 1 and stays that way: the `shank` column of the two tables, the alignment GUI's
files (xyz_picks_shank1.json = shank 0) and the survey sorting (ProbeA_s1bot = shank 0).

track_table(): the same position / region columns for probes WITHOUT ephys, one row per point of
the traced spline, written to <output>/<mouse>_track_locations.csv.
"""

import json

import numpy as np
import pandas as pd
from iblatlas.atlas import AllenAtlas

from . import kilosort, survey, tracks
from .config import PipelineError, gui_file, need_file
from .survey import N_CHAN

SHANK_PITCH_UM = 250     # Neuropixels 2.0 multi-shank
MIDLINE_ML_UM = 5700     # Allen CCF; larger ML = the mouse's left in brainglobe's naming ('asr')


def _hex(rgb):
    return ["#%02x%02x%02x" % tuple(c) for c in rgb]


def _where(ba, xyz):
    """Position and region columns for points xyz (m, ML/AP/DV from bregma)."""
    br = ba.regions
    ids, beryl, cosmos = ba.get_labels(xyz), ba.get_labels(xyz, mapping="Beryl"), ba.get_labels(xyz, mapping="Cosmos")
    # Sites above the end of the track are put on the top face of the atlas volume (IBL code); rounding can
    # leave them a hair outside it, which xyz2ccf refuses unless told to clip.
    # shortcut: those sites all get that one position, extend the track straight if their positions are ever needed
    ccf = ba.xyz2ccf(xyz, ccf_order="apdvml", mode="clip")
    return {
        "ccf_ap_um": ccf[:, 0], "ccf_dv_um": ccf[:, 1], "ccf_ml_um": ccf[:, 2],
        "hemisphere": np.where(ccf[:, 2] > MIDLINE_ML_UM, "left", "right"),
        "bregma_ml_um": xyz[:, 0] * 1e6, "bregma_ap_um": xyz[:, 1] * 1e6, "bregma_dv_um": xyz[:, 2] * 1e6,
        "region_id": ids, "acronym": br.get(ids)["acronym"], "name": br.get(ids)["name"],
        "area": br.get(beryl)["acronym"], "area_name": br.get(beryl)["name"],
        "division": br.get(cosmos)["acronym"],
        "area_color": _hex(br.get(beryl)["rgb"]), "acronym_color": _hex(br.get(ids)["rgb"]),
        "in_atlas_brain": ids != 0,
    }


def saved_lines(folder, shank, n_shanks):
    """Reference lines of one shank (0 = first) as saved by the GUI: the uploaded alignment
    (prev_alignments) or the in-progress one (Shift+S), whichever file is newer."""
    gui = shank + 1                                          # the GUI numbers its files from 1
    files = [f for f in (folder / gui_file("prev_alignments", shank, n_shanks), folder / gui_file("alignment_progress", shank, n_shanks))
             if f.is_file()]
    if not files:
        raise PipelineError(f"No saved alignment for shank {shank} (called shank {gui} in the GUI) in\n  {folder}\n"
                            "  Align this shank in the GUI and save (Shift+S) or upload it first.")
    f = max(files, key=lambda p: p.stat().st_mtime)
    d = json.loads(f.read_text())
    if f.name.startswith("prev_alignments"):
        feature, track = d[sorted(d)[-1]][:2]
    else:
        feature, track = d["feature"], d["track"]
    return np.array(feature), np.array(track), f.name


def _shank_of(lc):
    """Shank index (0 = first) of every site, from its lateral position."""
    return np.floor((lc[:, 0] - lc[:, 0].min() + 16) / SHANK_PITCH_UM).astype(int)


def units(cfg):
    """Units of the survey sorting, without those Bombcell labelled noise, for the drawings: probe, shank,
    axial_um (unit depth, µm above the tip), column (0 / 1 = left / right site column of the peak channel),
    label (Bombcell: good, mua, non_soma), firing_rate_hz and amp_uV (median peak-to-peak spike amplitude)."""
    rows = []
    for probe in cfg.ephys_probes.values():
        ss = cfg.probe_dir(probe.name) / "spike_sorting"
        hint = f"Run:  python -m pipeline gui-inputs {cfg.path}"
        lc = np.load(need_file(ss / "channels.localCoordinates.npy", "channel positions", hint))
        m = pd.read_csv(need_file(ss / "clusters.metrics.csv", "unit labels", hint))
        keep = m["bombcell"].to_numpy() != "noise"
        peak = np.load(ss / "clusters.channels.npy")[keep]
        shank = _shank_of(lc)[peak]
        rows.append(pd.DataFrame({
            "probe": probe.name, "shank": shank, "axial_um": np.load(ss / "clusters.depths.npy")[keep],
            "column": (lc[peak, 0] - lc[:, 0].min() - shank * SHANK_PITCH_UM > 16).astype(int),
            "label": m["bombcell"].to_numpy()[keep], "firing_rate_hz": m["firing_rate"].to_numpy()[keep],
            "amp_uV": np.load(ss / "clusters.amps.npy")[keep] * 1e6}))
    cols = ["probe", "shank", "axial_um", "column", "label", "firing_rate_hz", "amp_uV"]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)


def in_recording(probe, lateral_um, axial_um):
    """Which sites (by position on the probe) are the electrodes chosen in the probe's recording config."""
    if probe.recording_config is None:
        return np.zeros(len(axial_um), bool)
    f = need_file(probe.recording_config, f"recording config of {probe.name} (probes.{probe.name}.recording_config)")
    try:
        p = json.loads(f.read_text())["probes"][0]
        chosen = np.asarray(p["contact_positions"], float)[np.asarray(p["device_channel_indices"]) >= 0]
    except (ValueError, KeyError, IndexError, TypeError):
        raise PipelineError(f"{f} is not a probeinterface json with contact_positions and "
                            "device_channel_indices.") from None
    sites = set(zip(np.round(lateral_um, 1), np.round(axial_um, 1)))
    lost = [tuple(xy) for xy in chosen.round(1) if tuple(xy) not in sites]
    if len(chosen) == 0 or lost:
        raise PipelineError(f"{f.name}: {len(lost)} of its {len(chosen)} chosen electrodes are not sites of the "
                            f"surveyed probe {probe.name} (e.g. {lost[:3]}). Is it the config of this probe?")
    chosen = set(map(tuple, chosen.round(1)))
    return np.array([xy in chosen for xy in zip(np.round(lateral_um, 1), np.round(axial_um, 1))])


def channel_table(cfg):
    from ibl_alignment_gui.core.ephys_alignment import EphysAlignment   # imported here: slow to load

    if not cfg.ephys_probes:
        raise PipelineError(f"{cfg.path.name} has no probe with ephys, so there are no channels to locate.")
    ba = AllenAtlas(cfg.atlas_res_um)
    rows = []
    for probe in cfg.ephys_probes.values():
        d = cfg.probe_dir(probe.name)
        ss = d / "spike_sorting"
        hint = f"Run:  python -m pipeline gui-inputs {cfg.path}"
        lc = np.load(need_file(ss / "channels.localCoordinates.npy", "channel positions", hint))
        kilosort.made_from_config(cfg, probe)                # the config may have changed since gui-inputs ran
        survey.made_from_config(cfg, probe)
        raw = np.load(need_file(ss / "channels.rawInd.npy", "channel indices", hint)).ravel().astype(int)
        if not np.array_equal(raw, np.arange(len(lc))):
            raise PipelineError(f"{ss / 'channels.rawInd.npy'} is not 0..N-1; re-run gui-inputs with --force.")
        peak_chan = np.load(ss / "clusters.channels.npy")
        not_noise = pd.read_csv(ss / "clusters.metrics.csv")["bombcell"].to_numpy() != "noise"
        sc, st = np.load(ss / "spikes.clusters.npy"), np.load(ss / "spikes.times.npy")
        spike_chan, keep = peak_chan[sc], not_noise[sc]
        counts = np.bincount(spike_chan[keep], minlength=len(lc))
        rate = np.zeros(len(lc))
        for k in range(len(lc) // N_CHAN):                    # the recordings are separate in time
            in_rec = keep & (spike_chan // N_CHAN == k)
            if in_rec.sum() > 1:
                rate[k * N_CHAN:(k + 1) * N_CHAN] = counts[k * N_CHAN:(k + 1) * N_CHAN] / np.ptp(st[in_rec])

        shank_of = _shank_of(lc)
        if len(np.unique(shank_of)) != len(probe.tracks):
            raise PipelineError(f"Probe {probe.name}: the recording has {len(np.unique(shank_of))} shanks but the "
                                f"config lists {len(probe.tracks)} tracks.")
        measures = survey.channel_measures(cfg, probe)
        if len(measures) != len(lc):
            raise PipelineError(f"{d / 'processed_ephys'} has {len(measures)} channels but spike_sorting has {len(lc)}; "
                                f"re-run gui-inputs with --force.")
        for shank in range(len(probe.tracks)):
            sel = np.where(shank_of == shank)[0]
            picks = json.loads(need_file(d / "picks" / gui_file("xyz_picks", shank, len(probe.tracks)), "track picks", hint).read_text())
            feature, track, src = saved_lines(d / "gui_output", shank, len(probe.tracks))
            ea = EphysAlignment(np.array(picks["xyz_picks"]) / 1e6, lc[sel, 1],
                                track_prev=track, feature_prev=feature, brain_atlas=ba)
            xyz = ea.get_channel_locations(feature, track)            # m, ML/AP/DV from bregma
            limit = probe.no_signal_above_um[shank] if probe.no_signal_above_um else np.inf
            df = pd.DataFrame({
                "mouse": cfg.mouse, "probe": probe.name, "shank": shank + 1,     # tables count from 1 (module docstring)
                "bank": np.where((raw[sel] // N_CHAN) % 2 == 0, "A", "B"),
                "channel": raw[sel], "lateral_um": lc[sel, 0], "axial_um": lc[sel, 1],
                **_where(ba, xyz),
                "signal_ok": lc[sel, 1] <= limit,
                "alignment": "uploaded" if src.startswith("prev_alignments") else "in_progress",
                "n_lines": len(feature) - 2,
                "spike_rate_hz": rate[sel].round(3),
                **{c: [float(f"{v:.4g}") for v in measures[c].to_numpy()[sel]] for c in measures},
            }).sort_values("axial_um", ascending=False)
            rows.append(df)
            print(f"  {probe.name} shank {shank}: {len(feature) - 2} line(s) from {src}; {df['area'].nunique()} areas; "
                  f"deepest channel in {df['acronym'].iloc[-1]}, top channel in {df['acronym'].iloc[0]}")
            if len(feature) == 2:
                print(f"  WARNING: {probe.name} shank {shank} was saved without a reference line, so it is NOT aligned: "
                      f"its channels are placed from the trace alone (n_lines = 0 for shank {shank + 1} in the table, marked in the figures).")

    out = pd.concat(rows, ignore_index=True)
    for probe in cfg.ephys_probes.values():
        m = out["probe"] == probe.name
        out.loc[m, "in_recording"] = in_recording(probe, out.loc[m, "lateral_um"], out.loc[m, "axial_um"])
    out["in_recording"] = out["in_recording"].astype(bool)
    if out[["probe", "channel"]].duplicated().any():
        raise PipelineError("Internal check failed: a channel appears twice in the channel table.")
    out = out.round({c: 1 for c in out.columns if c.endswith("_um")})
    cfg.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(cfg.channel_table, index=False)
    out.to_parquet(cfg.channel_table.with_suffix(".pqt"), index=False)
    print(f"wrote {cfg.channel_table} and .pqt  ({len(out)} channels)")
    print(out.groupby(["probe", "division"]).size().unstack(fill_value=0).to_string())
    return out


def track_table(cfg):
    """Regions along the traced tracks of the probes without ephys (no alignment possible)."""
    probes = [p for p in cfg.probes.values() if not p.has_ephys]
    tracks.check(cfg, verbose=False)
    ba = AllenAtlas(cfg.atlas_res_um)
    rows = []
    for probe in probes:
        for i, name in enumerate(probe.tracks):
            spline = tracks.spline_um(cfg, name)
            along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(spline, axis=0), axis=1))]
            rows.append(pd.DataFrame({
                "mouse": cfg.mouse, "probe": probe.name, "shank": i + 1, "track": name,
                "lateral_um": 0.0, "axial_um": along[-1] - along,       # µm above the tip = the end of the trace (no IBL 200 µm offset)
                **_where(ba, ba.ccf2xyz(spline, ccf_order="apdvml")),
            }))
    out = pd.concat(rows, ignore_index=True).round({c: 1 for c in rows[0].columns if c.endswith("_um")})
    cfg.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(cfg.track_table, index=False)
    print(f"wrote {cfg.track_table}  ({len(out)} track points)")
    return out


def table_for_figures(cfg):
    """Aligned channels for probes with ephys + traced points for probes without."""
    parts = []
    if cfg.ephys_probes:
        # made again every time (seconds): the figures can never show an older alignment or config
        parts.append(channel_table(cfg).assign(aligned=True))
    if len(cfg.ephys_probes) < len(cfg.probes):
        parts.append(track_table(cfg).assign(aligned=False, signal_ok=True, in_recording=False))
    T = pd.concat(parts, ignore_index=True)
    return T.assign(shank=T["shank"] - 1)                    # the figures count shanks from 0
