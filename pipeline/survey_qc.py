"""
A look at the probe survey and its spike sorting on their own, BEFORE aligning: is the recording
good enough, and where along each shank is there signal?

Reads the per-recording tables that the survey sorting pipeline leaves next to each Kilosort
folder in ephys.kilosort_dir (read only):
    <ProbeX>_<tag>_powers.csv    LFP band power per depth (delta ... ripple)
    <ProbeX>_<tag>_noise.csv     AP-band noise level per channel (µV)
    <ProbeX>_<tag>_quality.csv   Bombcell label, depth and x of every unit
tag = s<N>bot / s<N>top (shank N-1, bank A / B: the sorting counts shanks from 1, this pipeline
from 0). Depth is µm above the probe tip.

Used by notebooks/survey_qc.ipynb, and by  python -m pipeline survey-qc <config>  which saves
<output>/figures/<mouse>_<probe>_survey_qc.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PipelineError, need_dir, need_file
from .kilosort import unsorted

BANDS = {"delta_power": "tab:blue", "theta_power": "tab:orange", "slow_gamma_power": "tab:green",
         "mid_gamma_power": "tab:red", "fast_gamma_power": "tab:purple", "ripple_power": "tab:brown"}
# Bombcell label of a unit -> colour (also used by figures.py)
LABEL_COLORS = {"good": "#2ca02c", "mua": "#1f77b4", "non_soma": "#ff7f0e", "noise": "#bdbdbd"}
BIN_UM = 100


def load(cfg, probe):
    """Band powers, noise and units of one probe: three tables with 'shank' (0 = first) and 'bank' (A/B),
    and 'failed': the (shank, bank) whose sorting stopped with an error."""
    if not probe.has_ephys:
        raise PipelineError(f"Probe {probe.name} has no ephys (no onix_name in {cfg.path.name}).")
    root = need_dir(cfg.kilosort_dir / probe.onix_name, f"sorting folder of {probe.onix_name} (ephys.kilosort_dir)")
    want = {"powers": ["depth", *BANDS], "noise": ["depth", "noise_levels"], "quality": ["depth", "x", "bombcell_label"]}
    out = {k: [] for k in want}
    failed = []
    n_shanks = len(probe.tracks) or len(list(root.glob(f"{probe.onix_name}_s*bot_quality.csv")))   # no histology: as many as sorted
    if not n_shanks:
        raise PipelineError(f"No {probe.onix_name}_s<N>bot_quality.csv tables in\n  {root}")
    for shank in range(n_shanks):
        lower = {}                                           # highest depth in each table of the lower bank
        for bank, half in (("A", "bot"), ("B", "top")):
            if unsorted(root, probe.onix_name, f"s{shank + 1}{half}") == "failed":
                failed.append((shank, bank))
                print(f"  WARNING: {probe.onix_name}_s{shank + 1}{half}: the sorting FAILED (the sorter stopped with an error), "
                      f"so shank {shank} bank {bank} has no units here until it is sorted again.")
            for kind, cols in want.items():
                f = need_file(root / f"{probe.onix_name}_s{shank + 1}{half}_{kind}.csv", f"survey {kind} table",
                              "These tables are written by the survey sorting pipeline, next to the Kilosort folders.")
                df = pd.read_csv(f, index_col=0)
                missing = [c for c in cols if c not in df.columns]
                if missing:
                    raise PipelineError(f"{f} has no column(s) {missing}; it has {list(df.columns)}.")
                if bank == "A":
                    lower[kind] = df["depth"].max()
                elif kind != "quality" and len(df) and df["depth"].min() <= lower[kind]:      # seen where a sorting failed
                    print(f"  WARNING: {f.name} is left out: it holds depths of the lower bank "
                          f"({df['depth'].min():g}-{df['depth'].max():g} µm), not of the upper one.")
                    continue
                out[kind].append(df[cols].assign(shank=shank, bank=bank))
    return {**{k: pd.concat(v, ignore_index=True) for k, v in out.items()}, "failed": failed}


def unit_counts(data):
    """Units per shank, bank and Bombcell label."""
    q = data["quality"]
    return q.groupby(["shank", "bank", "bombcell_label"]).size().unstack(fill_value=0)


def plot_probe(cfg, probe, data):
    """One row of panels per probe; for each shank: LFP bands, AP noise, unit positions, unit count."""
    n = int(data["powers"]["shank"].max()) + 1
    notes = probe.shank_notes + [""] * n
    fig, axes = plt.subplots(1, 4 * n, figsize=(5.6 * n, 9), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.5, 1, 1, 1] * n, wspace=0.12))
    labels = [l for l in LABEL_COLORS if l in set(data["quality"]["bombcell_label"])]
    labels += sorted(set(data["quality"]["bombcell_label"]) - set(labels))
    top = max(data["powers"]["depth"].max(), data["noise"]["depth"].max())
    edges = np.arange(0, top + BIN_UM, BIN_UM)
    for s in range(n):
        ax_lfp, ax_noise, ax_units, ax_count = axes[4 * s:4 * (s + 1)]
        P, N, Q = (data[k][data[k]["shank"] == s] for k in ("powers", "noise", "quality"))
        for bank in "AB":                                    # the two banks are separate recordings: no line across
            p = P[P["bank"] == bank].sort_values("depth")
            for band, color in BANDS.items():
                ax_lfp.plot(p[band], p["depth"], color=color, lw=1,
                            label=band.replace("_power", "").replace("_", " ") if bank == "A" else None)
            nz = N[N["bank"] == bank].groupby("depth")["noise_levels"].mean()
            ax_noise.plot(nz.values, nz.index, color="k", lw=1)
        ax_lfp.set_xscale("log")
        bottom = np.zeros(len(edges) - 1)
        for label in labels:
            q = Q[Q["bombcell_label"] == label]
            color = LABEL_COLORS.get(label, "tab:pink")
            ax_units.scatter(q["x"], q["depth"], s=10, color=color, alpha=0.7, lw=0, label=f"{label} ({len(q)})")
            count = np.histogram(q["depth"], edges)[0]
            ax_count.barh(edges[:-1], count, height=BIN_UM, left=bottom, align="edge", color=color, lw=0)
            bottom += count
        for bank in [b for sh, b in data["failed"] if sh == s]:    # empty because the sorter crashed, not for lack of neurons
            ax_units.text(0.5, P.loc[P["bank"] == bank, "depth"].mean(), "sorting\nFAILED", ha="center", va="center",
                          transform=ax_units.get_yaxis_transform(), fontsize=8, color="crimson")
        if len(Q):                                           # a few mislocated units would stretch the axis
            ax_units.set_xlim(Q["x"].median() - 110, Q["x"].median() + 110)
        split = (P.loc[P["bank"] == "A", "depth"].max() + P.loc[P["bank"] == "B", "depth"].min()) / 2
        for ax, title, xlabel in ((ax_lfp, "LFP band power", "power (log)"), (ax_noise, "AP noise", "µV"),
                                  (ax_units, "units (Bombcell)", "x (µm)"), (ax_count, "unit count", f"per {BIN_UM} µm")):
            ax.axhline(split, color="0.4", ls=":", lw=0.8)   # bank A below, bank B above
            ax.set_title(title, fontsize=9)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(axis="y", lw=0.3, alpha=0.6)
        ax_units.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=False)
        note = f" ({notes[s]})" if notes[s] else ""
        fig.text(ax_lfp.get_position().x0, 0.93, f"shank {s}{note}", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False)
    axes[0].set_ylabel("Distance from probe tip (µm)")
    axes[0].set_ylim(0, top + BIN_UM)
    fig.suptitle(f"{cfg.mouse} {probe.name} ({probe.onix_name}): probe survey before alignment.  "
                 "Dotted line = bank change (two separate recordings)", fontsize=12, y=0.985)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.13)
    return fig


def run(cfg):
    if not cfg.ephys_probes:
        raise PipelineError(f"{cfg.path.name} has no probe with ephys, so there is no survey to look at.")
    if cfg.kilosort_dir is None:
        raise PipelineError(f"{cfg.path.name} has no ephys.kilosort_dir, and survey-qc draws the tables of the survey "
                            "sorting. Without a sorting, go on with gui-inputs: the alignment GUI shows the LFP and "
                            "AP noise of the survey.")
    cfg.fig_dir.mkdir(parents=True, exist_ok=True)
    for probe in cfg.ephys_probes.values():
        data = load(cfg, probe)
        print(f"\n{probe.name} ({probe.onix_name}): units per shank / bank / Bombcell label")
        print(unit_counts(data).to_string())
        out = cfg.fig_dir / f"{cfg.mouse}_{probe.name}_survey_qc.png"
        fig = plot_probe(cfg, probe, data)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"  saved {out}")
