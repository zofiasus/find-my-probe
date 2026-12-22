"""
Kilosort 4 sortings of a probe survey (one per shank and bank) -> ONE set of ALF spike-sorting
files per probe for the IBL alignment GUI.

Without ephys.kilosort_dir (a survey that is not sorted yet) the same files are written with no
spikes and no clusters: the GUI then shows the LFP and AP noise only.

Expected in ephys.kilosort_dir (read only):
    <ProbeX>/<ProbeX>_s<N><bot|top>_kilosort/sorter_output/    Kilosort 4 output
    <ProbeX>/<ProbeX>_s<N><bot|top>_analyzer/                  SpikeInterface analyzer of that sorting
    s1..sN = shank 0..N-1; bot = bank A, top = bank B.

Channel numbering is shared with survey.py: rawInd = recording index * 384 + device channel.
Spike times are seconds within each recording. Amplitudes and waveforms are in volts, from the
analyzer (average waveforms measured on the raw data; spike amplitude = cluster peak-to-peak x the
spike's Kilosort amplitude / cluster median). metrics 'label' = 1 for Bombcell "good" (the GUI's
"IBL good" filter), 'ks2_label' = Kilosort's label.
"""

import json

import numpy as np
import pandas as pd

from .config import PipelineError, check_made_from, need_dir, need_file
from .survey import FS, N_CHAN, channel_map, recordings

DONE = "conversion_provenance.json"


def _load(path, what, **kw):
    return np.load(need_file(path, what), **kw)


def unsorted(root, onix_name, tag):
    """Why a recording has no units to convert (no spikes written and an empty units table): 'failed' when
    the sorter stopped with an error, 'no units' when it ran and found nothing. None when there is a sorting."""
    ks = root / f"{onix_name}_{tag}_kilosort"
    quality = root / f"{onix_name}_{tag}_quality.csv"
    if (ks / "sorter_output" / "spike_times.npy").is_file() or not (quality.is_file() and pd.read_csv(quality).empty):
        return None
    log = ks / "spikeinterface_log.json"                     # written by SpikeInterface for every sorter run
    return "failed" if log.is_file() and json.loads(log.read_text()).get("error") else "no units"


def _sorting_arrived(cfg, probe):
    """The files were made while the survey was not sorted, and the config names a sorting now."""
    marker = cfg.probe_dir(probe.name) / "spike_sorting" / DONE
    return bool(cfg.kilosort_dir) and marker.is_file() and json.loads(marker.read_text()).get("kilosort_dir") == "None"


def made_from_config(cfg, probe):
    if _sorting_arrived(cfg, probe):
        raise PipelineError(f"{probe.name} was prepared without a spike sorting, and the config names one now. Run\n"
                            f"  python -m pipeline gui-inputs {cfg.path}\n  to add the units. The saved alignment "
                            "stays as it is: it was made on the same recordings.")
    check_made_from(cfg.probe_dir(probe.name) / "spike_sorting" / DONE, onix_name=probe.onix_name, kilosort_dir=cfg.kilosort_dir)


def convert(cfg, probe, force=False):
    """Write <alignment>/<probe>/spike_sorting/."""
    out = cfg.probe_dir(probe.name) / "spike_sorting"
    if (out / DONE).is_file() and not _sorting_arrived(cfg, probe):
        made_from_config(cfg, probe)
        if not force:
            print(f"  {probe.name}: spike_sorting exists, skipped (--force to redo)")
            return
    recs = recordings(cfg)
    if cfg.kilosort_dir is None:      # survey not sorted: the GUI still needs the site positions, and shows no units
        root, empty = None, {r["tag"]: "not sorted" for r in recs}
        print(f"  {probe.name} ({probe.onix_name}): no ephys.kilosort_dir in the config, so there are no units: the "
              "alignment GUI will show the LFP and AP noise of the survey only", flush=True)
    else:
        root = need_dir(cfg.kilosort_dir / probe.onix_name, f"Kilosort folder of {probe.onix_name} (ephys.kilosort_dir)")
        empty = {r["tag"]: why for r in recs if (why := unsorted(root, probe.onix_name, r["tag"]))}
    missing = [f"{probe.onix_name}_{r['tag']}_{kind}" for r in recs for kind in ("kilosort", "analyzer")
               if r["tag"] not in empty and not (root / f"{probe.onix_name}_{r['tag']}_{kind}").is_dir()]
    if missing:
        raise PipelineError(f"Sortings missing in\n  {root}\n  " + "\n  ".join(missing))

    spikes = {k: [] for k in ("times", "clusters", "amps", "depths")}
    clu = {k: [] for k in ("channels", "depths", "amps", "ptt", "wf", "ks2", "bombcell", "id_src", "rec", "rate")}
    chan_pos = np.zeros((len(recs) * N_CHAN, 2))
    n_clu, prov = 0, []
    for k, r in enumerate(recs):
        tag = r["tag"]
        chan_pos[k * N_CHAN:(k + 1) * N_CHAN] = channel_map(r["map"])        # also for channels Kilosort left out
        if tag in empty:
            prov.append(dict(sorting=tag, raw_channel_map=r["map"].name, n_spikes=0, note=f"sorting: {empty[tag]}"))
            if empty[tag] == "failed":                       # not the same as a recording without neurons
                print(f"  WARNING: {probe.name} ({probe.onix_name}) {tag}: the sorting FAILED (the sorter stopped with an "
                      f"error, see {root / f'{probe.onix_name}_{tag}_kilosort' / 'spikeinterface_log.json'}).\n"
                      "  This recording has no units here until it is sorted again.", flush=True)
            elif root is not None:
                print(f"  {probe.name} ({probe.onix_name}) {tag}: the sorting found no units", flush=True)
            continue
        ks = root / f"{probe.onix_name}_{tag}_kilosort" / "sorter_output"
        an = root / f"{probe.onix_name}_{tag}_analyzer"
        cmap = _load(ks / "channel_map.npy", "Kilosort channel map").ravel()
        cpos = _load(ks / "channel_positions.npy", "Kilosort channel positions")
        # sorting channel i is raw device channel cmap[i] of recording k
        if not np.allclose(channel_map(r["map"])[cmap], cpos):
            raise PipelineError(f"{probe.onix_name} {tag}: the Kilosort channel positions do not match the raw "
                                f"recording {r['map'].name}. Is ephys.kilosort_dir the sorting of ephys.survey_dir?")

        st = _load(ks / "spike_times.npy", "spike times").ravel()
        sc = _load(ks / "spike_clusters.npy", "spike clusters").ravel()
        amp = _load(ks / "amplitudes.npy", "spike amplitudes").ravel()
        spos = _load(ks / "spike_positions.npy", "spike positions")
        labels = pd.read_csv(need_file(ks / "cluster_KSLabel.tsv", "Kilosort labels"), sep="\t").set_index("cluster_id")["KSLabel"]
        ids = np.unique(sc)

        if not np.array_equal(_load(an / "sorting" / "properties" / "original_cluster_id.npy", "analyzer unit ids"), ids):
            raise PipelineError(f"{probe.onix_name} {tag}: the analyzer units are not the Kilosort clusters.")
        avg_uv = _load(an / "extensions" / "templates" / "average.npy", "analyzer average waveforms")   # (units, samples, 384) µV
        if avg_uv.shape[0] != len(ids) or avg_uv.shape[2] != N_CHAN:
            raise PipelineError(f"{probe.onix_name} {tag}: the analyzer waveforms have shape {avg_uv.shape}; expected "
                                f"({len(ids)} units, samples, {N_CHAN} channels in device order).")
        main = np.array([int(str(c).replace("AmplifierData", "")) for c in
                         _load(an / "sorting" / "properties" / "main_channel_id.npy", "analyzer main channels", allow_pickle=True)])
        bombcell = _load(an / "sorting" / "properties" / "bombcell.npy", "Bombcell labels", allow_pickle=True).astype(str)

        wf = avg_uv[np.arange(len(ids)), :, main] * 1e-6                     # (clusters, samples) V
        ptp = wf.max(1) - wf.min(1)
        ci = np.searchsorted(ids, sc)                                        # cluster index of each spike
        med = np.array([np.median(amp[sc == c]) for c in ids])
        spike_amp = ptp[ci] * amp / med[ci]
        duration = float(st.max() / FS)

        spikes["times"].append(st / FS)
        spikes["clusters"].append(n_clu + ci)
        spikes["amps"].append(spike_amp)
        spikes["depths"].append(spos[:, 1])
        clu["channels"].append(k * N_CHAN + main)
        clu["depths"].append(np.array([np.median(spos[sc == c, 1]) for c in ids]))
        clu["amps"].append(np.array([np.median(spike_amp[sc == c]) for c in ids]))
        clu["ptt"].append(np.array([w[t:].argmax() / FS * 1e3 for w, t in zip(wf, wf.argmin(1))]))
        clu["wf"].append(wf)
        clu["ks2"].append(labels.reindex(ids).fillna("mua").to_numpy())
        clu["bombcell"].append(bombcell)
        clu["id_src"].append(ids)
        clu["rec"].append(np.full(len(ids), tag))
        clu["rate"].append(np.bincount(ci, minlength=len(ids)) / duration)
        prov.append(dict(sorting=tag, folder=str(ks), raw_channel_map=r["map"].name,
                         channels=f"{k * N_CHAN}-{k * N_CHAN + N_CHAN - 1}",
                         clusters=f"{n_clu}-{n_clu + len(ids) - 1}", n_spikes=int(st.size), duration_s=duration))
        n_clu += len(ids)
        print(f"  {probe.name} ({probe.onix_name}) {tag}: {len(ids)} clusters, {st.size} spikes", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    cat = lambda arrs, empty=(0,): np.concatenate(arrs) if arrs else np.zeros(empty)    # no recording with units: empty files
    order = np.argsort(cat(spikes["times"]), kind="stable")
    for key, arr in spikes.items():
        np.save(out / f"spikes.{key}.npy", cat(arr)[order].astype(np.int64 if key == "clusters" else np.float64))
    np.save(out / "clusters.channels.npy", cat(clu["channels"]).astype(np.int64))
    np.save(out / "clusters.depths.npy", cat(clu["depths"]))
    np.save(out / "clusters.amps.npy", cat(clu["amps"]))
    np.save(out / "clusters.peakToTrough.npy", cat(clu["ptt"]))
    np.save(out / "clusters.waveforms.npy", cat(clu["wf"], (0, 1))[:, :, None].astype(np.float32))
    bombcell = cat(clu["bombcell"]).astype(str)
    pd.DataFrame({
        "cluster_id": np.arange(n_clu),
        "ks2_label": cat(clu["ks2"]),
        "label": (bombcell == "good").astype(float),
        "bombcell": bombcell,
        "firing_rate": cat(clu["rate"]),
        "sorting": cat(clu["rec"]),
        "ks_cluster_id": cat(clu["id_src"]),
    }).to_csv(out / "clusters.metrics.csv", index=False)
    np.save(out / "channels.localCoordinates.npy", chan_pos)
    np.save(out / "channels.rawInd.npy", np.arange(len(chan_pos)))
    (out / DONE).write_text(json.dumps(dict(
        mouse=cfg.mouse, probe=probe.name, onix_name=probe.onix_name, kilosort_dir=str(cfg.kilosort_dir),
        fs=FS, sortings=prov, n_clusters=int(n_clu), n_bombcell_good=int((bombcell == "good").sum()),
        n_spikes=int(order.size)), indent=2))
    print(f"  {probe.name}: {n_clu} clusters ({(bombcell == 'good').sum()} Bombcell good), {order.size} spikes -> {out}")
