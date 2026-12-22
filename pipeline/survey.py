"""
ONIX NeuropixelsV2 probe survey (recorded with Bonsai) -> the AP noise and LFP spectra that the IBL
alignment GUI shows next to the spike sorting.

Two ways the surveys were saved are read (one folder per recording in both):
    arrow  <recording>/NeuropixelsV2/NN_Shank-S_Bank-B.json + NeuropixelsV2_<ProbeX>_0.arrow
    bin    NN_Shank-S_Bank-B.json next to the recording folders (the k-th map belongs to the k-th
           folder) + <recording>/NeuropixelsV2/NeuropixelsV2_<ProbeX>_AmplifierData_0.bin
           (uint16, 384 channels per sample; the early surveys)

A probe survey records every shank and bank of a probe in turn (shank 0 bank A, shank 0 bank B,
... ), one recording of a few minutes each, 384 channels. Here the recordings of one probe are
stacked into ONE virtual probe:
    channel index (rawInd) = recording index * 384 + device channel
The Kilosort conversion (kilosort.py) uses the same numbering.

Each recording is sampled (N_BLOCKS blocks spread through it) to keep the read from the network
share short. Nothing is written to the raw data folder.
"""

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.ipc as ipc
from scipy import signal

from .config import PipelineError, check_made_from, need_dir, need_file

N_CHAN = 384             # channels per recording
FS = 30000.0             # NP2 nominal sampling rate (the ONIX clock gives ~30070 Hz; 0.2 %, ignored)
UV_PER_BIT = 3.05176     # 12-bit ADC: µV = 3.05176 * (raw - 2048)   (bonsai-onix1 docs)
N_BLOCKS = 10            # blocks read per recording
BLOCK_BATCHES = 3        # seconds per block
EDGE_S = 0.5             # seconds dropped at each block edge (filter transients)
AP_BAND = (300.0, 6000.0)
LF_CUTOFF = 300.0
LF_FS = 2500.0
DONE = "survey_provenance.json"
# LFP bands (Hz, lower edge included, upper not). Mains (50 Hz and its multiples, +-2 Hz) is left out of every band.
BANDS = {"delta_power": (1, 4), "theta_power": (6, 12), "slow_gamma_power": (30, 50),
         "mid_gamma_power": (50, 90), "fast_gamma_power": (90, 150), "ripple_power": (150, 250)}


def recordings(cfg):
    """The recordings of the survey in order: folder, channel-map file, shank, bank and the
    Kilosort tag (s1bot = shank 0 bank A, s1top = shank 0 bank B, ...)."""
    root = need_dir(cfg.survey_dir, "probe survey folder (ephys.survey_dir)")
    out = []
    folders = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not folders:
        raise PipelineError(f"No recording folders in {root}")
    top_maps = sorted(root.glob("[!.]*_Shank-*_Bank-*.json"))      # [!.]: not the hidden '._name' files macOS leaves on shares
    if top_maps and len(top_maps) != len(folders):
        raise PipelineError(f"{root} has {len(top_maps)} channel maps (NN_Shank-S_Bank-B.json) but "
                            f"{len(folders)} recording folders; one map per recording is needed.")
    for k, rec in enumerate(folders):
        maps = [top_maps[k]] if top_maps else sorted((rec / "NeuropixelsV2").glob("[!.]*_Shank-*_Bank-*.json"))
        if len(maps) != 1:
            raise PipelineError(
                f"Expected one channel map (NN_Shank-S_Bank-B.json) in\n  {rec / 'NeuropixelsV2'}\n"
                f"  found {len(maps)}. This reader handles surveys saved as one folder per recording, with "
                "the channel maps either inside each NeuropixelsV2 folder or all next to the recording folders.")
        m = re.search(r"Shank-(\d+)_Bank-([AB])", maps[0].name)
        shank, bank = int(m.group(1)), m.group(2)
        out.append(dict(folder=rec, map=maps[0], shank=shank, bank=bank, layout="bin" if top_maps else "arrow",
                        tag=f"s{shank + 1}{'bot' if bank == 'A' else 'top'}"))
    expected = [(s, b) for s in range(len(out) // 2) for b in "AB"]
    if [(r["shank"], r["bank"]) for r in out] != expected:
        raise PipelineError(
            f"The survey recordings in {root} are not shank 0 bank A, shank 0 bank B, shank 1 bank A, ...:\n  "
            + ", ".join(r["map"].stem for r in out))
    return out


def channel_map(map_file):
    """Site position (x, y µm) of each of the 384 device channels, from the probeinterface json."""
    p = json.loads(Path(map_file).read_text())["probes"][0]
    dci = np.asarray(p["device_channel_indices"])
    pos = np.asarray(p["contact_positions"], float)
    order = np.argsort(dci)[np.sort(dci) >= 0]          # contact of device channel 0..383
    if len(order) != N_CHAN or not np.array_equal(dci[order], np.arange(N_CHAN)):
        raise PipelineError(f"{map_file} does not map exactly {N_CHAN} device channels.")
    return pos[order]


def gain_correction(rec, onix_name):
    """Per-probe gain correction applied by the acquisition software (from Metadata.json)."""
    meta = json.loads(need_file(rec / "Metadata.json", "recording metadata").read_text())
    try:
        pc = meta["ephys"]["Headstage"][onix_name]["ProbeConfiguration"]
    except KeyError:
        probes = sorted(meta.get("ephys", {}).get("Headstage", {}))
        raise PipelineError(f"No probe '{onix_name}' in {rec / 'Metadata.json'}; it has {probes}. "
                            "Check probes.<probe>.onix_name in the config.") from None
    cal = need_file(rec / "NeuropixelsV2" / Path(pc["GainCalibrationFileName"].replace("\\", "/")).name,
                    "gain calibration file")
    g = pd.read_csv(cal, header=None, skiprows=1)[1].to_numpy()
    if not np.allclose(g, g[0]):
        raise PipelineError(f"The gain correction in {cal} is not one value for the whole probe.")
    return float(g[0]), cal.name


def to_volts(x, gain):
    """Stored value = gain * adc, baseline gain * 2048 (polarity already corrected by the software)."""
    return (x - gain * 2048.0) / gain * UV_PER_BIT * 1e-6


def _open(rec, onix_name):
    """(file, seconds, read(first_second, n_seconds) -> (384, samples) float32, gain, gain file)."""
    nd = rec["folder"] / "NeuropixelsV2"
    if rec["layout"] == "bin":      # raw ADC values, no gain correction (as the sorting pipeline reads them)
        f = need_file(nd / f"NeuropixelsV2_{onix_name}_AmplifierData_0.bin", "raw ephys file",
                      "Check probes.<probe>.onix_name in the config.")
        if f.stat().st_size % (2 * N_CHAN):
            raise PipelineError(f"{f} is not a whole number of {N_CHAN}-channel uint16 samples.")
        mm = np.memmap(f, dtype="<u2", mode="r").reshape(-1, N_CHAN)
        n = int(FS)
        return f, len(mm) // n, lambda s, k: mm[s * n:(s + k) * n].T.astype(np.float32), 1.0, None
    gain, cal = gain_correction(rec["folder"], onix_name)
    f = need_file(nd / f"NeuropixelsV2_{onix_name}_0.arrow", "raw ephys file")
    reader = ipc.open_file(f)                                               # 1 batch = 30000 samples = 1 s
    cols = [f"AmplifierData{c}" for c in range(N_CHAN)]
    read = lambda s, k: np.concatenate(
        [np.stack([b.column(c).to_numpy() for c in cols]).astype(np.float32)
         for b in (reader.get_batch(i) for i in range(s, s + k))], axis=1)
    return f, reader.num_record_batches, read, gain, cal


def _qc_of_recording(rec, onix_name):
    src, nb, read, gain, cal = _open(rec, onix_name)
    if nb < BLOCK_BATCHES + 4:
        raise PipelineError(f"{src} is only {nb} s long; too short to sample.")
    starts = np.linspace(2, nb - BLOCK_BATCHES - 2, N_BLOCKS).astype(int)
    sos_ap = signal.butter(3, AP_BAND, btype="bandpass", fs=FS, output="sos")
    sos_lf = signal.butter(3, LF_CUTOFF, btype="lowpass", fs=FS, output="sos")
    edge, dec = int(EDGE_S * FS), int(FS // LF_FS)

    rms_ap, rms_lf, psd = [], [], []
    for s in starts:
        v = to_volts(read(int(s), BLOCK_BATCHES), gain)                     # (384, samples)
        if v.shape != (N_CHAN, BLOCK_BATCHES * int(FS)):
            raise PipelineError(f"{src}: {BLOCK_BATCHES} s of data came as an array of shape {v.shape}, expected "
                                f"{(N_CHAN, BLOCK_BATCHES * int(FS))}. Was it saved in blocks of 1 s at {FS:.0f} Hz?")
        v -= np.median(v, axis=1, keepdims=True)
        ap = signal.sosfiltfilt(sos_ap, v, axis=1)
        ap -= np.median(ap, axis=0, keepdims=True)                          # common median reference
        rms_ap.append(np.sqrt(np.mean(ap[:, edge:-edge] ** 2, axis=1)))
        lf = signal.sosfiltfilt(sos_lf, v, axis=1)[:, edge:-edge:dec]
        rms_lf.append(np.sqrt(np.mean(lf ** 2, axis=1)))
        f, p = signal.welch(lf, fs=FS / dec, nperseg=int(LF_FS), axis=1)
        psd.append(p)
    keep = f <= LF_CUTOFF
    return dict(rms_ap=np.stack(rms_ap), rms_lf=np.stack(rms_lf),          # (blocks, 384)
                psd=np.mean(psd, axis=0)[:, keep].T, freqs=f[keep],        # (freqs, 384)
                gain=gain, gain_file=cal, n_batches=int(nb), blocks=starts.tolist())


def made_from_config(cfg, probe):
    check_made_from(cfg.probe_dir(probe.name) / "processed_ephys" / DONE, onix_name=probe.onix_name, survey_dir=cfg.survey_dir)


def convert(cfg, probe, force=False):
    """Write <alignment>/<probe>/processed_ephys/ (RMS AP, RMS LF, LF spectral density)."""
    out = cfg.probe_dir(probe.name) / "processed_ephys"
    if (out / DONE).is_file():
        made_from_config(cfg, probe)
        if not force:
            print(f"  {probe.name}: processed_ephys exists, skipped (--force to redo)")
            return
    recs = recordings(cfg)
    res = []
    for r in recs:
        t = time.time()
        print(f"  {probe.name} ({probe.onix_name}): reading {r['map'].stem} ...", end="", flush=True)
        res.append(_qc_of_recording(r, probe.onix_name))
        print(f" {time.time() - t:.0f} s", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    pos = np.concatenate([channel_map(r["map"]) for r in recs])
    raw_ind = np.arange(len(pos))
    np.save(out / "channels.localCoordinates.npy", pos)
    np.save(out / "channels.rawInd.npy", raw_ind)
    for name, key in [("_iblqc_ephysTimeRmsAP", "rms_ap"), ("_iblqc_ephysTimeRmsLF", "rms_lf")]:
        np.save(out / f"{name}.rms.npy", np.concatenate([x[key] for x in res], axis=1).astype(np.float32))
        np.save(out / f"{name}.timestamps.npy", np.arange(N_BLOCKS, dtype=np.float32))
        np.save(out / f"{name}.rawInd.npy", raw_ind[None, :])
    np.save(out / "_iblqc_ephysSpectralDensityLF.power.npy",
            np.concatenate([x["psd"] for x in res], axis=1).astype(np.float32))
    np.save(out / "_iblqc_ephysSpectralDensityLF.freqs.npy", res[0]["freqs"].astype(np.float32))
    np.save(out / "_iblqc_ephysSpectralDensityLF.rawInd.npy", raw_ind[None, :])
    (out / DONE).write_text(json.dumps(dict(
        mouse=cfg.mouse, probe=probe.name, onix_name=probe.onix_name, survey_dir=str(cfg.survey_dir),
        fs=FS, uv_per_bit=UV_PER_BIT, n_blocks=N_BLOCKS, block_seconds=BLOCK_BATCHES, edge_seconds=EDGE_S,
        ap_band=AP_BAND, lf_cutoff=LF_CUTOFF,
        recordings=[dict(folder=r["folder"].name, channel_map=r["map"].name,
                         channels=f"{k * N_CHAN}-{k * N_CHAN + N_CHAN - 1}", gain_correction=x["gain"],
                         gain_file=x["gain_file"], n_batches=x["n_batches"], blocks_read=x["blocks"])
                    for k, (r, x) in enumerate(zip(recs, res))]), indent=2))
    print(f"  {probe.name}: wrote {out}  ({len(pos)} channels)")


def channel_measures(cfg, probe):
    """Per channel (row = channel index), from processed_ephys: LFP power in each of BANDS (µV²) and
    the LFP and AP rms (µV). The 300 Hz low-pass takes off up to half of the ripple-band power; the
    same on every channel, so the profile along the shank is not changed."""
    d = cfg.probe_dir(probe.name) / "processed_ephys"
    hint = f"Run:  python -m pipeline gui-inputs {cfg.path}"
    psd = np.load(need_file(d / "_iblqc_ephysSpectralDensityLF.power.npy", "LFP spectra of the survey", hint))   # (freqs, channels) V²/Hz
    f = np.load(need_file(d / "_iblqc_ephysSpectralDensityLF.freqs.npy", "LFP spectra of the survey", hint))
    clean = np.abs(f - 50 * np.round(f / 50)) > 2           # on some channels the 50 Hz bin holds most of the gamma power
    out = {name: psd[(f >= lo) & (f < hi) & clean].sum(axis=0) * (f[1] - f[0]) * 1e12 for name, (lo, hi) in BANDS.items()}
    for name, key in (("lfp_rms_uV", "LF"), ("ap_rms_uV", "AP")):
        rms = np.load(need_file(d / f"_iblqc_ephysTimeRms{key}.rms.npy", f"{key} rms of the survey", hint))   # (blocks, channels) V
        out[name] = np.median(rms, axis=0) * 1e6
    return pd.DataFrame(out)
