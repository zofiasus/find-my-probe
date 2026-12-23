"""Input checks of the steps, on small made-up inputs (no network drives needed)."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from pipeline import locations, register, survey, tracks
from pipeline.__main__ import main
from pipeline.config import PipelineError, load_config


@pytest.fixture
def cfg(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("ds_M00_ch02_chan_2_red.tif", "ds_M00_ch03_chan_3_green.tif", "ds_M00_ch04_chan_4_blue.tif"):
        (raw / name).touch()
    f = tmp_path / "M00.yaml"
    f.write_text(yaml.safe_dump({
        "mouse": "M00", "output_dir": str(tmp_path / "out"),
        "histology": {"brainreg_dir": str(tmp_path / "reg"), "raw_dir": str(raw), "orientation": "psl",
                      "background_image": "*_green.tif", "signal_image": "*_red.tif", "other_images": ["*_blue.tif"]},
        "ephys": {"survey_dir": str(tmp_path / "survey"), "kilosort_dir": str(tmp_path / "ks")},
        "probes": {"P": {"tracks": ["P_shank0", "P_shank1"], "onix_name": "ProbeA"}},
    }))
    return load_config(f)


# ---------------------------------------------------------------- step 0: register
def test_brainreg_command(cfg):
    cmd = register.brainreg_command(cfg)
    assert cmd[0] == "brainreg" and cmd[1].endswith("chan_3_green.tif") and cmd[2] == str(cfg.brainreg_dir)
    assert cmd[cmd.index("-v") + 1:cmd.index("-v") + 4] == ["25", "25", "25"]
    assert [c.split("_")[-1] for c in cmd[cmd.index("-a") + 1:]] == ["red.tif", "blue.tif"]


def test_register_refuses_ambiguous_image(cfg):
    (cfg.raw_dir / "second_green.tif").touch()
    with pytest.raises(PipelineError, match="matches 2 files"):
        register.brainreg_command(cfg)


def test_niftyreg_from_the_conda_environment(tmp_path, monkeypatch):
    """Without its own CONDA_PREFIX, brainreg is pointed at the conda environment called niftyreg."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "envs" / "niftyreg" / "bin").mkdir(parents=True)
    (tmp_path / "envs" / "niftyreg" / "bin" / "reg_aladin").touch()
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setenv("CONDA_EXE", str(tmp_path / "bin" / "conda"))
    assert register.niftyreg_env()["CONDA_PREFIX"] == str(tmp_path / "envs" / "niftyreg")
    (tmp_path / "bin" / "reg_aladin").touch()                # an active conda environment that has them comes first
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path))
    assert register.niftyreg_env()["CONDA_PREFIX"] == str(tmp_path)


def test_register_refuses_to_overwrite(cfg):
    cfg.brainreg_dir.mkdir()
    (cfg.brainreg_dir / "brainreg.json").touch()
    with pytest.raises(PipelineError, match="already has files"):
        register.run(cfg)


# ---------------------------------------------------------------- step 1: tracks
def make_track(cfg, name, points=5, npy=True, upwards=False):
    d = cfg.tracks_dir
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(np.c_[np.full(points, 200), np.linspace(40, 200, points), np.full(points, 250)]).to_hdf(
        d / f"{name}.points", key="df")
    spline = np.c_[np.full(50, 5000.0), np.linspace(1000, 5000, 50), np.full(50, 6250.0)]
    if npy:
        np.save(d / f"{name}.npy", spline[::-1] if upwards else spline)
    pd.DataFrame({"Region acronym": ["MOs1"] * 50}).to_csv(d / f"{name}.csv")


def test_tracks_ok(cfg, capsys):
    make_track(cfg, "P_shank0")
    make_track(cfg, "P_shank1")
    tracks.check(cfg)
    assert "4000 µm" in capsys.readouterr().out
    assert tracks.points_um(cfg, "P_shank0")[0].tolist() == [5000, 1000, 6250]     # voxels x 25 µm


def test_tracks_missing_folder(cfg):
    with pytest.raises(PipelineError, match="brainreg output folder|traced tracks"):
        tracks.check(cfg)


def test_tracks_missing_file_says_which_button(cfg):
    make_track(cfg, "P_shank0")
    make_track(cfg, "P_shank1", npy=False)
    with pytest.raises(PipelineError, match=r"P_shank1\.npy  \(press To brainrender"):
        tracks.check(cfg)


def test_tracks_traced_upwards(cfg):
    make_track(cfg, "P_shank0")
    make_track(cfg, "P_shank1", upwards=True)
    with pytest.raises(PipelineError, match="runs upwards"):
        tracks.check(cfg)


def test_tracks_spline_of_an_older_trace(cfg):
    make_track(cfg, "P_shank0")
    make_track(cfg, "P_shank1")
    f = cfg.tracks_dir / "P_shank1.npy"
    np.save(f, np.load(f) + [0, 0, 400])                     # the points were traced again, the spline was not exported
    with pytest.raises(PipelineError, match="older trace"):
        tracks.check(cfg)


def test_tracks_wrong_atlas(cfg):
    make_track(cfg, "P_shank0")
    make_track(cfg, "P_shank1")
    (cfg.brainreg_dir / "brainreg.json").write_text(json.dumps({"atlas": "allen_mouse_10um"}))
    with pytest.raises(PipelineError, match="registered to 'allen_mouse_10um'"):
        tracks.check(cfg)


# ---------------------------------------------------------------- survey reader
def make_recording(cfg, folder, map_name, n_channels=384):
    nd = cfg.survey_dir / folder / "NeuropixelsV2"
    nd.mkdir(parents=True)
    pos = [[27 + 32 * (c % 2), 170 + 15 * (c // 2)] for c in range(n_channels)]
    (nd / map_name).write_text(json.dumps({"probes": [{
        "device_channel_indices": list(range(n_channels))[::-1], "contact_positions": pos[::-1]}]}))
    return nd / map_name


def test_recordings_in_order(cfg):
    for k, (s, b) in enumerate([(0, "A"), (0, "B"), (1, "A"), (1, "B")]):
        make_recording(cfg, f"2026-01-01T00000{k}Z", f"0{k + 1}_Shank-{s}_Bank-{b}.json")
    recs = survey.recordings(cfg)
    assert [r["tag"] for r in recs] == ["s1bot", "s1top", "s2bot", "s2top"]
    pos = survey.channel_map(recs[0]["map"])
    assert pos.shape == (384, 2) and pos[0].tolist() == [27, 170] and pos[3].tolist() == [59, 185]


def test_recordings_wrong_order(cfg):
    make_recording(cfg, "a", "01_Shank-0_Bank-B.json")
    make_recording(cfg, "b", "02_Shank-0_Bank-A.json")
    with pytest.raises(PipelineError, match="are not shank 0 bank A"):
        survey.recordings(cfg)


def test_recordings_other_layout(cfg):
    (cfg.survey_dir / "2026-05-04T11-27-06" / "NeuropixelsV2").mkdir(parents=True)
    with pytest.raises(PipelineError, match="Expected one channel map"):
        survey.recordings(cfg)


def test_bin_layout_maps_next_to_folders(cfg):
    # early surveys: channel maps next to the recording folders, raw data as uint16 .bin
    for k, b in enumerate("AB"):
        m = make_recording(cfg, f"2026-05-04T11-0{k}-00", f"0{k + 1}_Shank-0_Bank-{b}.json")
        m.rename(cfg.survey_dir / m.name)
    recs = survey.recordings(cfg)
    assert [(r["tag"], r["layout"]) for r in recs] == [("s1bot", "bin"), ("s1top", "bin")]
    raw = np.arange(2 * 30000 * 384, dtype="<u2").reshape(-1, 384) % 4096
    raw.tofile(recs[0]["folder"] / "NeuropixelsV2" / "NeuropixelsV2_ProbeA_AmplifierData_0.bin")
    src, seconds, read, gain, cal = survey._open(recs[0], "ProbeA")
    assert seconds == 2 and gain == 1.0
    block = read(1, 1)
    assert block.shape == (384, 30000) and block[5, 0] == raw[30000, 5]
    with pytest.raises(PipelineError, match="Missing raw ephys file"):
        survey._open(recs[0], "ProbeB")


def test_bin_layout_map_count(cfg):
    m = make_recording(cfg, "a", "01_Shank-0_Bank-A.json")
    m.rename(cfg.survey_dir / m.name)
    (cfg.survey_dir / "b").mkdir()
    with pytest.raises(PipelineError, match="one map per recording"):
        survey.recordings(cfg)


def test_sorting_without_units(tmp_path):
    from pipeline import kilosort
    (tmp_path / "ProbeA_s1top_kilosort" / "sorter_output").mkdir(parents=True)
    (tmp_path / "ProbeA_s1top_quality.csv").write_text(",depth,x,bombcell_label\n")
    assert kilosort.unsorted(tmp_path, "ProbeA", "s1top") == "no units"
    (tmp_path / "ProbeA_s1top_kilosort" / "spikeinterface_log.json").write_text('{"error": true}')
    assert kilosort.unsorted(tmp_path, "ProbeA", "s1top") == "failed"         # the sorter crashed: not "no neurons"
    (tmp_path / "ProbeA_s1top_quality.csv").write_text(",depth,x,bombcell_label\n0,1.0,2.0,good\n")
    assert kilosort.unsorted(tmp_path, "ProbeA", "s1top") is None             # units listed but no spikes: an error later


def test_kilosort_conversion(cfg, capsys):
    """Two recordings of one shank: bank A sorted (Kilosort left 4 channels out), bank B a failed sort."""
    from pipeline import kilosort
    for k, b in enumerate("AB"):
        make_recording(cfg, f"2026-01-01T00000{k}Z", f"0{k + 1}_Shank-0_Bank-{b}.json")
    root = cfg.kilosort_dir / "ProbeA"
    ks, an = root / "ProbeA_s1bot_kilosort" / "sorter_output", root / "ProbeA_s1bot_analyzer"
    for d in (ks, an / "sorting" / "properties", an / "extensions" / "templates", root / "ProbeA_s1top_kilosort"):
        d.mkdir(parents=True)
    pos = survey.channel_map(survey.recordings(cfg)[0]["map"])
    cmap = np.arange(4, 384)
    np.save(ks / "channel_map.npy", cmap)
    np.save(ks / "channel_positions.npy", pos[cmap])
    np.save(ks / "spike_times.npy", np.array([30000, 60000, 90000, 45000]))     # samples; not in time order
    np.save(ks / "spike_clusters.npy", np.array([7, 7, 7, 9]))
    np.save(ks / "amplitudes.npy", np.array([10.0, 20, 40, 5]))
    np.save(ks / "spike_positions.npy", np.array([[27, 200.0], [27, 210], [27, 220], [59, 900]]))
    (ks / "cluster_KSLabel.tsv").write_text("cluster_id\tKSLabel\n7\tgood\n9\tmua\n")
    np.save(an / "sorting" / "properties" / "original_cluster_id.npy", np.array([7, 9]))
    np.save(an / "sorting" / "properties" / "main_channel_id.npy", np.array(["AmplifierData10", "AmplifierData300"], dtype=object))
    np.save(an / "sorting" / "properties" / "bombcell.npy", np.array(["good", "noise"], dtype=object))
    avg = np.zeros((2, 60, 384))
    avg[0, 20, 10], avg[0, 35, 10] = -80, 20                # unit 7: 100 µV peak to peak on channel 10, trough to peak 0.5 ms
    avg[1, 20, 300] = -30
    np.save(an / "extensions" / "templates" / "average.npy", avg)
    (root / "ProbeA_s1top_quality.csv").write_text(",depth,x,bombcell_label\n")
    (root / "ProbeA_s1top_kilosort" / "spikeinterface_log.json").write_text('{"error": true}')

    kilosort.convert(cfg, cfg.probes["P"])
    assert "s1top: the sorting FAILED" in capsys.readouterr().out
    out = cfg.probe_dir("P") / "spike_sorting"
    load = lambda name: np.load(out / name)
    assert load("spikes.times.npy").tolist() == [1.0, 1.5, 2.0, 3.0]            # seconds, in time order
    assert load("spikes.clusters.npy").tolist() == [0, 1, 0, 0]
    assert load("spikes.amps.npy").tolist() == pytest.approx([50e-6, 30e-6, 100e-6, 200e-6])   # 100 µV x amplitude / cluster median
    assert load("clusters.channels.npy").tolist() == [10, 300]                  # recording 0: device channel as it is
    assert load("clusters.depths.npy").tolist() == [210.0, 900.0]
    assert load("clusters.amps.npy").tolist() == pytest.approx([100e-6, 30e-6])
    assert load("clusters.peakToTrough.npy").tolist() == pytest.approx([0.5, 1 / 30])   # ms; unit 9 is flat after its trough
    assert load("clusters.waveforms.npy").shape == (2, 60, 1)
    lc = load("channels.localCoordinates.npy")              # all 768 sites, also the 4 Kilosort left out and the failed recording
    assert lc.shape == (768, 2) and np.array_equal(lc[:384], pos) and np.array_equal(lc[384:], pos)
    m = pd.read_csv(out / "clusters.metrics.csv")
    assert m["bombcell"].tolist() == ["good", "noise"] and m["label"].tolist() == [1.0, 0.0]
    assert m["firing_rate"].tolist() == pytest.approx([1.0, 1 / 3]) and m["ks_cluster_id"].tolist() == [7, 9]
    prov = json.loads((out / kilosort.DONE).read_text())
    assert prov["sortings"][1]["note"] == "sorting: failed" and prov["n_clusters"] == 2

    kilosort.convert(cfg, cfg.probes["P"])                  # done already: skipped
    assert "skipped" in capsys.readouterr().out
    np.save(ks / "channel_positions.npy", pos[cmap] + 15)   # a sorting of another recording
    with pytest.raises(PipelineError, match="do not match the raw recording"):
        kilosort.convert(cfg, cfg.probes["P"], force=True)


def test_survey_without_sorting(cfg, capsys):
    """A survey that is not sorted yet: the files for the GUI are made with no units, and survey-qc is left out."""
    from pipeline import kilosort, status, survey_qc
    raw = yaml.safe_load(cfg.path.read_text())
    del raw["ephys"]["kilosort_dir"]
    cfg.path.write_text(yaml.safe_dump(raw))
    cfg = load_config(cfg.path)
    for k, b in enumerate("AB"):
        make_recording(cfg, f"2026-01-01T00000{k}Z", f"0{k + 1}_Shank-0_Bank-{b}.json")
    kilosort.convert(cfg, cfg.probes["P"])
    assert "so there are no units" in capsys.readouterr().out
    out = cfg.probe_dir("P") / "spike_sorting"
    assert np.load(out / "channels.localCoordinates.npy").shape == (768, 2)      # the GUI takes the site positions from here
    assert np.load(out / "spikes.times.npy").size == 0 and np.load(out / "clusters.waveforms.npy").shape[0] == 0
    assert pd.read_csv(out / "clusters.metrics.csv").empty and locations.units(cfg).empty
    assert not any(step.startswith("2") for step, *_ in status.rows(cfg))        # survey-qc draws the sorting's tables
    with pytest.raises(PipelineError, match="has no ephys.kilosort_dir"):
        survey_qc.run(cfg)
    raw["ephys"]["kilosort_dir"] = str(cfg.path.parent / "ks")                   # the sorting arrives later
    cfg.path.write_text(yaml.safe_dump(raw))
    with pytest.raises(PipelineError, match="prepared without a spike sorting"):
        kilosort.made_from_config(load_config(cfg.path), cfg.probes["P"])


def test_mouse_without_histology(tmp_path, capsys):
    f = tmp_path / "M00.yaml"
    f.write_text(yaml.safe_dump({"mouse": "M00", "ephys": {"survey_dir": "/s", "kilosort_dir": "/k"},
                                 "probes": {"ProbeA": {"onix_name": "ProbeA"}}}))
    cfg = load_config(f)
    assert cfg.brainreg_dir is None and list(cfg.ephys_probes) == ["ProbeA"]
    for step in ("register", "check-tracks", "gui-inputs", "channel-table", "figures"):
        assert main([step, str(f)]) == 1
        assert "has no 'histology' section" in capsys.readouterr().err


def test_channel_map_wrong_channel_count(cfg):
    f = make_recording(cfg, "a", "01_Shank-0_Bank-A.json", n_channels=100)
    with pytest.raises(PipelineError, match="384 device channels"):
        survey.channel_map(f)


def test_to_volts():
    # baseline (adc 2048) is 0 V; one bit above it is 3.05176 µV, whatever the gain correction
    assert survey.to_volts(np.array([2048.0 * 1.1, 2049.0 * 1.1]), 1.1) == pytest.approx([0, 3.05176e-6])


# ---------------------------------------------------------------- alignment files and outputs
def test_saved_lines_uses_newest_file(tmp_path):
    (tmp_path / "prev_alignments_shank1.json").write_text(json.dumps(
        {"2026-01-01T10:00:00": [[0, 1], [0, 1]], "2026-01-02T10:00:00": [[0, 2], [0, 3], "note"]}))
    feature, track, src = locations.saved_lines(tmp_path, 0, 2)            # shank 0 = the GUI's shank1 files
    assert feature.tolist() == [0, 2] and track.tolist() == [0, 3] and src.startswith("prev_alignments")
    import os
    progress = tmp_path / "alignment_progress_shank1.json"
    progress.write_text(json.dumps({"feature": [0, 5], "track": [0, 6]}))
    os.utime(progress, (2e9, 2e9))                      # newer than the uploaded file
    assert locations.saved_lines(tmp_path, 0, 2)[0].tolist() == [0, 5]


def test_site_on_the_atlas_edge_is_accepted():
    """Sites far above the brain sit on the top face of the atlas, a rounding hair outside it."""
    from iblatlas.atlas import AllenAtlas, BrainCoordinates

    class Atlas:                                             # the real coordinate maths on a 4-voxel atlas
        bc, res_um = BrainCoordinates(nxyz=(4, 4, 4), dxyz=(25e-6, -25e-6, -25e-6)), 25
        _ccf_order, xyz2ccf = staticmethod(AllenAtlas._ccf_order), AllenAtlas.xyz2ccf
        regions = type("R", (), {"get": staticmethod(lambda ids: {
            "acronym": np.array(["void"] * len(ids)), "name": np.array(["void"] * len(ids)), "rgb": np.zeros((len(ids), 3), int)})})
        get_labels = staticmethod(lambda xyz, mapping=None: np.zeros(len(xyz), int))
    where = locations._where(Atlas(), np.array([[0, 0, 1e-13], [25e-6, -25e-6, -25e-6]]))    # first point: a hair above the top
    assert where["ccf_dv_um"].tolist() == [0, 25] and where["in_atlas_brain"].tolist() == [False, False]


def test_saved_lines_missing(tmp_path):
    with pytest.raises(PipelineError, match=r"No saved alignment for shank 1 \(called shank 2 in the GUI\)"):
        locations.saved_lines(tmp_path, 1, 2)


def test_conversion_from_other_data_is_refused(cfg):
    """Changing onix_name (or a data folder) after gui-inputs must not reuse the old conversion."""
    from pipeline import kilosort
    ss = cfg.probe_dir("P") / "spike_sorting"
    ss.mkdir(parents=True)
    (ss / kilosort.DONE).write_text(json.dumps({"onix_name": "ProbeA", "kilosort_dir": str(cfg.kilosort_dir)}))
    kilosort.convert(cfg, cfg.probes["P"])                   # same inputs: skipped
    cfg.probes["P"].onix_name = "ProbeB"
    for force in (False, True):
        with pytest.raises(PipelineError, match="onix_name: made from ProbeA, the config now says ProbeB"):
            kilosort.convert(cfg, cfg.probes["P"], force)


def test_changed_trace_is_refused_after_alignment(cfg):
    """Reference lines were placed on a trace: gui-inputs must not swap the trace under them."""
    from pipeline import gui_inputs

    class Atlas:                                             # stands in for the IBL atlas: µm -> m, any region
        regions = type("R", (), {"get": staticmethod(lambda ids: {"acronym": ["CA1"]})})
        ccf2xyz = staticmethod(lambda pts, ccf_order: pts[:, [2, 0, 1]] * np.array([1, -1, -1]) / 1e6)
        get_labels = staticmethod(lambda xyz: 1)
    make_track(cfg, "P_shank0")
    make_track(cfg, "P_shank1")
    probe = cfg.probes["P"]
    gui_inputs.write_picks(cfg, probe, Atlas)
    gui_output = cfg.probe_dir("P") / "gui_output"
    gui_output.mkdir()
    (gui_output / "alignment_progress_shank2.json").write_text("{}")         # shank 1 has been aligned
    gui_inputs.write_picks(cfg, probe, Atlas)                                # same trace: fine
    make_track(cfg, "P_shank0", points=7)                                    # shank 0 retraced, not aligned yet: fine
    gui_inputs.write_picks(cfg, probe, Atlas)
    make_track(cfg, "P_shank1", points=7)                                    # shank 1 retraced after its alignment
    with pytest.raises(PipelineError, match=r"P_shank1 \(P shank 1\) changed since this shank was aligned"):
        gui_inputs.write_picks(cfg, probe, Atlas)


def test_macos_sidecar_files_are_removed(tmp_path):
    from pipeline.config import remove_macos_sidecars
    out = tmp_path / "M00"
    out.mkdir()
    for f in (out / "picks.json", out / "._picks.json", out / "._alone.json", tmp_path / "._M00", tmp_path / "._M01"):
        f.write_text("x")
    remove_macos_sidecars(out)
    assert sorted(p.name for p in out.iterdir()) == ["._alone.json", "picks.json"]         # only next to its file
    assert sorted(p.name for p in tmp_path.iterdir()) == ["._M01", "M00"]                  # and the folder's own one


def test_tracks_across_the_probe():
    line = lambda ml: np.c_[np.full(50, 5000.0), np.linspace(1000, 5000, 50), np.full(50, float(ml))]
    steps = np.diff(tracks.across_um([line(6000), line(6250), line(6500), line(6750)]))
    assert np.abs(steps) == pytest.approx([250, 250, 250]) and (np.all(steps > 0) or np.all(steps < 0))
    steps = np.diff(tracks.across_um([line(6000), line(6500), line(6250), line(6750)]))      # two names swapped
    assert not (np.all(steps > 0) or np.all(steps < 0))


def test_slice_figure_geometry():
    from pipeline import slice_figure
    field = np.stack(np.meshgrid(*[np.arange(n) * 0.025 for n in (20, 16, 12)], indexing="ij")).astype(np.float32)
    vox, err = slice_figure.to_sample(field, [[250, 175, 100], [401, 99, 251]])       # atlas µm -> voxel (25 µm)
    assert vox.tolist() == [[10, 7, 4], [16, 4, 10]] and err.max() < 2
    bent = np.c_[np.linspace(0, 1000, 11), np.zeros(11), 50 * np.sin(np.linspace(0, np.pi, 11))]
    line, stray = slice_figure.straight(bent)
    assert np.ptp(np.diff(line, axis=0), axis=0).max() < 1e-6 and 15 < stray < 35 and line[0, 0] < line[-1, 0]


def test_slice_figure_layers_look_like_the_png(tmp_path):
    """The svg is built from layers (section, vector blobs, dye); drawn out, it must show what the png shows."""
    from pipeline import slice_figure
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:60, :80]
    brain = ((yy - 30) / 26) ** 2 + ((xx - 40) / 36) ** 2 < 1
    vol = dict(labels=np.stack([brain * 5] * 3), hemi=np.stack([brain * np.where(xx < 40, 1, 2)] * 3),
               green=np.stack([brain * (800 + 400 * np.sin(xx / 6) + rng.normal(0, 30, brain.shape))] * 3),
               red=np.stack([brain * (100 + rng.normal(0, 5, brain.shape) + 3000 * np.exp(-((xx - 26) / 1.5) ** 2) * (yy > 12) * (yy < 45))] * 3))
    masks = [brain & (xx > 15) & (xx < 36) & (yy > 10) & (yy < 28), brain & (xx > 15) & (xx < 36) & (yy >= 28) & (yy < 46)]
    inset = np.zeros((20, 30, 3)); inset[5:15, 8:22] = (0.2, 0.5, 0.9)
    shots = []
    for layers in (False, True):
        fig = slice_figure.draw(vol, 1, (0, 2), masks, ["A", "B"], ["#3f7ad9", "#e6ae2c"], inset, 25.0, layers=layers)
        fig.canvas.draw(); shots.append(np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255.0)
        if layers:
            with slice_figure.plt.rc_context({"svg.fonttype": "none"}):
                fig.savefig(tmp_path / "f.svg", dpi=100)
        slice_figure.plt.close(fig)
    diff = np.abs(shots[0] - shots[1]).max(-1)
    assert diff.mean() < 0.004 and (diff > 0.06).mean() < 0.02          # the same picture, but for the edge of the blobs
    svg = (tmp_path / "f.svg").read_text()
    assert svg.count("<image") == 3 and ">A</text>" in svg and ">B</text>" in svg       # section, dye, 3D view; labels are text
    assert 'id="area_A"' in svg and 'id="area_B"' in svg and 'id="dye"' in svg         # one named vector shape per area


def test_in_recording(cfg, tmp_path):
    probe = cfg.probes["P"]
    lateral, axial = np.array([27.0, 59.0, 27.0, 59.0]), np.array([170.0, 170.0, 185.0, 185.0])
    assert not locations.in_recording(probe, lateral, axial).any()          # no recording_config given
    probe.recording_config = tmp_path / "rec.json"
    with pytest.raises(PipelineError, match="Missing recording config"):
        locations.in_recording(probe, lateral, axial)
    write = lambda pos: probe.recording_config.write_text(json.dumps({"probes": [{
        "contact_positions": pos, "device_channel_indices": [-1, 0, 1]}]}))
    write([[27, 170], [59, 170], [27, 185]])
    assert locations.in_recording(probe, lateral, axial).tolist() == [False, True, True, False]
    write([[27, 170], [59, 170], [27, 9999]])
    with pytest.raises(PipelineError, match="1 of its 2 chosen electrodes are not sites"):
        locations.in_recording(probe, lateral, axial)


def test_figures_before_alignment_is_refused(cfg):
    with pytest.raises(PipelineError, match="Missing channel positions"):       # the table is made fresh, never read
        locations.table_for_figures(cfg)


def test_units(cfg):
    ss = cfg.probe_dir("P") / "spike_sorting"
    ss.mkdir(parents=True)
    np.save(ss / "channels.localCoordinates.npy", np.array([[219, 170], [251, 170], [469, 170], [501, 185.0]]))
    np.save(ss / "clusters.channels.npy", np.array([0, 3, 1, 2]))
    np.save(ss / "clusters.depths.npy", np.array([171.0, 190.0, 168.0, 100.0]))
    np.save(ss / "clusters.amps.npy", np.array([50e-6, 60e-6, 70e-6, 80e-6]))
    pd.DataFrame({"bombcell": ["good", "good", "mua", "noise"], "firing_rate": [1.0, 2, 3, 4]}).to_csv(
        ss / "clusters.metrics.csv", index=False)
    u = locations.units(cfg)                                # noise is left out; shanks count from 0
    assert u[["shank", "axial_um", "column", "label"]].values.tolist() == [
        [0, 171.0, 0, "good"], [1, 190.0, 1, "good"], [0, 168.0, 1, "mua"]]
    assert u["amp_uV"].tolist() == pytest.approx([50, 60, 70]) and u["firing_rate_hz"].tolist() == [1, 2, 3]


def test_channel_measures(cfg):
    d = cfg.probe_dir("P") / "processed_ephys"
    with pytest.raises(PipelineError, match="Missing LFP spectra"):
        survey.channel_measures(cfg, cfg.probes["P"])
    d.mkdir(parents=True)
    freqs = np.arange(0, 301.0)
    psd = np.zeros((301, 2))
    psd[6:13, 0] = 2e-12                                    # channel 0: 2 µV²/Hz at 6 ... 12 Hz
    psd[150:251, 1] = 1e-12                                 # channel 1: 1 µV²/Hz at 150 ... 250 Hz
    psd[50, :] = 1e-9                                       # mains on both: in no band
    np.save(d / "_iblqc_ephysSpectralDensityLF.power.npy", psd)
    np.save(d / "_iblqc_ephysSpectralDensityLF.freqs.npy", freqs)
    np.save(d / "_iblqc_ephysTimeRmsLF.rms.npy", np.array([[1e-6, 2e-6], [3e-6, 2e-6], [5e-6, 2e-6]]))
    np.save(d / "_iblqc_ephysTimeRmsAP.rms.npy", np.full((3, 2), 10e-6))
    m = survey.channel_measures(cfg, cfg.probes["P"])
    # bands hold their lower edge only (6 ... 11 Hz); 148-152, 198-202 and 248-249 Hz are mains
    assert m["theta_power"].tolist() == pytest.approx([12, 0]) and m["ripple_power"].tolist() == pytest.approx([0, 90])
    assert m["delta_power"].tolist() == [0, 0] and m["slow_gamma_power"].tolist() == [0, 0]
    assert m["mid_gamma_power"].tolist() == [0, 0] and m["fast_gamma_power"].tolist() == [0, 0]
    assert m["lfp_rms_uV"].tolist() == pytest.approx([3, 2]) and m["ap_rms_uV"].tolist() == pytest.approx([10, 10])


def test_probe_figures_draw(cfg, tmp_path):
    """The probe drawings run on a small table, with shank 0 as a real shank."""
    from pipeline import figures
    n = 40
    one = pd.DataFrame({
        "probe": "P", "axial_um": np.repeat(170 + 15.0 * np.arange(n // 2), 2), "bank": ["A"] * (n // 2) + ["B"] * (n // 2),
        "in_recording": [True] * 8 + [False] * (n - 8), "signal_ok": [True] * (n - 6) + [False] * 6,
        "in_atlas_brain": [True] * (n - 2) + [False] * 2, "area": ["CA1"] * 20 + ["root"] * 20,
        "acronym": ["CA1"] * 20 + ["alv"] * 20, "area_name": "x", "name": "y", "division": "HPF",
        "area_color": "#7ed04b", "acronym_color": "#cccccc", "aligned": True,
        **{m: np.linspace(1, 50, n) for m in figures.BANDS_SHOWN}})
    T = figures.prepare(cfg, pd.concat([one.assign(shank=0), one.assign(shank=1)], ignore_index=True))
    units = pd.DataFrame({"probe": "P", "shank": [0, 1, 1], "axial_um": [200.0, 300, 310], "column": [0, 1, 0],
                          "label": ["good", "mua", "other"], "firing_rate_hz": [0.01, 5, 500], "amp_uV": [40.0, 120, 900]})
    fig, ax = figures.plt.subplots()
    figures.draw_probe(ax, T, cfg.probes["P"], units=units)
    assert [t.get_text().strip() for t in ax.texts if t.get_text().startswith("shank")] == ["shank 0", "shank 1"]
    assert len(ax.images) == 2 * len(figures.BANDS_SHOWN)   # one strip per band next to each shank
    strip = ax.images[0].get_array()                        # one value per electrode row, lowest first
    assert strip.shape == (n // 2, 1) and strip[0, 0] < strip[-1, 0]
    dots = [c for c in ax.collections if len(c.get_offsets())]
    assert [len(c.get_offsets()) for c in dots] == [1, 2]   # the units of shank 0 and of shank 1
    assert dots[1].get_sizes().tolist() == pytest.approx(figures.unit_size([120, 900]).tolist())   # size = amplitude
    figures.symbol_legend(fig, T, units)
    figures.band_colorbar(fig, T, [0.1, 0.1, 0.2, 0.02])
    figures.plt.close(fig)
    bare = T.drop(columns=list(figures.BANDS_SHOWN))        # a probe without ephys: shanks close together, no strips
    assert figures.probe_layout(bare, cfg.probes["P"])[:2] == ([], 1.0)
    assert figures.probe_layout(T, cfg.probes["P"])[1] > 1.5


def test_chosen_runs():
    from pipeline.figures import chosen_runs
    axial = np.array([170.0, 170, 185, 185, 215, 215, 500, 500, 900])
    chosen = np.array([1, 1, 1, 1, 1, 0, 1, 1, 0], bool)
    assert [r.tolist() for r in chosen_runs(axial, chosen)] == [[0, 1, 2, 3, 4], [6, 7]]   # a skipped row stays in the run
    assert chosen_runs(axial, np.zeros(9, bool)) == []


def test_unreachable_drive_is_reported(cfg, capsys, monkeypatch):
    def lost(*a, **k):
        raise TimeoutError(60, "Operation timed out", "/Volumes/data/x")
    monkeypatch.setattr(tracks, "check", lost)
    assert main(["check-tracks", str(cfg.path)]) == 1
    assert "Reconnect the network drive" in capsys.readouterr().err


def test_cli_reports_errors_and_fails(cfg, capsys):
    assert main(["channel-table", str(cfg.path)]) == 1
    assert "ERROR (channel-table): Missing channel positions" in capsys.readouterr().err


def test_survey_qc_reads_the_sorting_tables(cfg, capsys):
    """The sorting's s1 / s2 tables become shank 0 / 1, and the figure is drawn."""
    from pipeline import survey_qc
    root = cfg.kilosort_dir / "ProbeA"
    root.mkdir(parents=True)
    depth = np.arange(170.0, 500, 15)
    for s in (1, 2):
        for half, off in (("bot", 0), ("top", 3000)):
            pd.DataFrame({"depth": depth + off, **{b: 1.0 + s for b in survey_qc.BANDS}}).to_csv(root / f"ProbeA_s{s}{half}_powers.csv")
            pd.DataFrame({"depth": depth + off, "noise_levels": 10.0}).to_csv(root / f"ProbeA_s{s}{half}_noise.csv")
            pd.DataFrame({"depth": [200.0 + off], "x": [27.0], "bombcell_label": ["good"]}).to_csv(root / f"ProbeA_s{s}{half}_quality.csv")
    data = survey_qc.load(cfg, cfg.probes["P"])
    assert sorted(data["powers"]["shank"].unique()) == [0, 1]
    assert data["powers"].loc[data["powers"]["shank"] == 0, "theta_power"].eq(2.0).all()      # s1 -> shank 0
    assert data["failed"] == []
    # a crashed sorting: no units, and the figure says why
    pd.DataFrame(columns=["depth", "x", "bombcell_label"]).to_csv(root / "ProbeA_s1top_quality.csv")
    (root / "ProbeA_s1top_kilosort").mkdir()
    (root / "ProbeA_s1top_kilosort" / "spikeinterface_log.json").write_text('{"error": true}')
    data = survey_qc.load(cfg, cfg.probes["P"])
    assert data["failed"] == [(0, "B")] and "ProbeA_s1top: the sorting FAILED" in capsys.readouterr().out
    fig = survey_qc.plot_probe(cfg, cfg.probes["P"], data)
    assert [t.get_text() for t in fig.texts if t.get_text().startswith("shank")] == ["shank 0", "shank 1"]
    assert [len([t for t in ax.texts if "FAILED" in t.get_text()]) for ax in fig.axes[2::4]] == [1, 0]
    survey_qc.plt.close(fig)
    # seen after a failed sorting: the upper bank's noise table is a copy of the lower bank's
    pd.DataFrame({"depth": depth, "noise_levels": 10.0}).to_csv(root / "ProbeA_s2top_noise.csv")
    noise = survey_qc.load(cfg, cfg.probes["P"])["noise"]
    assert set(noise.loc[noise["shank"] == 1, "bank"]) == {"A"} and set(noise.loc[noise["shank"] == 0, "bank"]) == {"A", "B"}
    assert "ProbeA_s2top_noise.csv is left out" in capsys.readouterr().out
    (root / "ProbeA_s2top_noise.csv").unlink()
    with pytest.raises(PipelineError, match="Missing survey noise table"):
        survey_qc.load(cfg, cfg.probes["P"])


def test_status(cfg, capsys, monkeypatch, tmp_path):
    """Each step is done / todo / redo from the files that are there, and 'next' is the first one not done."""
    import os
    from pipeline import status
    state = lambda: {step: s for step, s, *_ in status.rows(cfg)}
    assert state() == {"0 register": "todo", "1 trace in napari": "todo", "2 survey-qc": "todo", "3 gui-inputs": "todo",
                       "4 align in the GUI": "todo", "5 channel-table": "todo", "6 figures": "todo"}
    cfg.brainreg_dir.mkdir()
    (cfg.brainreg_dir / "downsampled_standard.tiff").touch()
    make_track(cfg, "P_shank0")
    make_track(cfg, "P_shank1")
    for d, f in (("spike_sorting", "conversion_provenance.json"), ("processed_ephys", "survey_provenance.json")):
        (cfg.probe_dir("P") / d).mkdir(parents=True)
        (cfg.probe_dir("P") / d / f).touch()
    cfg.gui_yaml("P").touch()
    gui = cfg.probe_dir("P") / "gui_output"
    gui.mkdir()
    (gui / "prev_alignments_shank1.json").write_text(json.dumps({"2026-01-01": [[0, 1, 2], [0, 1.5, 2]]}))
    rows = status.rows(cfg)
    assert [(s, n) for step, s, n, _ in rows if step.startswith("4")] == [("todo", "P: shank 0 1 line; shank 1 not started")]
    (gui / "alignment_progress_shank2.json").write_text(json.dumps({"feature": [0, 2], "track": [0, 2]}))
    assert "shank 1 NOT ALIGNED (0 lines)" in status.rows(cfg)[4][2]             # saved without a reference line
    (gui / "alignment_progress_shank2.json").write_text(json.dumps({"feature": [0, 1, 2], "track": [0, 1, 2]}))
    assert state()["4 align in the GUI"] == "done" and "shank 1 1 line, not uploaded" in status.rows(cfg)[4][2]
    cfg.channel_table.touch()
    os.utime(cfg.channel_table, (1, 1))                     # made long before the alignment was saved
    assert state()["5 channel-table"] == "redo"
    assert status.run(cfg.path) == 0
    out = capsys.readouterr().out
    assert "redo  5 channel-table" in out and f"next: python -m pipeline survey-qc {cfg.path}" in out

    # the window shows the same rows, with a button for every step that has a command
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtWidgets
    from pipeline import gui
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = gui.Window([cfg.path])
    table = window.table
    assert [table.item(r, 1).text() for r in range(table.rowCount())] == [s for s, *_ in status.rows(cfg)]
    labels = lambda r: [b.text() for b in table.cellWidget(r, 3).findChildren(QtWidgets.QPushButton)]
    assert table.item(5, 0).text() == "redo" and labels(4) == ["Open"] and labels(5) == ["Run"]
    assert labels(1) == ["Open", "Check"]                   # trace: napari with the mouse loaded, and check-tracks
    assert gui.opens_window(["python", "-m", "pipeline", "trace", "x.yaml"]) and not gui.opens_window(["python", "-m", "pipeline", "figures", "x.yaml"])

    # the New mouse form writes a config that loads, into the folder it is given
    import pipeline.gui
    monkeypatch.setattr(pipeline.gui, "REPO", tmp_path / "repo")
    form = gui.NewMouse(window, tmp_path / "results")
    form.mouse.setText("M09")
    form.brainreg_dir.setText(str(tmp_path / "reg9"))
    form.probes.item(0, 0).setText("HIPP")
    form.save()
    assert form.saved == tmp_path / "repo" / "configs" / "M09.yaml"
    assert load_config(form.saved).probes["HIPP"].tracks == [f"HIPP_shank{i}" for i in range(4)]
    assert load_config(form.saved).out == tmp_path / "results" / "M09"
    assert gui.program(["python", "-m", "pipeline", "status"])[1] == ["-u", "-m", "pipeline", "status"]
    assert gui.program(["alignment-gui", "-y", "x.yaml"])[0].endswith("/alignment-gui")
    window.close()
    with pytest.raises(SystemExit):                         # every other step needs its config
        main(["figures"])


# ---------------------------------------------------------------- new mouse form, tracing backups
def test_new_mouse_config(tmp_path):
    from pipeline import new_mouse
    cfg = new_mouse.build("M07", [{"name": "PL", "shanks": 4, "onix_name": "ProbeB", "recording_config": ""},
                                  {"name": "flex", "shanks": 1}],
                          output_dir=tmp_path / "out" / "M07",
                          histology={"brainreg_dir": str(tmp_path / "reg"), "raw_dir": "", "signal_image": "*_red.tif"},
                          ephys={"survey_dir": str(tmp_path / "survey"), "kilosort_dir": ""})
    f = new_mouse.write(cfg, tmp_path / "configs")
    c = load_config(f)
    assert f.name == "M07.yaml" and c.out == tmp_path / "out" / "M07" and c.kilosort_dir is None and c.raw_dir is None
    assert c.probes["PL"].tracks == [f"PL_shank{i}" for i in range(4)] and c.probes["flex"].tracks == ["flex"]
    assert c.probes["PL"].onix_name == "ProbeB" and not c.probes["flex"].has_ephys
    with pytest.raises(PipelineError, match="never overwritten"):
        new_mouse.write(cfg, tmp_path / "configs")
    with pytest.raises(PipelineError, match="no 'ephys' section"):           # checked before anything is saved
        new_mouse.write(new_mouse.build("M08", [{"name": "P", "shanks": 1, "onix_name": "ProbeA"}],
                                        histology={"brainreg_dir": "/x"}), tmp_path / "configs")
    assert not (tmp_path / "configs" / "M08.yaml").exists()


def test_tracks_are_backed_up_once(tmp_path):
    from pipeline import tracing
    d = tmp_path / "tracks"
    assert tracing.backup_tracks(d) is None                                  # nothing traced yet
    d.mkdir()
    (d / "P.points").write_bytes(b"a")
    first = tracing.backup_tracks(d)
    assert (first / "P.points").read_bytes() == b"a" and first.parent.name == "tracks_backup"
    assert tracing.backup_tracks(d) is None                                  # unchanged: no second copy
    (d / "P.points").write_bytes(b"b")
    import time; time.sleep(1.1)
    second = tracing.backup_tracks(d)
    assert second != first and (second / "P.points").read_bytes() == b"b"
    (second.parent / ".copying_x").mkdir()                                   # a copy that was stopped part-way
    assert tracing.backup_tracks(d) is None                                  # is not taken for the last backup


def test_one_shank_probe_uses_the_gui_file_names(tmp_path):
    from pipeline.config import gui_file
    assert gui_file("xyz_picks", 0, 1) == "xyz_picks.json" and gui_file("prev_alignments", 2, 4) == "prev_alignments_shank3.json"
    (tmp_path / "alignment_progress.json").write_text(json.dumps({"feature": [0, 1, 2], "track": [0, 1.5, 2]}))
    feature, track, src = locations.saved_lines(tmp_path, 0, 1)
    assert src == "alignment_progress.json" and track[1] == 1.5


def test_status_of_a_survey_that_is_not_sorted(tmp_path, capsys):
    from pipeline import status
    f = tmp_path / "M05.yaml"
    f.write_text(yaml.safe_dump({"mouse": "M05", "output_dir": str(tmp_path / "out"),
                                 "ephys": {"survey_dir": str(tmp_path / "s")}, "probes": {"P": {"onix_name": "ProbeA"}}}))
    assert status.run(f) == 0 and "add ephys.kilosort_dir" in capsys.readouterr().out


def test_relative_paths_are_read_from_the_config_folder(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    f = tmp_path / "configs" / "M06.yaml"
    f.write_text(yaml.safe_dump({"mouse": "M06", "output_dir": "../results/M06",
                                 "histology": {"brainreg_dir": "reg/M06"}, "probes": {"P": {"tracks": ["P"]}}}))
    monkeypatch.chdir("/")
    c = load_config(f)
    assert c.out == tmp_path / "results" / "M06" and c.brainreg_dir == tmp_path / "configs" / "reg" / "M06"


def test_dye_layer_is_found_in_napari():
    from pipeline.tracing import is_dye
    name = "903_261111_145953_25_25_ch02_chan_2_red (downsampled)"             # as the brainreg reader names it
    assert is_dye(name, "ds_sample_903_261111_145953_25_25_ch02_chan_2_red.tif") and is_dye(name, "*_red.tif")
    assert not is_dye("903_261111_145953_25_25_ch04_chan_4_blue (downsampled)", "*_red.tif") and not is_dye(name, None)
