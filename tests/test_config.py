"""Config checks: a wrong config must stop with a clear message, never run with a silent default."""

from pathlib import Path

import pytest
import yaml

from pipeline.config import DEFAULT_OUTPUT_ROOT, PipelineError, load_config

REPO = Path(__file__).resolve().parents[1]
GOOD = {
    "mouse": "M00",
    "histology": {"brainreg_dir": "/data/M00_allchannels"},
    "ephys": {"survey_dir": "/data/survey", "kilosort_dir": "/data/ks"},
    "probes": {
        "HIPP": {"tracks": ["a0", "a1"], "onix_name": "ProbeB", "no_signal_above_um": [3000, 3100]},
        "flex": {"tracks": ["f"]},
    },
}


def write(tmp_path, cfg):
    f = tmp_path / "M00.yaml"
    f.write_text(yaml.safe_dump(cfg))
    return f


def changed(**edits):
    """GOOD with some top-level or dotted keys replaced (value None = remove the key)."""
    cfg = yaml.safe_load(yaml.safe_dump(GOOD))
    for dotted, value in edits.items():
        *parents, key = dotted.split("__")
        d = cfg
        for p in parents:
            d = d[p]
        if value is None:
            d.pop(key)
        else:
            d[key] = value
    return cfg


def test_good_config(tmp_path):
    cfg = load_config(write(tmp_path, GOOD))
    assert cfg.mouse == "M00"
    assert cfg.out == DEFAULT_OUTPUT_ROOT / "M00"                      # default: one folder per mouse
    assert cfg.channel_table.name == "M00_channel_locations.csv"       # mouse id in the output name
    assert cfg.gui_yaml("HIPP").name == "M00_HIPP_gui.yaml"
    assert list(cfg.ephys_probes) == ["HIPP"]
    assert cfg.probes["flex"].has_ephys is False
    assert cfg.atlas == "allen_mouse_25um" and cfg.atlas_res_um == 25


def test_output_dir_from_config(tmp_path):
    cfg = load_config(write(tmp_path, changed(output_dir=str(tmp_path / "out"))))
    assert cfg.out == tmp_path / "out"


def test_output_on_unmounted_drive_is_refused(tmp_path):
    cfg = load_config(write(tmp_path, changed(output_dir="/Volumes/no_such_drive_xyz/probe_tracking/M00")))
    with pytest.raises(PipelineError, match="network drive /Volumes/no_such_drive_xyz is not mounted"):
        cfg.need_output_drive()
    load_config(write(tmp_path, changed(output_dir=str(tmp_path)))).need_output_drive()     # a local folder is fine


def test_example_and_repo_configs_load():
    for f in sorted((REPO / "configs").glob("*.yaml")):
        load_config(f)


@pytest.mark.parametrize("edits, message", [
    (dict(mouse=None), "missing required key"),
    (dict(mouse="M 01"), "may only contain"),
    (dict(mose="M00"), "unknown key"),
    (dict(histology__brainreg_dir=None), "missing required key"),
    (dict(histology__atlas="allen_mouse_100um"), "histology.atlas"),
    (dict(histology__voxel_um=[25, 25]), "voxel_um"),
    (dict(histology__brainreg="x"), "unknown key"),
    (dict(probes={}), "at least one probe"),
    (dict(probes__HIPP__tracks="a0"), "list of track names"),
    (dict(probes__HIPP__no_signal_above_um=[3000]), "one entry per track"),
    (dict(probes__HIPP__shank_notes=["x"]), "one entry per track"),
    (dict(probes__flex__tracks=["a0"]), "listed twice"),
    (dict(probes__flex__single_track_plane="horizontal"), "single_track_plane"),
    (dict(probes__flex__no_signal_above_um=[100]), "only makes sense"),
    (dict(probes__flex__onix_name="ProbeB"), "same onix_name"),
    (dict(probes__HIPP__onix_name=None, probes__HIPP__no_signal_above_um=None), "no probe has an onix_name"),
    (dict(ephys=None), "no 'ephys' section"),
    (dict(ephys__survey_dir=None), "missing required key"),
    (dict(layered_areas="MOs"), "layered_areas"),
    (dict(probes__flex__recording_config="/x.json"), "recording_config needs a probe with ephys"),
    (dict(histology=None, ephys=None), "'histology' section, an 'ephys' section, or both"),
    (dict(histology={}), "missing required key"),
    (dict(probes__flex__coronal_slice="abc"), "coronal_slice must be a whole number"),
    (dict(probes__HIPP__no_signal_above_um=[3000, "top"]), "must be numbers"),
    (dict(histology=None), "can only have onix_name"),
    (dict(histology=None, probes={"A": {"tracks": ["a"]}}), "missing required key"),
])
def test_bad_config_is_refused(tmp_path, edits, message):
    with pytest.raises(PipelineError, match=message):
        load_config(write(tmp_path, changed(**edits)))


def test_config_must_be_named_after_its_mouse(tmp_path):
    f = tmp_path / "M43.yaml"                               # a copy of another mouse's config, 'mouse' not changed
    f.write_text(yaml.safe_dump(GOOD))
    with pytest.raises(PipelineError, match=r"must be named after its mouse \(M00.yaml\)"):
        load_config(f)


def test_missing_and_invalid_file(tmp_path):
    with pytest.raises(PipelineError, match="Missing config file"):
        load_config(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("mouse: [unclosed")
    with pytest.raises(PipelineError, match="not valid YAML"):
        load_config(bad)
