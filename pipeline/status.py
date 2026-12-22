"""
Where every mouse stands:

    python -m pipeline status                      every mouse in configs/
    python -m pipeline status configs/M00.yaml     one mouse

Reads only. Each step that applies to the mouse is
    done    its results are there
    todo    not run yet (for 'align': a shank has no reference line)
    redo    it ran before the alignment was last saved, so its results are out of date
    ?       the network drive with its files is not mounted
and 'next' is the command of the first step that is not done.
"""

import shlex
from pathlib import Path

from .config import REPO, PipelineError, load_config, unmounted_drive


def _state(*paths):
    """('done' / 'todo' / '?', note): do all these files exist?"""
    drives = sorted({str(d) for p in paths if (d := unmounted_drive(p))})
    if drives:
        return "?", f"{', '.join(drives)} is not mounted"
    return ("done" if all(Path(p).exists() for p in paths) else "todo"), ""


def _alignment(cfg, probe):
    """One probe's saved alignment: (a shank still needs aligning, a line saying it per shank, time of the last save)."""
    from .locations import saved_lines                       # imported here: loads the atlas library (slow)

    folder = cfg.probe_dir(probe.name) / "gui_output"
    parts, newest, todo = [], 0.0, False
    for shank in range(len(probe.tracks)):
        try:
            feature, _, src = saved_lines(folder, shank, len(probe.tracks))
        except PipelineError:
            parts.append(f"shank {shank} not started")
            todo = True
            continue
        n = len(feature) - 2
        newest = max(newest, (folder / src).stat().st_mtime)
        todo |= n == 0
        parts.append(f"shank {shank} " + ("NOT ALIGNED (0 lines)" if n == 0 else
                                          f"{n} line{'s' if n > 1 else ''}" + ("" if src.startswith("prev") else ", not uploaded")))
    return todo, f"{probe.name}: " + "; ".join(parts), newest


def config_files():
    return sorted(f for f in (REPO / "configs").glob("[!.]*.yaml") if f.stem != "example")


def rows(cfg):
    """(step, state, note, command that runs it as a list of words) for every step that applies to this mouse."""
    try:
        config = cfg.path.relative_to(Path.cwd())
    except ValueError:
        config = cfg.path
    run = lambda step: ["python", "-m", "pipeline", step, str(config)]
    ephys = list(cfg.ephys_probes.values())
    hist = cfg.brainreg_dir is not None
    out = []
    if hist:
        out.append(("0 register", *_state(cfg.brainreg_dir / "downsampled_standard.tiff"), run("register")))
        names = [t for p in cfg.probes.values() for t in p.tracks]
        files = [[cfg.tracks_dir / f"{n}{ext}" for ext in (".points", ".npy", ".csv")] for n in names]
        state, note = _state(*sum(files, []))
        traced = sum(all(f.is_file() for f in fs) for fs in files)
        out.append(("1 trace in napari", state, note or f"{traced} of {len(names)} tracks traced"
                    + ("" if state == "done" else ": trace the rest in napari (README step 1), then run check-tracks"), run("trace")))
    if ephys and cfg.kilosort_dir:                           # survey-qc draws the sorting's tables
        out.append(("2 survey-qc", *_state(*(cfg.fig_dir / f"{cfg.mouse}_{p.name}_survey_qc.png" for p in ephys)), run("survey-qc")))
    elif ephys and not hist:                                 # nothing can run yet: say why
        out.append(("2 survey-qc", "todo", "the survey is not sorted yet: add ephys.kilosort_dir to the config", None))
    if ephys and hist:
        made = [cfg.probe_dir(p.name) / d / f for p in ephys
                for d, f in (("spike_sorting", "conversion_provenance.json"), ("processed_ephys", "survey_provenance.json"))]
        state, note = _state(*made, *(cfg.gui_yaml(p.name) for p in ephys))
        out.append(("3 gui-inputs", state, note, run("gui-inputs")))
        newest = 0.0
        if state == "done":
            for p in ephys:
                todo, note, saved = _alignment(cfg, p)
                newest = max(newest, saved)
                out.append(("4 align in the GUI", "todo" if todo else "done", note, ["alignment-gui", "-y", str(cfg.gui_yaml(p.name))]))
        else:
            out.append(("4 align in the GUI", state, "after gui-inputs", None))
        aligned = state == "done" and all(r[1] == "done" for r in out if r[0].startswith("4"))
        for step, result, command in (("5 channel-table", cfg.channel_table, run("channel-table")),
                                      ("6 figures", cfg.fig_dir / f"{cfg.mouse}_probe_alignment.png", run("figures"))):
            state, note = _state(result)
            if state == "done" and result.stat().st_mtime < newest:
                state, note = "redo", "made before the alignment was last saved"
            elif state == "todo" and not aligned:
                note = "after the alignment"
            out.append((step, state, note, command))
    elif hist:                                               # no ephys: the traced tracks are drawn as they are
        out.append(("6 figures", *_state(cfg.fig_dir / f"{cfg.mouse}_probe_alignment.png"), run("figures")))
    return out


def run(config=None):
    for f in [Path(config)] if config else config_files():
        try:
            cfg = load_config(f)
            steps = rows(cfg)
        except (PipelineError, OSError) as e:
            print(f"{f.name}\n  ERROR: {e}\n")
            continue
        print(f"{cfg.mouse}   results in {cfg.out}")
        width = max(len(s[0]) for s in steps)
        for step, state, note, _ in steps:
            print(f"  {state:4s}  {step:{width}s}  {note}".rstrip())
        todo = [s for s in steps if s[1] in ("todo", "redo") and s[3]]
        print(f"  next: {shlex.join(todo[0][3])}\n" if todo else "  nothing left to do\n" if all(s[1] == "done" for s in steps) else "")
    return 0
