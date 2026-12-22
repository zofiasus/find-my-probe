"""
Run one step of the pipeline for one mouse:

    python -m pipeline <step> <config.yaml> [options]
    python -m pipeline status [config.yaml]         where every mouse (or one) stands, and what to run next
    python -m pipeline gui                          the same in a window, with a Run button per step,
                                                    and a form that writes the config of a new mouse

Steps, in order (see README.md):
    register        0  register the brain to the Allen atlas (brainreg)
    trace           1  open napari with the mouse loaded, to trace or fix its tracks
    check-tracks    1  check the tracks traced in napari
    survey-qc       2  look at the probe survey and spike sorting before aligning
                       (the only step for a mouse without histology)
    gui-inputs      3  make the files the alignment GUI needs
                    4  align in the GUI (manual):  alignment-gui -y <file printed by gui-inputs>
    channel-table   5  Allen location and region of every channel  -> <mouse>_channel_locations.csv
    figures         6  figures of the aligned probes               -> figures/<mouse>_*.png
"""

import argparse
import contextlib
import sys
import time

from .config import PipelineError, load_config, remove_macos_sidecars


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["status", "gui", "register", "trace", "check-tracks", "survey-qc", "gui-inputs", "channel-table", "figures"])
    ap.add_argument("config", nargs="?", help="mouse config, e.g. configs/M00.yaml (status: leave out for every mouse)")
    ap.add_argument("--force", action="store_true", help="gui-inputs: redo conversions that already exist")
    ap.add_argument("--dry-run", action="store_true", help="register: only print the brainreg command")
    ap.add_argument("--per-shank", action="store_true", help="figures: also cut one section per shank")
    args = ap.parse_args(argv)
    if args.step == "status":
        from . import status
        return status.run(args.config)
    if args.step == "gui":
        from . import gui
        return gui.run()
    if args.config is None:
        ap.error(f"'{args.step}' needs the mouse config, e.g. configs/M00.yaml")
    t = time.time()
    cfg = None
    try:
        cfg = load_config(args.config)
        print(f"[{args.step}] mouse {cfg.mouse}  (config {cfg.path.name}, outputs in {cfg.out})", flush=True)
        cfg.need_output_drive()
        if args.step != "survey-qc":
            cfg.need_histology(args.step)
        if args.step == "register":
            from . import register
            register.run(cfg, dry_run=args.dry_run)
        elif args.step == "trace":
            from . import tracing
            tracing.run(cfg)
        elif args.step == "check-tracks":
            from . import tracks
            tracks.check(cfg)
        elif args.step == "survey-qc":
            from . import survey_qc
            survey_qc.run(cfg)
        elif args.step == "gui-inputs":
            from . import gui_inputs
            gui_inputs.run(cfg, force=args.force)
        elif args.step == "channel-table":
            from . import locations
            locations.channel_table(cfg)
        elif args.step == "figures":
            from . import figures
            figures.run(cfg, per_shank=args.per_shank)
    except PipelineError as e:
        print(f"\nERROR ({args.step}): {e}", file=sys.stderr)
        return 1
    except OSError as e:                                    # e.g. a network drive that lost its connection
        if not str(e.filename or "").startswith("/Volumes/"):
            raise
        print(f"\nERROR ({args.step}): lost the network drive while reading or writing {e.filename}\n  {e.strerror}. "
              "Reconnect the network drive and run the step again.", file=sys.stderr)
        return 1
    finally:
        if cfg is not None:                                 # also after a step that stopped half-way
            with contextlib.suppress(OSError):
                remove_macos_sidecars(cfg.out)
    print(f"[{args.step}] done in {time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
