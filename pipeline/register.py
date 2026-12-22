"""
Step 0: register the brain to the Allen atlas with brainreg.

The background channel is warped onto the atlas (affine, then freeform, niftyreg). The other
channels are not used for the fit; they are moved with the same transform. Everything the command
needs comes from the 'histology' section of the mouse config.
"""

import os
import shlex
import subprocess
from pathlib import Path

from .config import PipelineError, need_dir


def _one_image(cfg, key, pattern):
    """The single file in raw_dir matching a name or glob pattern."""
    hits = sorted(h for h in cfg.raw_dir.glob(pattern) if not h.name.startswith("."))   # not macOS's hidden '._name' files
    if len(hits) != 1:
        raise PipelineError(
            f"histology.{key} = '{pattern}' matches {len(hits)} files in\n  {cfg.raw_dir}\n"
            f"  It must match exactly one. Files there: {sorted(p.name for p in cfg.raw_dir.iterdir())[:20]}")
    return hits[0]


def brainreg_command(cfg):
    for key in ("raw_dir", "background_image", "signal_image", "orientation"):
        if not getattr(cfg, key):
            raise PipelineError(f"{cfg.path.name}: histology.{key} is needed to register the brain.")
    need_dir(cfg.raw_dir, "folder with the raw downsampled stacks (histology.raw_dir)")
    background = _one_image(cfg, "background_image", cfg.background_image)
    extra = [_one_image(cfg, "signal_image", cfg.signal_image)]
    extra += [_one_image(cfg, "other_images", p) for p in cfg.other_images]
    return ["brainreg", str(background), str(cfg.brainreg_dir),
            "-v", *[str(v) for v in cfg.voxel_um], "--orientation", cfg.orientation,
            "--atlas", cfg.atlas, "-a", *[str(p) for p in extra]]


def niftyreg_env():
    """The environment to run brainreg in, so that its niftyreg programs start.

    brainreg uses the programs in CONDA_PREFIX/bin if they are there, else the ones it ships. Those
    are Intel builds that do not start on an Apple Silicon Mac, and no Python package has native
    ones: there they come from conda-forge, in a small conda environment called 'niftyreg'."""
    env = dict(os.environ)
    prefixes = [Path(env["CONDA_PREFIX"])] if env.get("CONDA_PREFIX") else []
    if env.get("CONDA_EXE"):                                 # <conda>/bin/conda -> <conda>/envs/niftyreg
        prefixes.append(Path(env["CONDA_EXE"]).parents[1] / "envs" / "niftyreg")
    for prefix in prefixes:
        if (prefix / "bin" / "reg_aladin").is_file():
            print(f"niftyreg programs from {prefix}")
            return {**env, "CONDA_PREFIX": str(prefix)}
    from brainreg.core.backend.niftyreg.niftyreg_binaries import get_binary   # imported here: slow to load
    try:
        starts = subprocess.run([str(get_binary("reg_aladin")), "--version"], capture_output=True).returncode == 0
    except OSError:
        starts = False
    if not starts:
        raise PipelineError(
            "The niftyreg programs that come with brainreg do not start on this computer (they are Intel "
            "builds; this is the case on Apple Silicon Macs).\n  Install the native ones once, with conda "
            "(the only part of the pipeline that needs it):\n    conda create -n niftyreg -c conda-forge niftyreg\n"
            "  Then run this step again; it finds them by itself.")
    return env


def run(cfg, dry_run=False):
    cmd = brainreg_command(cfg)
    print("brainreg command:\n  " + " ".join(shlex.quote(c) for c in cmd))
    if dry_run:
        return
    if cfg.brainreg_dir.exists() and any(cfg.brainreg_dir.iterdir()):
        raise PipelineError(
            f"The brainreg output folder already has files in it:\n  {cfg.brainreg_dir}\n"
            "  brainreg overwrites whatever is there (including traced tracks). "
            "Give a new folder in histology.brainreg_dir, or empty this one yourself.")
    env = niftyreg_env()
    try:
        subprocess.run(cmd, check=True, env=env)
    except FileNotFoundError:
        raise PipelineError("The 'brainreg' command was not found. Run the step in the pipeline's environment:\n"
                            f"  uv run python -m pipeline register {cfg.path}") from None
    except subprocess.CalledProcessError as e:
        raise PipelineError(f"brainreg failed (exit code {e.returncode}); see its messages above.") from None
    cfg.registered_background()
    cfg.registered_signal()
    print(f"registered: {cfg.brainreg_dir}\nNext: trace the shanks in napari (README step 1).")
