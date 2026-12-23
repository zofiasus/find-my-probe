# Find my probe: histology → traced tracks → ephys alignment → channel locations

Finds where every recording channel of your probe sits in the Allen mouse atlas.

1. The brain is registered to the Allen atlas (brainreg).
2. Each shank's dye track is traced by hand (napari).
3. The traced track is aligned to the electrophysiology (IBL alignment GUI): the trace says *which
   path* the probe took, the ephys says *where along that path* each channel is.
4. The result is one table (channel → Allen coordinates and brain region) and figures.

![Every channel of a probe in the Allen atlas, coloured by area](docs/images/probe_alignment.png)

## Repo structure summary

| # | Step | How | Result |
|---|---|---|---|
| 0 | Register the brain to the Allen atlas | `register` | `histology.brainreg_dir` (registered images) |
| 1 | Trace each shank | `trace` opens napari; by hand, then `check-tracks` | `<brainreg_dir>/segmentation/atlas_space/tracks/` |
| 2 | Look at the recording before aligning | `survey-qc` or `notebooks/survey_qc.ipynb` | `figures/<mouse>_<probe>_survey_qc.png` |
| 3 | Make the files the alignment GUI needs | `gui-inputs` | `alignment/` |
| 4 | Align | alignment GUI, by hand | `alignment/<probe>/gui_output/` |
| 5 | Locate every channel | `channel-table` | `<mouse>_channel_locations.csv` / `.pqt` |
| 6 | Figures of the aligned probes | `figures` | `figures/<mouse>_probe_alignment.png`, `<mouse>_<probe>_section.png` |

Mice without ephys survey use steps 0, 1 and 6: the figures are then drawn from the traced tracks and labelled "trace only, not aligned".

## Setup (once)

Virtual environment made with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                         # once (and after the code changes): makes .venv with the exact versions in uv.lock
source .venv/bin/activate       # in every new terminal
```

Apple Silicon Macs only, step 0 only: brainreg's own niftyreg programs don't run on M-series Macs. Install native ones once with conda create -n niftyreg -c conda-forge niftyreg; register finds them automatically. No other step needs conda.

If your data is on a remote computer, mount the network drives so the paths are `/Volumes/...` on a Mac and a drive letter like `Z:/...` on Windows.

**Shank numbering.** We number shanks from 0 upwards, whereas the IBL GUI numbers from 1. This is seamlessly accounted for and translated.

So "shank 0" in a figure is `shank` 1 in the table and "shank 1" in the alignment GUI :)

## Using Command line

Every step command is structured like so:

```bash
python -m pipeline <step> configs/<MOUSE>.yaml
```
## Steps

### Make the mouse config

To 'create' a **new mouse**, copy [configs/example.yaml](configs/example.yaml)
to `configs/<MOUSE>.yaml` and fill it in; the example explains every key. 

Your mouse configs stay local and have the following:

- `mouse`: the id that goes into every output file name. The config file must be named after it (`M00.yaml` for `mouse: M00`).
- `output_dir`: where results go. If undeclared, results go to `outputs/<mouse>/` 
  in this folder.
- `histology`: path to the raw image stacks of brain slices (for step 0) and the path of the output for brainreg. If you don't have histology, leave it out, then only `survey-qc` (step 2) runs.
- `ephys`: the raw probe survey and its Kilosort sortings. Leave out for histology-only mice.
  `kilosort_dir` can be left out while the survey is not sorted (see step 2).
- `probes`: per probe, the names of its traced tracks (shank 0 first) and, if it has ephys, its
  name in the recording (`onix_name`) and, optionally, the channel configuration used for the
  experiment recordings (`recording_config`), so the chosen electrodes are marked in the table and figures.

Any unknown or missing values and formats in the config file raise an error with an explanation of what to change ;) 

### 0. Register the brain to the Allen atlas

```bash
python -m pipeline register configs/M00.yaml --dry-run    # only print the brainreg command
python -m pipeline register configs/M00.yaml              # run it (about 5 min)
```

The mouse Allen Brain atlas is used to align the brain (https://mouse.brain-map.org/static/atlas)

See BrainGlobe for an explanation of registration and later manual tracing (https://brainglobe.info/tutorials/tutorial-whole-brain-registration.html)

- `orientation` says where each axis of the raw stack *starts*: `psl` = first axis starts posterior, second superior, third left.
- brainreg overwrites its output folder, traced tracks included. `register` refuses to run if `histology.brainreg_dir` already has files in it: use a new folder for a new registration.
- The settings of the run are kept in `<brainreg_dir>/brainreg.json`.

### 1. Trace each shank in napari

EITHER
```bash
napari # to open the napari viewer
```
then **Plugins → Region/track segmentation**, click **Load project
(atlas space)**, choose the `brainreg_dir` you chose in the config.

OR 
```bash
python -m pipeline trace configs/M00.yaml 
```
which will open the correct file automatically

ON TRACING TRACKS:

1. Set each layer to a different colour, red, green and blue for example, and all to 'additive'. Adjust contrast and opacity limits so the dye that marks your probe is visible when scrolling through the stack.

2. **Track tracing → Add track**, and rename the layer to the track name you specified in the config. One track per shank.

3. With that layer selected, press `2` (add points) and click along the dye line **from the brain surface down to the tip!**. About 8-15 points; do not click the same spot twice.

4. Check the points in 3D (the 3D button at the bottom left). 

Repeat steps 2-4 for every shank.

5. **Trace tracks** (Summarise ticked, fit degree 3, 1000 spline points), and check the `_fit` line in 3D as well. Leave **Add surface points** off!: the top of the brain is usually squashed by the probe and the added point lands in the wrong place.

You can look at the tracks in 3D.

6. **Save** and then **To brainrender**. Close napari.

Then check that every track named in the config is there and complete:
```bash
python -m pipeline check-tracks configs/M00.yaml
```
It prints a summary of the tracing done, and warns if the tracks are not side by side in the order of the config, about 250 µm apart: then a track probably has the wrong name.

**Looking at the tracks again, or redoing one.** Load the project as described above.

- Select a track layer and press `2` to add points, `3` to select points (Backspace deletes them) and `4` to go back to moving the view.
- `python -m pipeline trace configs/M00.yaml ` copies the `tracks` folder to `tracks_backup/` before napari opens. If you open napari
  by hand, copy it yourself first: Save overwrites the old tracks.
- Then **Trace tracks**, **Save** and **To brainrender**, in that order, and run `check-tracks`. To brainrender only writes the lines of the last Trace tracks, so trace again after every change.
- For a probe with ephys, run `gui-inputs` again so the alignment GUI gets the new trace.

Shank numbering has to be consistent! Pls speak to the person that did the surgery to confirm the shank numbering.

### 2. Look at the recording before ephys aligning

```bash
python -m pipeline survey-qc configs/M00.yaml
```
or open [notebooks/survey_qc.ipynb](notebooks/survey_qc.ipynb). For each shank: LFP band power, AP noise, unit positions by Bombcell label and unit counts, against depth along the probe. Use it to see where there is signal at all and to pick candidate landmarks before opening the GUI.

![Survey QC: LFP band power, AP noise and units against depth, per shank](docs/images/survey_qc.png)

### 3. Make the alignment GUI inputs

```bash
python -m pipeline gui-inputs configs/M00.yaml
```

For each probe with ephys this writes, in `alignment/`:

- `<probe>/picks/`: the traced track of each shank (the clicked points, relative to bregma).
- `<probe>/spike_sorting/`: the Kilosort sortings of all shanks and banks as one probe.
- `<probe>/processed_ephys/`: AP noise and LFP spectra read from the raw survey (takes a few minutes).
- `<mouse>_<probe>_gui.yaml`: the session file for the GUI.

Conversions that already exist are skipped; `--force` redoes them.

This is designed for a probe survey that records a shank in two halves (bank A = lower, bank B = upper), one recording each. They are stacked into one virtual probe: channel = recording index × 384 + device channel.

### 4. Align in the GUI

```bash
alignment-gui -y <output>/alignment/M00_HIPP_gui.yaml    # one file per probe (not shank!)
```

The GUI counts shanks from 1: its "shank 1" is shank 0 in the figures and messages.

Save progress with Shift+S; **Upload** when a shank is done. See [How to align](#how-to-align).
Write down which lines you placed and why (e.g. in `<output>/notes/`) for future reference.

### 5. Channel table

```bash
python -m pipeline channel-table configs/M00.yaml
```

Applies the saved reference lines with the GUI's own code and writes
`<mouse>_channel_locations.csv` and `.pqt`, one row per channel:

| Column | Meaning |
|---|---|
| `mouse`, `probe`, `shank`, `bank` | shank 1 = first track in the config ("shank 0" in the figures; see [Setup](#setup-once)); bank A = lower, B = upper recording |
| `channel` | index in the converted ephys files |
| `lateral_um`, `axial_um` | site position on the probe; axial = µm above the tip |
| `ccf_ap_um`, `ccf_dv_um`, `ccf_ml_um` | **Allen CCF coordinates** (µm), as used by brainglobe, brainrender and napari |
| `hemisphere` | left / right, as brainglobe names the sides (the figures use the same) |
| `bregma_ml_um`, `bregma_ap_um`, `bregma_dv_um` | the same point relative to bregma, as the IBL atlas library and the alignment GUI give it. **That library names the sides the other way round: `bregma_ml_um` is positive in the hemisphere called left here.** Use `hemisphere` for the side. |
| `region_id`, `acronym`, `name` | Allen region, with cortical layer |
| `area`, `area_name` | the same without layers and small subdivisions |
| `division` | coarse division (Isocortex, HPF, TH, CNU, ...) |
| `area_color`, `acronym_color` | Allen atlas colours |
| `in_atlas_brain` | False where the point is outside the atlas brain |
| `signal_ok` | False above `no_signal_above_um`: the region there comes from the histology only |
| `alignment`, `n_lines` | per shank: `uploaded` (the GUI's Upload) or `in_progress` (Shift+S), and the number of reference lines. **0 lines = not aligned**: the channels are placed from the trace alone. The step warns, and the figures mark the shank in red |
| `in_recording` | True for the electrodes chosen in the probe's `recording_config` (the channel configuration json used for the experiment recordings); outlined in magenta in the figures |
| `spike_rate_hz` | Kilosort spikes/s (non-noise units) with their peak on this channel |
| `delta_power`, `theta_power`, `slow_gamma_power`, `mid_gamma_power`, `fast_gamma_power`, `ripple_power` | LFP power of the survey on this channel (µV²) in 1–4, 6–12, 30–50, 50–90, 90–150 and 150–250 Hz: Mains (50 Hz and its multiples, ±2 Hz) is left out |
| `lfp_rms_uV`, `ap_rms_uV` | LFP (< 300 Hz) and AP-band (300–6000 Hz, after common reference) rms of the survey on this channel |

### 6. Figures

```bash
python -m pipeline figures configs/M00.yaml              # add --per-shank for one section per shank too
```

- `<mouse>_probe_alignment.png` / `.pdf`: the brain in 3D with every channel coloured by area, and each probe drawn to scale with the area of every channel. Beside each probe is the ephys survey data, bands, and units if available.
- `<mouse>_<probe>_section.png`: the atlas and the histology cut along the plane of the probe, with the aligned shanks on top, and the same drawing of the probe.

If an electrode config file has been declared in the mouse config, electrodes chosen for the experiment recordings (`recording_config`) are shown as a magenta halo in the 3D view, outlined in magenta on the probe drawings.

![The atlas and the histology cut along the plane of the probe, with the aligned shanks](docs/images/section.png)

### Extra: A slice figure for one probe

```bash
python -m pipeline.slice_figure configs/M00.yaml --probe mPFC --areas ACA PL      # --shank 2 to pick the shank yourself
```
One coronal section of the imaged brain with the dye track, the named areas marked, and a small 3D view of all shanks of the probe. It writes a `.png` and `.svg`, and a `.txt` next to it that says exactly what is drawn.

## Using the GUI

Instead of using the CLI, you can do everything through the GUI. You do need to do the Setup step and activate the venv from the repo root:
```bash
source .venv/bin/activate 
```
Then open the GUI:
```bash
python -m pipeline gui
```
You can create a new mouse config, and then go through the steps by using the buttons, which will open the Napari and IBL GUI for you.

# Appendix

## Output folder structure

```
<output_dir>/                         default: outputs/<mouse>/
  <mouse>_channel_locations.csv/.pqt  the result
  <mouse>_track_locations.csv         probes without ephys only; tip = end of the trace (no IBL 200 µm offset)
  figures/                            probe_alignment, section, survey_qc, slice_figure/
  alignment/                          the GUI session (made by step 3)
    <probe>/gui_output/               your alignment!
```

Only `gui_output/` is manual work, so back it up. Everything else can be regenerated.

On a network drive macOS adds hidden `._name` files, which break the alignment GUI. Every step deletes them when it ends, so if the GUI won't open after you copied files by hand, just run any step (e.g. `check-tracks`) once.

## How to align

Read the GUI's own tutorial first: https://int-brain-lab.github.io/ibl-alignment-gui/ (method: Liu et al. 2021, *eNeuro*, doi:10.1523/ENEURO.0241-21.2021).

You place pairs of lines: one on a feature in the ephys (left), one on the brain boundary it belongs to (right). One pair shifts the track, two or more stretch it.

1. **Start from `original`** and look at every plot. Name 2–5 features before placing any line.
2. **Anchor on the most certain landmark first.** Best ones: white matter (quiet, few units), big changes in firing (e.g. thalamus vs hippocampus), and the brain surface where it's sharp.
3. **The top of a noise band is not the brain surface!** Under an implant, fluid above the brain is noisy too. Use the LFP power drop instead.
4. **Never align to the bank change** (3045 µm above the tip on a 4-shank probe): the two halves are separate recordings.
5. **The shanks are one rigid probe**, so the same landmark should need a similar shift on every shank.
6. **Check the scale factors.** Slightly above 1 is normal (fixed tissue shrinks); big jumps mean a wrong match.
7. Ideally someone else aligns too and you compare :)

What regions look like in the ephys:

| Region | Units | LFP |
|---|---|---|
| Outside brain | none | flat or noisy |
| Cortex | moderate, biggest in layer 5; layer 1 sparse | moderate to high |
| White matter | gap of 100–300 µm, few small units | lower |
| CA1 | thin dense band of big units | highest theta, ripples |
| Dentate gyrus | sparse | strong, dentate spikes |
| CA3 | bursty pyramidal band | strong |
| Thalamus | dense, high rates, bursty | lower than hippocampus |
| Reticular nucleus | high rate, fast spiking | |
| GPe | high tonic rate (30–60 Hz), large | |
| Striatum | many units, low rates, stripy | |

## What is supported

- **Histology**: any number of probes and shanks, incl. flexible electrodes (one track per probe).
- **Ephys**: Neuropixels 2.0 multi-shank surveys recorded with ONIX / Bonsai, sorted per shank and bank with Kilosort 4 + Bombcell. Other probes (e.g. 64-channel flex) need their own reader in `pipeline/survey.py` and `pipeline/kilosort.py`.
- **Survey only**: no histology? Then only `survey-qc` and the notebook run.
- IBL auto-alignment (ibleatools) was tried and gave unusable results, so it's not included.

## Code

```
pipeline/
  config.py       reads and checks the mouse config
  register.py     step 0
  tracing.py      step 1: napari with the mouse loaded (backs up tracks first)
  tracks.py       step 1 checks
  survey_qc.py    step 2
  gui_inputs.py   step 3 (uses kilosort.py, survey.py)
  locations.py    step 5
  figures.py      step 6
  slice_figure.py the extra slice figure
  status.py, gui.py, new_mouse.py   the GUI and its New mouse form
tests/            python -m pytest tests  (no network drives needed)
configs/          example.yaml + your mouse configs (not on git)
outputs/, local/  default results and your scratch files (not on git)
notebooks/        survey_qc.ipynb
```
