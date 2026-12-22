# Probe localisation: histology → traced tracks → ephys alignment → channel locations

Finds where every recording channel of a probe sits in the Allen mouse atlas.

1. The brain is registered to the Allen atlas (brainreg).
2. Each shank's dye track is traced by hand (napari).
3. The traced track is aligned to the electrophysiology (IBL alignment GUI): the trace says *which
   path* the probe took, the ephys says *where along that path* each channel is.
4. The result is one table (channel → Allen coordinates and brain region) and figures.

No mouse ids are hardcoded, so each mouse needs a config file, and every step command is

```bash
python -m pipeline <step> configs/<MOUSE>.yaml
```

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

To see where every mouse stands and what to run next:

```bash
python -m pipeline status                      # every mouse in configs/
python -m pipeline status configs/M00.yaml     # one mouse
```

It lists each step as `done`, `todo`, `redo` (it ran before the alignment was last saved) or `?`
(its drive is not mounted), the saved reference lines of every shank, and the next command. It
only reads.

The same in a small window, with a button for every step and the step's output below:

```bash
python -m pipeline gui
```

Pick a mouse on the left. On the trace row, Open starts napari with that mouse loaded (to look at,
fix or redo its tracks) and Check runs `check-tracks`; Open on an "align" row starts the alignment
GUI for that probe. A button runs the same command you would type; closing the window stops a step
that is still running. **New mouse** opens a form that writes the config of a new mouse (see below).

## Setup (once)

One environment for everything, made with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                         # once (and after the code changes): makes .venv with the exact versions in uv.lock
source .venv/bin/activate       # in every new terminal
```

Instead of activating, you can put `uv run` in front of any command below, e.g.
`uv run python -m pipeline survey-qc configs/M00.yaml`.

One step still needs conda on an Apple Silicon Mac: step 0 (register). brainreg calls the niftyreg
programs, the ones that come with it are Intel builds that do not start there, and native ones only
exist on conda-forge. Install them once; `register` then finds them by itself:

```bash
conda create -n niftyreg -c conda-forge niftyreg
```

The data can be on network drives (`/Volumes/...` on a Mac); mount them first. A step that needs
an unmounted drive stops and says which one needs to be mounted.

**Shank numbering.** The figures, the messages and the configs count shanks from 0 (a flexible
electrode has one shank: shank 0). What other tools read or write counts from 1 and is left that
way: the `shank` column of the tables (1–4), the alignment
GUI (`xyz_picks_shank1.json` and "shank 1" in its menu) and the survey sorting (`ProbeA_s1bot`).
So "shank 0" in a figure is `shank` 1 in the table and "shank 1" in the alignment GUI.

## The mouse config

Use **New mouse** in `python -m pipeline gui`, or copy [configs/example.yaml](configs/example.yaml)
to `configs/<MOUSE>.yaml` and fill it in; the example explains every key. Your mouse configs stay
on your computer: git ignores everything in `configs/` except the example, because they hold the
paths of your data. A relative path in a config is read from the `configs/` folder. In short:

- `mouse`: the id that goes into every output file name. The config file must be named after it
  (`M00.yaml` for `mouse: M00`), so a copied config cannot write into another mouse's results.
- `output_dir`: where results go, e.g. a shared drive. Leave it out to use `outputs/<mouse>/` in
  this folder (ignored by git).
- `histology`: the raw image stacks (for step 0) and the brainreg folder. Leave out for a mouse
  that is still alive: then only `survey-qc` (step 2) runs.
- `ephys`: the raw probe survey and its Kilosort sortings. Leave out for histology-only mice.
  `kilosort_dir` can be left out while the survey is not sorted (see step 3).
- `probes`: per probe, the names of its traced tracks (shank 0 first) and, if it has ephys, its
  name in the recording (`onix_name`) and, optionally, the channel configuration used for the
  experiment recordings (`recording_config`), so the chosen electrodes are marked in the table and figures.

A config with an unknown key, a missing key or a wrong value shows and error, with a message saying what
to fix. So is any step whose input files are missing or do not fit together.

## Steps

### 0. Register the brain to the Allen atlas

```bash
python -m pipeline register configs/M00.yaml --dry-run    # only print the brainreg command
python -m pipeline register configs/M00.yaml              # run it (about 5 min)
```

The background (autofluorescence) channel is warped onto the atlas, first with an overall (affine)
fit and then a finer local (freeform) warp, using niftyreg. The dye channel and any other channels
are not used for the fit; they are moved with exactly the same transform. Each channel is saved
both in sample space and in atlas space (`downsampled_standard*.tiff`).

- `orientation` says where each axis of the raw stack *starts*: `psl` = first axis starts
  posterior, second superior, third left.
- brainreg overwrites its output folder, traced tracks included. `register` refuses to run if
  `histology.brainreg_dir` already has files in it: use a new folder for a new registration.
- The settings of the run are kept in `<brainreg_dir>/brainreg.json`.

### 1. Trace each shank in napari

```bash
python -m pipeline trace configs/M00.yaml      # or Open on the trace row of python -m pipeline gui
```

This opens napari with the mouse's registered brain (atlas space), the track tracing tool and the
tracks saved before, each as a layer with its name. The dye channel is shown in red. Saved tracks
start in "move camera" mode, so a click does not add a point by accident. Before napari opens, the
saved tracks are copied to `tracks_backup/<date_time>/` next to the `tracks` folder, because Save
overwrites them (no copy if nothing changed since the last one).

To do the same by hand: run `napari`, then **Plugins → Region/track segmentation**, **Load project
(atlas space)**, choose the `brainreg_dir`, and set the dye layer to red, blending additive.

1. Adjust the contrast limits and opacity of the layers until the dye track is clear.
2. **Track tracing → Add track**, and rename the layer to the track name in the config
   (e.g. `HIPP_shank0`; the New mouse form names them `<probe>_shank0`, ...). One track per shank.
3. With that layer selected, press `2` (add points) and click along the dye line **from the brain
   surface down to the tip**. Always move deeper. About 8-15 points; do not click the same spot
   twice. If the shank crosses slices, carry on in the next slice from the depth where you stopped.
4. Check the points in 3D (the 3D button at the bottom left). Repeat for every shank.
5. **Trace tracks** (Summarise ticked, fit degree 3, 1000 spline points), and check the `_fit` line
   in 3D as well. Leave **Add surface points** off: the top of the brain is squashed and the added point
   lands in the wrong place.
6. **Save** and **To brainrender**.

Then check that every track named in the config is there and complete:

```bash
python -m pipeline check-tracks configs/M00.yaml
```

It prints the number of points, the length and the first and last region of every track, and for a
probe with several shanks the distance from each track to the next. It warns if the tracks are not
side by side in the order of the config, about 250 µm apart: then a track probably has the wrong name.
It stops if a track's fitted line does not belong to its clicked points (traced again, but not exported).

**Looking at the tracks again, or redoing one.** Load the project as in 1: every saved track comes
back as a points layer with its name.

- A loaded track layer is in "add points" mode, so a click adds a point. Press `4` (move camera)
  before you look around.
- The line is fitted through the points **in the order they were clicked**. Moving a point (`3`,
  then drag it) or deleting one (`3`, click it, Backspace) is fine. Do not add a point in the middle
  of an existing track: it is joined on after the tip. To redo a track, select its layer, press
  Cmd+A and Backspace, then `2` and click it again from the surface to the tip.
- `trace` copies the `tracks` folder to `tracks_backup/` before napari opens. If you open napari
  by hand, copy it yourself first: Save overwrites it.
- Then **Trace tracks**, **Save** and **To brainrender**, in that order, and run `check-tracks`.
  To brainrender only writes the lines of the last Trace tracks, so trace again after every change.
- For a probe with ephys, run `gui-inputs` again so the alignment GUI gets the new trace. If the
  shank was already aligned it stops, because the reference lines were placed on the old trace
  (see step 3).

Shank numbering has to be consistent! Pls speak to the person that did the surgery to confirm the shank numbering.

### 2. Look at the recording before aligning

```bash
python -m pipeline survey-qc configs/M00.yaml
```

or open [notebooks/survey_qc.ipynb](notebooks/survey_qc.ipynb). For each shank: LFP band power,
AP noise, unit positions by Bombcell label and unit counts, against depth along the probe. Use it
to see where there is signal at all and to pick candidate landmarks before opening the GUI.
A table of an upper bank that holds the depths of the lower bank is left out with a warning (seen
where a sorting failed).

### 3. Make the alignment GUI inputs

```bash
python -m pipeline gui-inputs configs/M00.yaml
```

For each probe with ephys this writes, in `alignment/`:

- `<probe>/picks/`: the traced track of each shank (the clicked points, relative to bregma).
- `<probe>/spike_sorting/`: the Kilosort sortings of all shanks and banks as one probe.
- `<probe>/processed_ephys/`: AP noise and LFP spectra read from the raw survey (a few minutes).
- `<mouse>_<probe>_gui.yaml`: the session file for the GUI.

Conversions that already exist are skipped; `--force` redoes them. Nothing is written to the raw
data or sorting folders.

A recording without units is kept, without units. The step says which of two things happened:
"the sorting found no units", or a **WARNING that the sorting FAILED** (the sorter stopped with an
error). A failed one has to be sorted again before its part of the shank shows any units.

**A survey that is not sorted yet.** Leave `kilosort_dir` out of the `ephys` section. `gui-inputs`
then writes `spike_sorting/` with the site positions and no units, and the GUI shows the LFP
spectrum and the AP noise only. That is enough for landmarks read from the LFP and the noise (the
brain surface, for example), but there are no unit plots to check them against. `survey-qc` is
left out, because it draws the tables of the sorting; the unit column of the channel table is 0
and the figures show no units. When the sorting arrives, add `kilosort_dir` and run `gui-inputs`
again: the units are added and the saved alignment is kept.

If you later change `onix_name`, `survey_dir` or `kilosort_dir` in the config, the old conversion
and the alignment made on it no longer belong to the config. `gui-inputs`, `channel-table` and
`figures` then stop and tell you to move the probe's folder away and start that probe again.
The same goes for a shank that is traced again after it was aligned: `gui-inputs` stops instead of
putting the new trace under the old reference lines.

A probe survey records each shank in two halves (bank A = lower, bank B = upper), one recording
each. They are stacked into one virtual probe: channel = recording index × 384 + device channel.

### 4. Align in the GUI

```bash
alignment-gui -y <output>/alignment/M00_HIPP_gui.yaml     # one probe per file; the path is printed by step 3
```

The GUI counts shanks from 1: its "shank 1" is shank 0 in the figures and messages.

Save progress with Shift+S; **Upload** when a shank is done. See [How to align](#how-to-align).
Write down which lines you placed and why (e.g. in `<output>/notes/`), and if part of a shank has
no neural signal, put the depth in `no_signal_above_um` in the config.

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

The newest saved alignment of each shank is used (uploaded, or in progress with Shift+S), and the
step prints which file it took.

### 6. Figures

```bash
python -m pipeline figures configs/M00.yaml              # add --per-shank for one section per shank too
```

- `<mouse>_probe_alignment.png` / `.pdf`: the brain in 3D with every channel coloured by area, and
  each probe drawn to scale with the area of every channel.
  Hatched = no neural signal; dashed = outside the atlas brain.
- `<mouse>_<probe>_section.png`: the atlas and the histology cut along the plane of the probe, with
  the aligned shanks on top, and the same drawing of the probe.

Next to each shank of a probe with ephys, the drawing of the probe shows what the survey found:

- **LFP bands**: one colour strip per band (delta 1–4, theta 6–12, gamma 30–50, ripple 150–250 Hz),
  dark = low, yellow = high. Each band has its own log scale, from the 2nd to the 98th percentile
  of its values on that probe, so the shanks of a probe compare. The other bands and the LFP / AP
  rms are in the channel table; `BANDS_SHOWN` at the top of `pipeline/figures.py` picks what is drawn.
- **Units**: every unit of the survey sorting at its depth. Size = spike amplitude, colour =
  quality (Bombcell: green = single unit, blue = multi-unit, orange = non-somatic; noise is left
  out), position across the lane = firing rate (0.05 to 100 Hz, log).
- The dotted line is the bank change. The two halves of a shank are separate recordings, so a step
  in the bands there is not anatomy.

Use the bands and units to judge
the alignment: do theta, ripple power and the bands of units sit in the areas where they should?

For a probe with ephys this step first makes the channel table again (step 5, a few seconds), so
the figures always show the newest saved alignment and the current config. For a probe without
ephys it draws the traced track. Electrodes chosen for the experiment recordings
(`recording_config`) are shown as a magenta halo in the 3D view, outlined in magenta on the probe drawings, with an arrow where only a
few electrodes sit on their own, and drawn with a black casing on the sections.

### A slice figure for one probe (optional)

```
python -m pipeline.slice_figure configs/M00.yaml --probe mPFC --areas ACA PL      # --shank 2 to pick the shank yourself
```

One coronal section of the imaged brain with the dye track, the named areas marked, and a small 3D
view of all shanks of the probe. It writes `figures/slice_figure/<mouse>_<probe>_slice.png`, a
`.txt` next to it that says exactly what is drawn, and a `.svg` of the same figure for editing: the area
blobs, the labels and the scale bar are vector objects, the section, the dye and the 3D view are
embedded pictures. Everything is data:

- The section is one physical section (25 µm), not warped to the atlas. It is the first section of
  the shank that has the most track inside the areas (printed for every shank when you run it).
- The dye is the signal channel above the level of the other hemisphere. A shank leans from front
  to back, so the dye is the maximum over the few sections it needs to cross the areas.
- The areas are the atlas as brainreg registered it to this brain, on the probe's side only. They
  are drawn as lighter blobs: the outlines are rounded (`BLOB_UM` at the top of the file), and the
  `.txt` says how much of each area its blob covers.
- The scale bar measures the brain as imaged, which can differ from the atlas by several percent.
- In the 3D view each shank is a straight line fitted to its traced track, drawn wider than a real shank.

## Output folder

```
<output_dir>/                         default: outputs/<mouse>/ in this folder
  <mouse>_channel_locations.csv       the result
  <mouse>_channel_locations.pqt
  <mouse>_track_locations.csv         only for probes without ephys; axial_um = µm above the tip, and the
                                      tip is the end of the trace (the IBL 200 µm tip offset is not used)
  figures/
    <mouse>_probe_alignment.png / .pdf
    <mouse>_<probe>_section.png       with --per-shank also <mouse>_<probe>_shank<N>_section.png
    <mouse>_<probe>_survey_qc.png
    slice_figure/                     optional slice figure (.png, .svg) and its .txt (see step 6)
  alignment/                          GUI session: inputs made by step 3, and your alignment
    <mouse>_<probe>_gui.yaml
    histology/                        links to the registered images
    <probe>/picks/  spike_sorting/  processed_ephys/
    <probe>/gui_output/               reference lines and channel locations saved by the GUI
```

`alignment/<probe>/gui_output/` holds the manual work (the reference lines). Everything else can
be regenerated.

On a network drive macOS writes a hidden `._name` file next to every file it creates. The alignment
GUI takes those for data and fails to open the session, so every step deletes them from the mouse's
output folder when it ends. If the GUI does not open after you copied files there by hand, run any
step (e.g. `check-tracks`) once.

## How to align

Resources: the GUI's own tutorial and explanation of the fit at
https://int-brain-lab.github.io/ibl-alignment-gui/ (Tutorials → Your first alignment; Explanation
→ How alignment works). The method is Liu et al. 2021, *eNeuro* 8(6), doi:10.1523/ENEURO.0241-21.2021.

You place pairs of lines: one on a feature in the ephys (left), one on the brain boundary it
belongs to (right). One pair shifts the whole track; two or more stretch it between them.

1. **Start from `original`** and look at every plot first. Write down 2–5 features you can name
   before placing any line.
2. **Anchor on the most certain landmark first**, then add stretch pairs. Best landmarks, in order:
   white matter (quiet bands, few or no units); big changes in firing (e.g. thalamus against
   hippocampus or striatum); the brain surface, but only where it is sharp. Layers inside a region
   (CA1 pyramidal layer, cortical layer 5) go to the middle of the region, not to a boundary.
   **The top of a noise band is not the brain surface.** Under a chronic implant, fluid or tissue
   above the brain also carries noise. If the surface lies above the bank change (see 6), do not
   read it from units or AP noise: both can change there with the recording. Read it from LFP
   power, which stays at the brain's level and then drops by several dB (that drop was
   150–270 µm below the top of the noise band in one mPFC recording). Check that the surface climbs from shank to shank
   about as much as the tracks say it should (see 5).
3. **Only use features you can name.** Usually 2–5 pairs per shank are enough.
4. **Check the scale factors.** Fixed tissue shrinks, so a little above 1 is expected. Large
   factors, or very different factors in neighbouring blocks, usually mean a wrong match.
5. **The shanks are one rigid probe.** The same landmark should need a similar shift on every
   shank. If one shank needs a very different shift, recheck its lines or its trace.
6. **Never align to the bank change.** The lower and upper half of each shank were recorded
   minutes apart, so a step in LFP, noise or unit count half-way up the probe (3045 µm above the
   tip on a 4-shank probe) is a change of recording.
7. Ideally a second person aligns independently and you compare.

What regions look like in the ephys:

| Region | Units / firing | Amplitude | LFP |
|---|---|---|---|
| Outside brain | none | none | flat or noisy |
| Cortex | moderate, everywhere; layer 1 sparse | biggest units in layer 5 | moderate to high |
| White matter (cc, cing, alv, fi, int, act, fa) | gap of 100–300 µm with few or no units | small | lower |
| CA1 | thin dense band of big units below the alveus; quiet radiatum below | high at the pyramidal layer | highest theta; ripples at the pyramidal layer |
| Dentate gyrus | sparse | low to moderate | strong, dentate spikes |
| CA3 | pyramidal band, bursty | high | strong |
| Thalamus | dense, high rates, bursty | moderate to high | lower than hippocampus |
| Reticular nucleus | high rate, fast spiking | moderate | |
| Globus pallidus (GPe) | high tonic rate (30–60 Hz) | large | |
| Striatum | many units but low rates, looks sparse; fibre bundles make stripes | moderate | |

Landmarks from Liu et al. 2021 (Table 2): brain surface or ventricle = no spiking and reduced LFP
power; fibre tract = reduced activity and smaller spikes than cortex; CA1 pyramidal layer = higher
activity and larger spikes than the rest of the hippocampus, LFP phase inversion; hippocampus to
thalamus = higher activity and spike amplitude in thalamus.

## What is supported

- **Histology**: any number of probes and shanks, including flexible electrodes (one shank each:
  one probe entry with one track).
- **Ephys alignment**: Neuropixels 2.0 multi-shank probe surveys recorded with ONIX / Bonsai as
  one folder per recording, sorted per shank and bank with Kilosort 4 plus SpikeInterface
  analyzers with Bombcell labels. Two raw layouts are read: channel map `NN_Shank-S_Bank-B.json`
  and `.arrow` files inside each `NeuropixelsV2` folder, and the early surveys with the channel
  maps next to the recording folders and `..._AmplifierData_0.bin` files.
  A shank and bank without units (none found, or the sorting failed) is kept. Other recordings
  (64-channel flexible probes) are refused with a message; they need their own reader in
  `pipeline/survey.py` and `pipeline/kilosort.py`.
- **Survey only**: a mouse without histology can have a config with just `ephys` and `probes`;
  `survey-qc` and the notebook work, every other step says that the histology is missing.
- The IBL region decoders and auto-alignment (ibleatools) were tried on these surveys and gave
  unusable results, so they are not part of the pipeline.

## Code

```
pipeline/
  config.py       read and check the mouse config; output paths
  register.py     step 0
  tracing.py      step 1: open napari with a mouse loaded (backs up the saved tracks first)
  tracks.py       step 1 checks; reading the traced tracks
  survey_qc.py    step 2
  gui_inputs.py   step 3 (uses kilosort.py and survey.py)
  locations.py    step 5; track table for probes without ephys
  figures.py      step 6
  status.py       where each mouse stands
  gui.py          the same in a window, with a button per step and the New mouse form
  new_mouse.py    writes the config of a new mouse (used by the form)
  slice_figure.py optional presentation figure of one probe
tests/            python -m pytest tests     (no network drives needed)
configs/          example.yaml; your own mouse configs (not committed to git)
outputs/          default results folder (not committed)
local/            your own scratch notebooks and files (not committed)
notebooks/        survey_qc.ipynb
pyproject.toml    what the environment needs;  uv.lock  the exact versions (made by uv, do not edit)
```
