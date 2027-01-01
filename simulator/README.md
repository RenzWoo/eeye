# Simulated eccentric-photorefraction data generator

Creates a **balanced** synthetic dataset (myopia / near-emmetropic / hyperopia) from your simulator and the 14 real
base pupil images. Every simulated eye ("instance") is a short **5-frame sequence** in which the pupil size,
brightness, crescent strength, pupil position and glint position drift smoothly (never random per-frame jumps).
The aggregated metadata (mean and variance over the 5 frames) has the same columns as `GROUNDED_DATA.csv`.

> **Note for this public repository:** nothing under `simulator/` runs out of the box — by design (see `data/README.md`).
> You must supply **(1)** your own base pupil images, and **(2)** your own `GROUNDED_DATA.csv` of measured per-eye
> parameters (the generator samples realistic ranges from it and stops with a clear message if it is missing).
> Optionally **(3)** a `color_lut.npy` color lookup, which you can build with `extract_color_lut.py`.
> The study's dataset was generated from 13 base images with `--frames 10` (5,000 instances); the script default is 5 frames.

---

## Step-by-step (Windows PowerShell)

### Step 1 - Put the files in place
Use the folder that already holds your base images, for example `C:\Users\User\Documents\E-EYE\simulation`:

```
E-EYE\
    GROUNDED_DATA.csv              <- here, or in the simulation folder
    simulation\
        generate_data.py           <- this script
        1.png  3.png  4.png ... 15.png    <- the real base pupil images
        Eccentric photorefraction simulator.html   (not used by the script, may stay)
```
The script finds the images and the CSV by itself (it looks in the current folder, next to itself, in a `simulation`
subfolder, and one folder up for the CSV).

### Step 2 - Open PowerShell in that folder and activate your virtual environment
```powershell
cd C:\Users\User\Documents\E-EYE\simulation
.\.venv\Scripts\Activate.ps1          # skip if "(.venv)" already shows in the prompt
```
If PowerShell refuses to run the activation script:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and try again.

### Step 3 - Install the two libraries (once)
```powershell
pip install numpy opencv-python
```
(or `pip install -r requirements.txt`). Python 3.8 or newer is fine.

### Step 4 - Do a quick test run (about 20-40 seconds)
```powershell
python generate_data.py --per-class 20 --overwrite
```
This makes 20 instances per category = 60 instances = 300 images. You should see:
```
Reading base images ...
  base images: 14 files in C:\Users\User\Documents\E-EYE\simulation
20 instances x 3 categories x 5 frames = 300 images (14 base images, N workers) ...
Done in ... s -> simulation_output/  (60 rows in data.csv)
```
followed by a comparison table (see "Reading the report" below).

### Step 5 - Look at the result before the big run
Open `simulation_output\` and check:
1. Three folders (`myopia`, `near-emmetropic`, `hyperopia`) with **100 images each** (20 instances x 5 frames).
2. Open two or three `..._f1.png` to `..._f5.png` of one instance: they should look like the same eye moving slightly,
   with the crescent on the **top** for myopia and on the **bottom** for hyperopia.
3. Open `data.csv` in Excel: one row per instance. Open `frames.csv`: one row per image.

If the crescent side is the opposite of what your device does, add `--myopia-bright-side bottom` (see "Things to confirm", point 2).

### Step 6 - Run the full generation
```powershell
python generate_data.py --per-class 2000 --se-skew 2.2 --overwrite
```
`--per-class 2000` means **2000 instances per category**: 6000 instances x 5 frames = **30,000 images** (about 360 MB).
It reports progress and takes roughly 15 minutes on 4 CPU cores (about 35 images per second; more cores = faster).
If you meant 6000 images in total, use `--per-class 400`.

### Step 7 - Read the report printed at the end
```
column                    real median (IQR)        simulated median (IQR)     KS
pupil_diameter_mm_mean    12.47 (11.17-13.39)      12.26 (11.17-13.32)      0.06
...
```
`KS` is the distance between the real and the simulated distribution (0 = identical). Values up to about 0.15 are
good. **`gradient_slope_mean` will always show a large KS (about 0.5-0.6)**: your real eyes are almost all
bright-at-the-bottom (positive slope), while the balanced dataset deliberately contains near-zero and opposite slopes, and
with the default (myopia = top) the simulated myopia slopes are negative. The per-category
lines below the table show the mean slope for each category.

---

## What you get
```
simulation_output\
    myopia\            SIM_MYO_000001_f1.png ... _f5.png, SIM_MYO_000002_f1.png ...
    near-emmetropic\   SIM_EMM_...
    hyperopia\         SIM_HYP_...
    data.csv           one row per instance
    frames.csv         one row per image (turn off with --no-frame-csv)
```
**data.csv**
| column | meaning |
|---|---|
| participant_id, eye, instance_id, n_frames | like GROUNDED_DATA.csv. Every instance is its own simulated "participant"; the eye (OD/OS) is random and OS uses the mirrored base |
| working_distance_mm_mean | 225, as in the real data |
| pupil_diameter_mm_mean / _var | mean and sample variance (ddof = 1) over the frames |
| brightness_mean / _var | mean gray level inside the pupil |
| gradient_slope_mean / _var | straight-line fit of the row-averaged brightness over the pupil height, gray levels per pupil radius; **positive = brighter at the bottom** |
| category, se_diopters | the label: category and the simulated spherical equivalent |
| base_image | which real base picture the instance was built from |
| view | `canvas` or `tight` |
| frame_files | the 5 image paths, relative to `simulation_output`, separated by `;` |

The first 11 columns match `GROUNDED_DATA.csv`, so the two files can be stacked. All values are **measured on the finished
images**, not copied from the settings.

**frames.csv**: instance_id, frame, file, pupil_diameter_mm, brightness, gradient_slope, pupil_x_px, pupil_y_px,
glint_x_px, glint_y_px, zoom, crescent_strength (+ = bottom), exposure_gain. Use it to check the movement frame by frame.

## Using the data for training
* **Split train / validation by `base_image`**, never by frame or instance. There are only 14 bases, so the same eye
  textures would otherwise sit in both sets and inflate your results.
* Test on your **real** eyes (split by participant). Synthetic data cannot validate the model.
* `se_diopters` is the simulator's placeholder map, not a calibrated refraction. GROUNDED_DATA.csv has no labels to calibrate it.

## All options
| option | default | meaning |
|---|---|---|
| `--per-class N` | 100 | instances per category (each has `--frames` images) |
| `--frames K` | 5 | frames per instance |
| `--out DIR` | simulation_output | output folder |
| `--overwrite` | off | replace an existing output folder (otherwise the script stops) |
| `--seed S` | 0 | same seed = identical dataset |
| `--workers W` | CPU cores - 1 | parallel processes (each uses up to about 0.5 GB of memory) |
| `--bases DIR` | automatic | folder with the base pupil images |
| `--exclude-bases 12 7` | none | leave out bases by name (e.g. ones with heavy eyelid shadows) |
| `--grounded FILE` | GROUNDED_DATA.csv | real data used to draw realistic sizes, brightness and variances |
| `--view canvas` or `--view tight` | canvas | `canvas` = the simulator's 320x320 view; `tight` = pipeline-style tight pupil crops (about 50-95 px) |
| `--myopia-bright-side top` or `bottom` | top | side where the myopic crescent appears (hyperopia = the other side) |
| `--myopia-range -6 -0.5` | -6 -0.5 | SE range of the myopia category |
| `--emmetropic-range -0.5 0.5` | -0.5 0.5 | SE range of near-emmetropic |
| `--hyperopia-range 0.5 6` | 0.5 6 | SE range of hyperopia |
| `--se-skew X` | 1.0 | 1 = SE spread evenly; larger = milder errors more common. **2.2 matches the slope scale of your real eyes** |
| `--move-px P` | 2.0 | pupil movement over the frames (canvas px, standard deviation) |
| `--glint-range R` | 0.12 | how far the glint can travel (fraction of the pupil radius) |
| `--glint-move M` | 0.10 | glint movement over the frames (0-1 of its allowed area) |
| `--no-frame-csv` | off | do not write frames.csv |

## Troubleshooting
| message / problem | fix |
|---|---|
| `No usable base images in simulation/` | you have an old copy of the script: use the current `generate_data.py` (or add `--bases .`) |
| `Could not find GROUNDED_DATA.csv` | copy the file next to the script or give `--grounded C:\path\GROUNDED_DATA.csv` |
| `... already has files. Use --overwrite` | add `--overwrite`, or choose another `--out` |
| `No module named 'cv2'` / `numpy` | `pip install numpy opencv-python` (with the venv active) |
| computer slow or out of memory | use fewer workers: `--workers 2` |
| `BrokenProcessPool` or odd multiprocessing errors | try `--workers 1` (slower but simplest) |
| a run was interrupted | run again with `--overwrite` (partial output is replaced) |

## Things to confirm (assumptions I made)
1. **"Number of samples" = instances** (5 frames each), not single images.
2. **Myopia = crescent at the top** (as in your simulator and research). But 56 of the 59 real eyes in GROUNDED_DATA.csv are
   brighter at the bottom. If your data is myopia-heavy, then either the frames are vertically flipped relative to the theory,
   or the crescent side differs for your LED position. **Settle it with measured refraction**: if your myopic eyes have a
   positive `gradient_slope_mean`, the stored frames show myopia at the bottom and the generator must use
   `--myopia-bright-side bottom`, whatever the theory says, because the model learns from the frames as captured.
3. **Class boundaries** -0.5 / +0.5 D, and SE range -6 to +6.
4. **Metadata definitions** (brightness, slope, diameter) were inferred by matching your real frames; check them against your pipeline code.
5. Base images with eyelid clipping (for example #12) keep their eyelid edges; exclude them if they look wrong.
