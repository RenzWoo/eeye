# E-EYE

**Multi-Modal Refractive Error Estimation Using Short-Sequence Eccentric Photorefraction**

![E-EYE poster](figures/EEYE_POSTERS.png)

> **Research prototype — not a medical device.** The honest conclusion of this study is that the system is **not yet ready for screening**: with a specificity of only 8–17% at a |SE| > 0.50 D referral cutoff, it would flag nearly everyone, and no trained model was statistically distinguishable from simple baselines on our small real-world sample.

E-EYE is a low-cost prototype that estimates ocular refractive error (spherical equivalent, in diopters) from a short 3–5 second near-infrared video of the eye. A multimodal deep learning model fuses a temporal CNN branch over the 10 clearest video frames with an MLP branch over 7 hand-crafted optical features measured from those frames.

Built at the **University of Science and Technology of Southern Philippines (USTP), Department of Data Science** as a capstone research project targeting affordable vision screening in low-resource settings (UN SDG 3.8 and SDG 9.5).

---

## Table of Contents
- [How it works](#how-it-works)
- [Data](#data)
- [Methods](#methods)
- [Results](#results)
  - [Simulated test set](#simulated-test-set)
  - [Real eyes](#real-eyes)
  - [Model ranking](#model-ranking)
- [Limitations](#limitations)
- [Repository structure](#repository-structure)
- [Reproducing the results](#reproducing-the-results)
- [Citation](#citation)
- [License](#license)

## How it works

![Device schematic](figures/eeye_device_landscape_v3.png)

1. **Capture** — an 850 nm near-infrared LED is mounted off-axis (eccentric) relative to a NoIR camera, behind a light shield. The eye is positioned ~12.5 cm from the camera at a fixed working distance (225 mm). A Raspberry Pi 4 Model B captures a 3–5 s video.
2. **Frame selection** — the 10 clearest frames are selected from the video.
3. **Feature extraction** — 7 optical features are measured per eye: pupil diameter (mean, variance), pupil brightness (mean, variance), working distance (mean), and the photorefraction crescent gradient slope (mean, variance).
4. **Prediction** — a late-fusion network predicts the spherical equivalent (SE) in diopters:
   - **CNN branch**: the 10 frames (96×96, central crop) go through a `TimeDistributed` `MobileNetV3Small` encoder → `GlobalAveragePooling1D` → Dense 64 / BN / ReLU / Dropout 0.2.
   - **MLP branch**: the 7 standardized features go through a 64–32 MLP.
   - **Fusion head**: 128–64 dense head with MAE loss.

![Interface](figures/E-Eye_interface_figure.png)

## Data

| | Simulated (training) | Real (evaluation only) |
|---|---|---|
| Instances | 5,000 virtual eyes × 10 frames | 51 eyes from 28 patients |
| Source | Ray-optics photorefraction simulator applied to 13 base pupil images | Clinical near-infrared video captures |
| Classes | Myopia 3,500 / near-emmetropic 1,000 / hyperopia 500 | Myopia 35 / near-emmetropic 12 / hyperopia 4 |
| SE range | −6.0 to +4.0 D (rounded to 0.125 D) | −3.50 to +2.38 D |
| Split | Train 3,443 / Val 771 / Test 786 (test = held-out base images `12.png`, `14.png`) | Test-only (models never trained on real eyes) |

**Privacy:** no raw patient images, videos, or medical records are included in this repository. Real-data artifacts are limited to pseudonymous IDs (`P001`–`P032`) with per-eye optical features and predictions. The 13 base pupil images used by the simulator are user-supplied and not distributed here.

## Methods

- **Frame QC** — crescent gradient-slope QC: 31.8% of simulated frames pass (477/1,500 inspected; re-measured slope r = 0.936), 100% of real frames pass (496/496, r = 0.999, MAE 0.82 over 51 eyes).
- **Slope calibration** — linear fit on the simulated training split: **SE = −1.69 + 0.025 · slope** (real eyes: SE = −2.10 + 0.038 · slope).
- **Baselines** — (a) predict the mean training SE for everyone; (b) predict SE from the calibrated slope line.
- **Models** — MLP-only (7 features), CNN-only (10 frames), and CNN+MLP late fusion; backbone comparison includes MobileNetV3Small, EfficientNetB0, and a SimpleCNN.
- **Training recipe** — batch 16, 4 frozen epochs + 30 fine-tune epochs, patience 6, ReduceLROnPlateau patience 3, lr 1e-3 (fine-tune 1e-4), MAE loss, seed 42, IMG_SIZE 96, central crop rows 20:300, `log1p` on variance features, train-set standardization.
- **Evaluation** — MAE (D), % within ±0.50 D and ±1.00 D, bias and 95% limits of agreement, referral sensitivity/specificity/AUC at |SE| > 0.50 D; 2,000-replicate **patient-level bootstrap** for 95% CIs on real eyes; **nested leave-one-patient-out** (LOPO) for real-trained models.

## Results

### Simulated test set (n = 786, held-out base images)

| Model | MAE (D) | ±0.50 D | ±1.00 D | Bias (D) | 95% LoA | Sens % | Spec % |
|---|---|---|---|---|---|---|---|
| Baseline — mean train SE | 1.077 | 28.9 | 55.5 | −0.08 | [−2.80, +2.63] | 100.0 | 0.0 |
| Baseline — line on slope | 1.055 | 31.9 | 54.8 | −0.08 | [−2.68, +2.51] | 91.3 | 3.4 |
| MLP only (7 features) | 1.042 | 36.1 | 57.8 | +0.19 | [−2.47, +2.86] | 89.4 | 6.0 |
| CNN only | 1.040 | 36.0 | 58.7 | +0.04 | [−2.60, +2.68] | 93.6 | 3.4 |
| **CNN + MLP fusion (F7)** | **1.027** | 34.6 | 58.4 | +0.10 | [−2.50, +2.71] | 89.4 | 7.8 |

On purely simulated data the fusion model is best (MAE 1.03 D), but the margin over a two-parameter linear baseline is small.

### Real eyes (n = 51 eyes / 28 patients; models trained on simulation only)

| Model | MAE (D) [95% CI] | ±0.50 D % [CI] | ±1.00 D % | Sens % | Spec % | AUC |
|---|---|---|---|---|---|---|---|
| Baseline — mean train SE | 0.99 [0.73, 1.29] | 35 [20, 51] | 58.8 | 100 | 0 | 0.50 |
| Baseline — line on slope | 0.95 [0.73, 1.21] | 29 [17, 42] | 58.8 | 92 | 17 | 0.52 |
| MLP only (F7) | 0.95 [0.70, 1.21] | 39 [23, 55] | 60.8 | 97 | 8 | 0.61 |
| CNN only | 0.94 [0.69, 1.20] | 35 [20, 50] | 58.8 | 95 | 17 | 0.58 |
| **CNN + MLP fusion (F7)** | **0.96 [0.72, 1.23]** | 33 [20, 47] | 62.7 | 95 | 8 | 0.54 |

**Paired bootstrap vs fusion (all intervals contain 0 — no model is distinguishable):**

| Comparison | ΔMAE (fusion − other) [95% CI] |
|---|---|
| vs mean baseline | −0.028 [−0.163, +0.079] |
| vs slope-line baseline | +0.007 [−0.101, +0.123] |
| vs MLP only | +0.011 [−0.091, +0.117] |
| vs CNN only | +0.022 [−0.024, +0.066] |

MAE by condition (fusion): myopia (n=35) 0.94 D, near-emmetropic (n=12) 0.70 D, hyperopia (n=4) 1.94 D.

**Real-trained models (nested leave-one-patient-out, n=51):** ridge on 6 features is nominally best (MAE 0.91 D [0.69, 1.15], spec 25%), but **every real-trained model is statistically indistinguishable from its no-skill "mean of other patients" baseline** (MAE 1.02 D). Differences vs no-skill: −0.009 to −0.110 D, all CIs crossing 0.

![Simulated ablation](figures/result_sim_ablation.png)

![Real ablation](figures/result_real_ablation.png)

### Model ranking

Mean rank across MAE / ±0.50 D / referral AUC over 11 candidate models (see `results/ranking_all_models.csv`):

| # | Model | MAE (D) | ±0.50 D % | AUC |
|---|---|---|---|---|
| 1 | MLP only (F7) | 0.950 | 39.2 | 0.61 |
| 2 | Real ridge (6 features) | 0.914 | 35.3 | 0.54 |
| 3 | CNN only | 0.939 | 35.3 | 0.58 |
| 4 | Real fine-tuned CNN | 0.955 | 37.3 | 0.43 |
| 5 | Slope-line baseline | 0.954 | 29.4 | 0.52 |
| 6 | CNN + MLP fusion | 0.961 | 33.3 | 0.54 |

> The ranking is dominated by noise at n = 51 — treat it as descriptive, not as evidence of superiority. The full table is in `results/ranking_all_models.csv`.

![Ranking](figures/result_ranking.png)

## Limitations

We report these plainly, because screening tools must be held to a high bar:

1. **Not ready for screening.** Specificity is 8–17% at the |SE| > 0.50 D referral cutoff — the system would refer nearly everyone. Sensitivity (95–100%) is meaningless when specificity is near zero.
2. **No model beats simple baselines.** Paired bootstrap CIs on 51 real eyes include zero for every comparison. The apparent advantage of deep learning over a 2-parameter line fit is not demonstrated.
3. **Small, imbalanced real sample.** 51 eyes / 28 patients, only 4 hyperopic eyes; MAE in hyperopia (1.9 D) is roughly double the emmetropia/myopia MAE.
4. **Sphere only.** A single off-axis LED measures only the spherical equivalent (SE). Cylinder and axis cannot be recovered without additional lighting angles.
5. **Sim-to-real gap.** Feature distributions shift between simulation and real eyes (Kolmogorov–Smirnov distances up to 0.23 on gradient-slope variance; SE KS = 0.19), so simulation-trained performance does not transfer faithfully.
6. **Single device, single site, fixed working distance.** No test-retest, no multi-site, no pediatric data.

**Next step:** a second lighting angle (to enable cylinder/axis) evaluated on a larger, multi-site sample.

## Repository structure

```
e-eye/
├── README.md                  # this file
├── LICENSE                    # MIT
├── CITATION.cff               # citation metadata
├── requirements.txt
├── notebooks/
│   └── eeye_audit_and_evaluation.ipynb   # full audit + evaluation notebook (outputs cleared)
├── src/eeye/
│   ├── metrics.py             # MAE / ±D accuracy / LoA / sens / spec / AUC / bootstrap CIs
│   ├── qc.py                  # slope calibration baseline (fit + apply)
│   ├── models.py              # model + hyperparameter configuration
│   └── __init__.py
├── scripts/
│   ├── reproduce_results.py   # recompute every results table from shipped predictions
│   └── evaluate_predictions.py
├── results/                   # verified outputs (CSV / JSON) — the source of truth for all numbers
│   └── cache/                 # model prediction files (full/ = simulated test, real/ = LOPO out-of-fold)
├── figures/                   # charts, poster, device schematic, interface figure
├── simulator/                 # photorefraction data generator (needs user-supplied base images)
├── data/                      # privacy statement (no raw data in the repo)
├── docs/
│   └── results_guide.md       # what each results file contains
└── tests/                     # unit tests for metrics / QC (pure NumPy)
```

## Reproducing the results

All headline tables can be reproduced **without retraining** — from the shipped prediction files and this repo's code:

```bash
pip install -r requirements.txt   # numpy/pandas/sklearn suffice for the reproduce script
python scripts/reproduce_results.py
```

This recomputes the simulated-test, real-eye (with patient-level bootstrap CIs), paired-comparison, and ranking tables from:

- `results/cache/full/*_test_pred.npy` — model predictions on the 786-instance simulated test split
- `results/sim_split.csv` — train/val/test split with labels and features
- `results/real_predictions.csv` — pseudonymous real-eye features + all model predictions + autorefractor SE
- `results/cache/real/*_oof_pred.npy` — leave-one-patient-out predictions of the real-trained models

**Full retraining** (optional) requires TensorFlow and your own base pupil images:

1. Generate a simulated dataset: `python simulator/generate_data.py --total 5000 --frames 10 --out simulation_output` (see `simulator/README.md`).
2. Run the training notebook `notebooks/eeye_audit_and_evaluation.ipynb` end-to-end with `DATASET_FOLDER` pointed at your generated data.

## Citation

```bibtex
@software{eeye2026,
  title  = {E-EYE: Multi-Modal Refractive Error Estimation Using Short-Sequence Eccentric Photorefraction},
  author = {Alasan, Renzo Angelo A. and Dela Vega, Rod Vincent B. and Diones, Gem Nicole and Macalam, Kent John U. and Mallari, Roque Kyle M. and Mendoza, Monique Antonette R. and Tion, Cristobal},
  year   = {2026},
  url    = {https://github.com/RenzWoo/eeye},
  note   = {Research prototype; not a medical device. USTP Department of Data Science.},
  license = {MIT}
}
```

## License

Code is released under the [MIT License](LICENSE). Figures and documentation © the authors.

## Acknowledgments

- USTP Department of Data Science — project advising and infrastructure.
- The volunteer participants whose anonymized captures made the real-eye evaluation possible.
- The illustrative eye photograph used in the poster is credited to Psychonaught / Wikimedia Commons (Creative Commons).
