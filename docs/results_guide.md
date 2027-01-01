# Guide to the `results/` files

Every number quoted in the README and notebook can be traced to one of these files.
`scripts/reproduce_results.py` recomputes the headline tables directly from them.

| File | Contents |
|---|---|
| `ablation_sim.csv` | Simulated test split (n=786): MAE / ±0.50 D / ±1.00 D / bias / LoA / sens / spec per model, per run. |
| `ablation_real.csv` | Real eyes (n=51): same metrics for simulated-trained models evaluated on real eyes, with patient-bootstrap CIs and paired comparisons vs fusion. |
| `real_metrics.json` | Full real-eye metric dict per model (includes ±1.00 D %, AUC, confusion counts). |
| `real_trained_models.csv` | Nested leave-one-patient-out (LOPO) results for models trained/fine-tuned on real eyes, incl. diffs vs the no-skill baseline. |
| `ranking_all_models.csv` | Mean-rank table over MAE / ±0.50 D / AUC for all 11 candidate models. |
| `sim_vs_real_shift.csv` | Kolmogorov–Smirnov distances between simulated and real feature distributions. |
| `preprocessing.json` | Frame preprocessing parameters (crop 20:300, IMG_SIZE 96, log1p columns, scaler stats). |
| `ablation_manifest.json` | Which cache keys / models were used for each ablation run. |
| `real_predictions.csv` | Pseudonymous per-eye real data: features, autorefractor SE, condition, and one prediction column per model. |
| `splits.csv` | Original split artifact: instance id, base image, category, label and split (train/val/test) for the 5,000 simulated eyes. |
| `sim_split.csv` | Convenience merge of the split with the 7 optical features per simulated instance (what `scripts/reproduce_results.py` reads). |
| `cache/full/*_test_pred.npy` | Per-model predictions on the 786-instance simulated test split (order matches `splits.csv` where `split == "test"`). |
| `cache/real/*_oof_pred.npy` | Leave-one-patient-out predictions of the models trained/fine-tuned on real eyes (order matches `real_predictions.csv`). |

## Column naming in prediction files

Cache keys follow `<branch>__<backbone>__<features>__s<seed>__<hash>`:

- `mlp__MLP__F7__s42__0c6423_test_pred.npy` — MLP on 7 features
- `cnn__MobileNetV3Small__noF__s42__a5c213_test_pred.npy` — CNN frames only
- `fusion__MobileNetV3Small__F7__s42__c88e89_test_pred.npy` — CNN + MLP fusion (**the selected model**)
- `fusion__MobileNetV3Small__F5__…`, `fusion__EfficientNetB0__F7__…`, `fusion__SimpleCNN__F7__…` — backbone/feature ablations

`F7` = 7 structured features, `F5` = 5-feature variant, `noF` = frames only.
