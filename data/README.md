# Data statement (privacy)

**No raw patient data are included in this repository.**

- No videos, frames, or photographs of real eyes are stored or distributed.
- No medical records, names, or direct identifiers are included.
- Real-eye artifacts are limited to `results/real_predictions.csv`, which contains:
  - pseudonymous patient codes (`P001`–`P032`) that cannot be linked back to individuals without the private study key,
  - the measured eye side (`OD`/`OS`),
  - per-eye optical features (pupil diameter, brightness, working distance, gradient slope statistics),
  - the autorefractor spherical equivalent, and
  - model predictions.
- These are aggregate research features of the same kind published in the project manuscript/infographic, and they cannot be used to reconstruct or identify any person.
- The 13 base pupil images used by the photorefraction **simulator** are not distributed; users must supply their own base images (see `simulator/README.md`).
- Simulated data (`simulator/`) is fully synthetic and contains no patient information.

If you contributed data to this study and want any derived record removed, please open an issue in this repository.
