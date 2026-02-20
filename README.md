# Microgrid EMS Simulation (PLC/SCADA-Compatible Rule-Based Scheme)

Reference implementation and synthetic benchmark for a lightweight, PLC/SCADA-compatible microgrid energy-management scheme that targets **ramp mitigation** while suppressing **battery micro-cycling**.

The simulation compares the **Proposed** rule engine against:
- **FBRL**: Filter-based reference shaping
- **RS**: Reactive smoothing
- **MPC**: Linear MPC-QP benchmark (CVXPY)
- **Oracle**: Perfect-information offline QP bound
- **NC**: No-control baseline

Outputs include:
- `ramp_cdf.pdf` – ramp-rate CDF (95th percentile marked)
- `soc_timeseries.pdf` – SOC time series

## Paper
This repository accompanies the manuscript:

**Ercan Erkalkan**, *A PLC/SCADA-compatible rule-based operating scheme for microgrids to reduce battery stress*.

(Use the final bibliographic entry/DOI as soon as available.)

## Quick start

### 1) Create an environment

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt
```

### 2) Run the simulation

```bash
python main.py
```

Console output prints a markdown-style results table (mean/std over 10 seeds), then saves the two PDF figures in the project root.

## Dependencies
- `numpy`, `pandas`, `matplotlib`
- `rainflow` (cycle counting)
- `cvxpy` + `osqp` (QP baselines)

See `requirements.txt`.

## Reproducibility notes
- Synthetic profiles are seed-controlled (`seed=0..9`).
- Sampling cadence is minute-level (`Ts = 1/60 h`).

## Project structure
- `main.py` – all controllers, metrics, simulation loop, and plotting
- `ramp_cdf.pdf`, `soc_timeseries.pdf` – example figures (re-generated on run)

## License
No license file is included in the original archive. Add the intended open-source license (e.g., MIT/BSD/Apache-2.0) before publishing publicly, or keep the repository private.

## How to publish on GitHub

```bash
git init
git add .
git commit -m "Initial commit: microgrid EMS simulation"

git branch -M main
# Replace URL with the new GitHub repository URL
git remote add origin https://github.com/<USER>/<REPO>.git

git push -u origin main
```
