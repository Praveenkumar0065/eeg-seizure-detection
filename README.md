# AI-Based Epileptic Seizure Detection Using EEG Signals

A patient-independent **Stage 1** PyTorch pipeline for epileptic seizure detection on the **TUH EEG Seizure Corpus (TUSZ)**, with heterogeneous montage harmonization, artifact rejection, channel selection comparison (**Mutual Information**, **mRMR**, **Random Forest**), and strict anti-leakage evaluation across channel budgets `K = 1, 3, 5, 10, all`.

## Architecture

- **Channel Harmonization (`src/data/harmonization.py`)**: Maps TUSZ montage labels (`EEG FP1-REF`, `EEG T7-LE`, etc.) onto a canonical 19-channel 10-20 montage (`FP1..PZ`) with missing-channel masking.
- **Preprocessing & Artifact Handling (`src/preprocessing/eeg_preprocess.py`)**: Zero-phase Butterworth bandpass (`0.5–45 Hz`), IIR notch filter (`60 Hz`), sliding-window segmentation (`4s` window, `2s` stride), amplitude & kurtosis artifact rejection, and per-window z-score normalization.
- **Patient-Independent Splitting (`src/data/splits.py`)**: Uses `GroupShuffleSplit` keyed by `patient_id` with explicit disjoint-patient assertions (`train ∩ val ∩ test == ∅`), keeping the test set untouched until final evaluation.
- **Feature Extraction & Selection (`src/features/`)**: Extracts 11 time-domain and Welch spectral bandpower/entropy features per channel strictly on the training fold, comparing **Mutual Information**, **mRMR**, and **Random Forest** feature importance.
- **Frozen Stage 1 Model (`src/models/stage1_detector.py`)**: Fixed `1D-CNN + BiGRU` detector evaluated at `K = 1, 3, 5, 10, all` reporting **Sensitivity**, **Specificity**, **F1-score**, **ROC-AUC**, and **PR-AUC**.
- **Future Stage 2 Extension (`src/models/stage2_multiview_stub.py`)**: Reserved interface for post-Stage-1 multi-view EEG learning and seizure localization.

## Setup & Local Execution

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Run Tests
```bash
pytest -v
```

### Run Stage 1 Experiment (Offline Synthetic TUSZ Mode)
```bash
python -m src.train_eval --config configs/stage1_config.json --output outputs/stage1_results.json
```

### Run Stage 1 Experiment on Local TUSZ EDF Corpus
```bash
python -m src.train_eval --config configs/stage1_config.json --tusz-dir /path/to/tusz/edf --output outputs/tusz_results.json
```

## Limitations & Future Improvements
- **TUSZ Dataset Access**: The TUH EEG Seizure Corpus requires registration/approval with Temple University (`isip.piconepress.com`) and is not bundled in this repository. Offline tests and benchmarks use synthetic TUSZ-compatible multi-patient EEG recordings.
- **Future Work (Stage 2)**: Multi-view waveform + spectral topomap fusion and channel-level seizure localization once Stage 1 TUSZ benchmarks are completed.
