# EEG Real-Data Signal Hygiene & QC Analyzer

An interactive, cloud-deployed EEG preprocessing and spectral analysis tool built with **Python**, **MNE-Python**, and **Streamlit**. Runs directly on real **PhysioNet EEGBCI** recordings (Subject 1, Run 2 — 2 min eyes-closed rest, 64 channels, 160 Hz)[cite: 6].

🔗 **Live App:** [eeg-brainwave-analyzer](https://eeg-brainwave-analyzer-g6cyja8bftfiey7pomjgn7.streamlit.app/)

---

## Pipeline Overview

1. **Bandpass Filtering (1–40 Hz default):** Removes slow baseline drift (< 1 Hz) and high-frequency muscle/line noise (> 40 Hz) while preserving Delta, Theta, Alpha, Beta, and low Gamma bands[cite: 6].
2. **Optional Notch Filter (50/60 Hz):** Defaults to **OFF** when the high-cut cutoff is ≤ 45 Hz (since line noise is already attenuated by the bandpass roll-off), and can be toggled on manually if a spike appears in the PSD[cite: 6, 9, 12].
3. **Epoching & Peak-to-Peak Artifact Rejection:** Slices the signal into fixed 2-second non-overlapping epochs and drops windows exceeding the user-selected peak-to-peak amplitude threshold (µV)[cite: 5, 8]. Default threshold is set to `500 µV` based on this recording's distribution (338–548 µV range, median 462 µV).
4. **Step-by-Step QC & Visualization:**
   * Side-by-side **Power Spectral Density (PSD)** plots (Raw vs. Cleaned)[cite: 6, 12]
   * Stage-by-stage **signal range (µV)** and **% of epochs dropped/retained**
   * Tabbed waveform preview across **1. Raw → 2. Filtered → 3. Artifact-Rejected**[cite: 13, 14]
5. **Spectral Band Power:** Computes mean Alpha (8–12 Hz) and Beta (13–30 Hz) power from the cleaned epochs via MNE's PSD estimator[cite: 5, 15].

---

## Honest Limitations & Next Steps

* **No ICA yet:** Simple peak-to-peak thresholding drops entire 2-second epochs rather than isolating individual blink/muscle components (EOG/ECG) via Independent Component Analysis (ICA) or interpolating bad channels[cite: 8, 15]. ICA is intentionally deferred for now because automated ICA on free-tier cloud hosting is slow and typically requires human review of scalp topographies to avoid misclassifying brainwaves as artifacts.
* **Single default recording:** Currently demonstrates deterministic QC on one PhysioNet EEGBCI run; multi-subject/file upload support is a potential future step.

---

## Tech Stack
* Python, NumPy, Matplotlib
* MNE-Python (`mne.datasets.eegbci`, filtering, epoching, `compute_psd`)
* Streamlit (deployed on Streamlit Community Cloud)
