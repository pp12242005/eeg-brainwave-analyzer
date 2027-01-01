# EEG Real-Data Signal Hygiene & QC Analyzer

A cloud-first Streamlit web app built with **MNE-Python** for rapid, zero-setup quality control on real human EEG recordings (PhysioNet EEGBCI dataset).

**Live App:** https://eeg-brainwave-analyzer-g6cyja8bftfiey7pomjgn7.streamlit.app

## What It Does
- **Real-world data ingestion:** Loads 64-channel PhysioNet EEGBCI (EDF+) resting-state EEG directly in the cloud (160 Hz, ~61 s).
- **Interactive filtering:** Applies configurable 1–40 Hz bandpass filtering and 50/60 Hz notch filtering with side-by-side Raw vs. Cleaned Power Spectral Density (PSD) comparison.
- **Automated epoch QC:** Segments recordings into 2-second epochs, displays the recording's actual peak-to-peak amplitude range (min / median / max µV), drops high-amplitude artifacts via a tunable threshold slider (50–500 µV), and reports **epochs kept**, **data retention (%)**, and **Alpha (8–12 Hz) / Beta (13–30 Hz)** band power shifts.

## Known Limitations
- Uses simple peak-to-peak amplitude thresholding (drops entire 2-second epochs on large spikes/blinks).
- Does not yet separate EOG/ECG artifacts via ICA or interpolate individual noisy channels.
- Band power delta compares `Epochs` PSD against continuous `Raw` PSD, which can differ in scaling depending on filter and windowing settings.
