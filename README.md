# 🧠 Interactive EEG Brainwave Analyzer (Real Human Data)

A computational neuroscience proof-of-work project that loads real 64-channel human EEG recordings from the **PhysioNet EEGBCI dataset** via `mne-python`, filters out noise and power-line hum, and visualizes **Power Spectral Density (PSD)** across **Eyes Open** vs. **Eyes Closed** resting states. Built with Python, MNE, NumPy, SciPy, Matplotlib, and Streamlit.

**Live Demo:** [Launch the Interactive EEG Analyzer](https://eeg-brainwave-analyzer-g6cyja8bftfiey7pomjgn7.streamlit.app/)

## What You Can Do
- Select any subject (`1–109`) from the PhysioNet EEGBCI Motor Imagery dataset.
- Switch between **Run 1 (Eyes Open)** and **Run 2 (Eyes Closed)** on occipital channel **`Oz`** to observe the classic **Alpha wave (8–12 Hz)** jump over the visual cortex.
- Adjust the **High-Pass**, **Low-Pass**, and **Notch (50/60 Hz)** filters in real time to clean slow drift, muscle artifacts, and power-line hum.
- Compare band power readouts across **Delta (1–4 Hz)**, **Theta (4–8 Hz)**, **Alpha (8–12 Hz)**, and **Beta (13–30 Hz)**.

## Signal Processing Pipeline
1. **Load Data:** Automatically fetches raw `.edf` recordings from PhysioNet via `mne.datasets.eegbci.load_data()`.
2. **Filter:** Applies a zero-phase bandpass filter (`1–45 Hz` default) and a notch filter (`60 Hz` US power line noise).
3. **Spectral Analysis:** Computes Welch's Power Spectral Density (PSD) and integrates band power in µV².

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
