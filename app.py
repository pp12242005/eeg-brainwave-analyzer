import streamlit as st
import mne
from mne.datasets import eegbci
import matplotlib.pyplot as plt

st.set_page_config(page_title="EEG Real-Data QC Analyzer", layout="wide")
st.title("EEG Real-Data Signal Hygiene & QC")
st.caption("Dataset: PhysioNet EEGBCI (Subject 1, Run 2 — 2 min eyes-closed rest)")

@st.cache_resource(show_spinner="Downloading real PhysioNet EDF recording...")
def load_real_eeg(subject=1, run=2):
    # Downloads ~2MB EDF once and caches it on Streamlit Cloud
    paths = eegbci.load_data(subjects=subject, runs=run, update_path=False, verbose=False)
    raw = mne.io.read_raw_edf(paths[0], preload=True, verbose=False)
    eegbci.standardize(raw)
    raw.set_montage("standard_1005", verbose=False)
    return raw

# Sidebar Controls
st.sidebar.header("Preprocessing Controls")
apply_bandpass = st.sidebar.checkbox("Apply Bandpass Filter (1–40 Hz)", value=True)
notch_freq = st.sidebar.selectbox("Notch Filter (Line Noise)", [None, 50, 60], index=2)
l_freq = st.sidebar.slider("Low-cut (Hz)", 0.5, 4.0, 1.0, 0.5) if apply_bandpass else None
h_freq = st.sidebar.slider("High-cut (Hz)", 20.0, 50.0, 40.0, 1.0) if apply_bandpass else None

raw = load_real_eeg(subject=1, run=2)
raw_clean = raw.copy()

if apply_bandpass:
    raw_clean.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)
if notch_freq is not None:
    raw_clean.notch_filter(freqs=notch_freq, verbose=False)

# Side-by-side PSD Comparison
st.subheader("Power Spectral Density (PSD): Raw vs. Cleaned")
col1, col2 = st.columns(2)

with col1:
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    raw.compute_psd(fmax=70, verbose=False).plot(
        average=True, amplitude=False, axes=ax1, show=False
    )
    ax1.set_title("Raw EEG (Unfiltered)")
    st.pyplot(fig1)

with col2:
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    raw_clean.compute_psd(fmax=70, verbose=False).plot(
        average=True, amplitude=False, axes=ax2, show=False
    )
    ax2.set_title(f"Cleaned EEG (BP: {l_freq}-{h_freq} Hz | Notch: {notch_freq} Hz)")
    st.pyplot(fig2)

# Quick QC Readout
st.info(
    f"**Recording info:** {len(raw.ch_names)} EEG channels | "
    f"Sampling rate: {raw.info['sfreq']:.0f} Hz | "
    f"Duration: {raw.times[-1]:.1f} s"
)

import numpy as np

# --- WEEK 2: EPOCHING, ARTIFACT REJECTION & QC METRICS ---
st.divider()
st.subheader("Week 2: Epoch-Level Artifact Rejection & QC Summary")

# Create 2-second non-overlapping epochs from cleaned data
epoch_duration = 2.0
events = mne.make_fixed_length_events(raw_clean, duration=epoch_duration)
epochs_all = mne.Epochs(
    raw_clean, events, tmin=0, tmax=epoch_duration,
    baseline=None, preload=True, verbose=False
)

# Sidebar threshold control
reject_uv = st.sidebar.slider("Artifact Rejection Threshold (µV peak-to-peak)", 50, 500, 250, 10)
reject_criteria = dict(eeg=reject_uv * 1e-6)  # MNE uses Volts internally

epochs_clean = epochs_all.copy().drop_bad(reject=reject_criteria, verbose=False)
# Quick diagnostic so users know where to set the threshold
ptp_uv = (epochs_all.get_data().max(axis=(1, 2)) - epochs_all.get_data().min(axis=(1, 2))) * 1e6
st.caption(f"**Recording peak-to-peak range across 30 epochs:** min {ptp_uv.min():.0f} µV | median {np.median(ptp_uv):.0f} µV | max {ptp_uv.max():.0f} µV")

n_total = len(epochs_all)
n_kept = len(epochs_clean)
pct_kept = (n_kept / n_total) * 100 if n_total > 0 else 0

# Compute mean Alpha (8-12 Hz) & Beta (13-30 Hz) power before vs. after cleaning
def get_band_power(inst, fmin, fmax):
    psd = inst.compute_psd(fmin=fmin, fmax=fmax, verbose=False)
    return float(np.mean(psd.get_data()) * 1e12)  # convert V^2/Hz to µV^2/Hz

raw_alpha = get_band_power(raw, 8, 12)
clean_alpha = get_band_power(epochs_clean, 8, 12) if n_kept > 0 else 0.0
raw_beta = get_band_power(raw, 13, 30)
clean_beta = get_band_power(epochs_clean, 13, 30) if n_kept > 0 else 0.0

# QC Metrics Panel
m1, m2, m3, m4 = st.columns(4)
m1.metric("Epochs Kept", f"{n_kept} / {n_total}")
m2.metric("Data Retained", f"{pct_kept:.1f}%")
m3.metric("Alpha Power (8–12 Hz)", f"{clean_alpha:.2f} µV²/Hz", f"{clean_alpha - raw_alpha:+.2f} vs raw")
m4.metric("Beta Power (13–30 Hz)", f"{clean_beta:.2f} µV²/Hz", f"{clean_beta - raw_beta:+.2f} vs raw")

st.caption(
    "**Honest Limitations / Failure Modes:** Simple peak-to-peak amplitude thresholding "
    "flags large spikes and blinks by dropping entire 2-second epochs. It does not yet "
    "separate subtle EOG/ECG components via ICA or interpolate individual noisy channels."
)
