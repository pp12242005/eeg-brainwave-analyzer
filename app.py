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
apply_bandpass = st.sidebar.checkbox("Apply Bandpass Filter", value=True)
l_freq = st.sidebar.slider("Low-cut (Hz)", 0.5, 4.0, 1.0, 0.5) if apply_bandpass else None
h_freq = st.sidebar.slider("High-cut (Hz)", 20.0, 80.0, 40.0, 1.0) if apply_bandpass else None

# Smart default: only turn notch filter ON if high-cut is > 45 Hz (or bandpass is off)
default_notch = (not apply_bandpass) or (h_freq is not None and h_freq > 45.0)
apply_notch = st.sidebar.checkbox(
    "Apply Notch Filter (Line Noise)",
    value=default_notch,
    help="Usually redundant when high-cut is <= 45 Hz unless you see a spike in the PSD."
)
notch_freq = st.sidebar.selectbox(
    "Notch frequency (Hz)",
    [50.0, 60.0],
    index=0,
    disabled=not apply_notch
)

raw = load_real_eeg(subject=1, run=2)
raw_clean = raw.copy()

if apply_bandpass:
    raw_clean.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)
if apply_notch:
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
    bp_str = f"BP: {l_freq}–{h_freq} Hz" if apply_bandpass else "BP: Off"
    notch_str = f"Notch: {notch_freq} Hz" if apply_notch else "Notch: Off"
    ax2.set_title(f"Cleaned EEG ({bp_str} | {notch_str})")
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
reject_uv = st.sidebar.slider("Artifact Rejection Threshold (µV peak-to-peak)", 50, 600, 500, 10)
reject_criteria = dict(eeg=reject_uv * 1e-6)  # MNE uses Volts internally

epochs_clean = epochs_all.copy().drop_bad(reject=reject_criteria, verbose=False)
# Quick diagnostic so users know where to set the threshold
ptp_uv = (epochs_all.get_data().max(axis=(1, 2)) - epochs_all.get_data().min(axis=(1, 2))) * 1e6
st.caption(f"**Recording peak-to-peak range across 30 epochs:** min {ptp_uv.min():.0f} µV | median {np.median(ptp_uv):.0f} µV | max {ptp_uv.max():.0f} µV")

n_total = len(epochs_all)
n_kept = len(epochs_clean)
pct_kept = (n_kept / n_total) * 100 if n_total > 0 else 0
# --- Step-by-Step QC Metrics & Visuals ---
dropped_epochs = n_total - n_kept
drop_pct = (dropped_epochs / n_total * 100) if n_total > 0 else 0.0

raw_ptp = np.ptp(raw.get_data(picks="eeg")) * 1e6         # convert V -> µV
filt_ptp = np.ptp(raw_clean.get_data(picks="eeg")) * 1e6
clean_ptp = np.ptp(epochs_clean.get_data()) * 1e6 if n_kept > 0 else 0.0

st.markdown("### Preprocessing Pipeline & QC")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Raw Range (µV)", f"{raw_ptp:.1f}")
c2.metric("Filtered Range (µV)", f"{filt_ptp:.1f}")
c3.metric("Clean Range (µV)", f"{clean_ptp:.1f}")
c4.metric("Epochs Dropped", f"{dropped_epochs}/{n_total}", f"{drop_pct:.1f}%", delta_color="inverse")

tab1, tab2, tab3 = st.tabs(["1. Raw", "2. Filtered", "3. Artifact-Rejected"])
with tab1:
    st.pyplot(raw.plot(duration=5.0, n_channels=5, scalings="auto", show=False))
with tab2:
    filter_label = f"{l_freq}–{h_freq} Hz" if apply_bandpass else "No bandpass"
    if apply_notch:
        filter_label += f" + {int(notch_freq)} Hz Notch"
    st.pyplot(raw_clean.plot(duration=5.0, n_channels=5, scalings="auto", show=False))
    st.caption(f"Applied: {filter_label}")
with tab3:
    if n_kept > 0:
        st.pyplot(epochs_clean.plot(n_epochs=3, n_channels=5, scalings="auto", show=False))
    else:
        st.warning("All epochs were rejected—try raising the peak-to-peak threshold.")

# Compute mean Alpha (8-12 Hz) & Beta (13-30 Hz) power before vs. after cleaning
def get_band_power(inst, fmin, fmax):
    psd = inst.compute_psd(
        method="welch", fmin=fmin, fmax=fmax, n_fft=320, verbose=False
    )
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
