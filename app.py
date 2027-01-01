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
