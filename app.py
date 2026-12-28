import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import mne
from mne.io import read_raw_edf
from mne.datasets import eegbci

st.set_page_config(page_title="EEG Brainwave Analyzer", page_icon="🧠", layout="wide")

st.title("Interactive EEG Brainwave Analyzer (Real Human Data)")
st.markdown(
    """
    Loads real 64-channel EEG recordings from the **PhysioNet EEGBCI dataset** via `mne-python`,
    applies bandpass + notch filtering, and compares **Power Spectral Density (PSD)** across
    **Eyes Open** vs. **Eyes Closed** resting states.
    """
)

# Sidebar controls
st.sidebar.header("Signal Settings")
subject = st.sidebar.number_input("Subject ID (1–109)", min_value=1, max_value=109, value=1, step=1)
run_label = st.sidebar.selectbox(
    "Recording Condition",
    ["Run 2: Baseline (Eyes Closed)", "Run 1: Baseline (Eyes Open)"]
)
run_num = 2 if "Run 2" in run_label else 1

l_freq = st.sidebar.slider("High-Pass Filter (Hz)", min_value=0.5, max_value=10.0, value=1.0, step=0.5)
h_freq = st.sidebar.slider("Low-Pass Filter (Hz)", min_value=20.0, max_value=60.0, value=45.0, step=1.0)
notch_freq = st.sidebar.selectbox("Notch Filter (Power Line Noise)", [60.0, 50.0, None], index=0)

@st.cache_data(show_spinner="Downloading & loading real EEG data from PhysioNet...")
def load_eeg_data(subj, run):
    raw_fnames = eegbci.load_data(subj, [run], path="./mne_data", update_path=False, verbose=False)
    raw = read_raw_edf(raw_fnames[0], preload=True, verbose=False)
    eegbci.standardize(raw)
    return raw

raw = load_eeg_data(int(subject), run_num)

# Pick occipital/parietal channels where Alpha waves are strongest
ch_choice = st.sidebar.selectbox("Channel to Inspect", raw.ch_names, index=raw.ch_names.index("Oz") if "Oz" in raw.ch_names else 0)

# Apply preprocessing filters
raw_filt = raw.copy()
raw_filt.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)
if notch_freq is not None:
    raw_filt.notch_filter(freqs=notch_freq, verbose=False)

# Extract 10-second snippet for raw vs filtered waveform plot
sfreq = raw_filt.info["sfreq"]
start_sec = st.sidebar.slider("Start Time (seconds)", min_value=0, max_value=int(raw_filt.times[-1] - 10), value=10, step=5)
idx_start = int(start_sec * sfreq)
idx_end = int((start_sec + 10) * sfreq)

data_ch, times_ch = raw_filt.get_data(picks=[ch_choice], start=idx_start, stop=idx_end, return_times=True)
data_uv = data_ch[0] * 1e6  # Convert Volts to microvolts (µV)

# Compute Power Spectral Density (PSD)
psd = raw_filt.compute_psd(method="welch", fmin=1.0, fmax=45.0, picks=[ch_choice], verbose=False)
psds, freqs = psd.get_data(return_freqs=True)
psd_db = 10 * np.log10(psds[0] + 1e-12)

# Band power helper
def band_power(fmin, fmax):
    mask = (freqs >= fmin) & (freqs <= fmax)
    return float(np.trapezoid(psds[0][mask], freqs[mask]) * 1e12)

delta_p = band_power(1, 4)
theta_p = band_power(4, 8)
alpha_p = band_power(8, 12)
beta_p = band_power(13, 30)

# Metrics row
st.subheader(f"Band Power — Channel {ch_choice} ({run_label})")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Delta (1–4 Hz)", f"{delta_p:.2f} µV²")
c2.metric("Theta (4–8 Hz)", f"{theta_p:.2f} µV²")
c3.metric("Alpha (8–12 Hz)", f"{alpha_p:.2f} µV²")
c4.metric("Beta (13–30 Hz)", f"{beta_p:.2f} µV²")

# Plot 1: Filtered EEG waveform
fig1, ax1 = plt.subplots(figsize=(10, 3.2))
ax1.plot(times_ch, data_uv, color="#1f77b4", linewidth=1.1)
ax1.set_title(f"Filtered EEG Signal — Channel {ch_choice} ({l_freq}–{h_freq} Hz)")
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Amplitude (µV)")
ax1.grid(alpha=0.25)
st.pyplot(fig1)

# Plot 2: Power Spectral Density (PSD)
fig2, ax2 = plt.subplots(figsize=(10, 3.5))
ax2.plot(freqs, psd_db, color="#2ca02c", linewidth=1.8, label="PSD (dB)")
ax2.axvspan(8, 12, color="#ff7f0e", alpha=0.2, label="Alpha Band (8–12 Hz)")
ax2.axvspan(13, 30, color="#9467bd", alpha=0.12, label="Beta Band (13–30 Hz)")
ax2.set_title(f"Power Spectral Density (Welch) — Channel {ch_choice}")
ax2.set_xlabel("Frequency (Hz)")
ax2.set_ylabel("Power (dB)")
ax2.legend(loc="upper right")
ax2.grid(alpha=0.25)
st.pyplot(fig2)

with st.expander("Signal Processing Notes & Caveats"):
    st.markdown(
        """
        * **Why Channel Oz?** Occipital electrodes sit over the visual cortex, where **Alpha waves (8–12 Hz)** typically surge when a subject closes their eyes.
        * **Filtering:** Uses a zero-phase bandpass filter (`1–45 Hz` default) to remove slow drift and high-frequency muscle artifacts, plus a notch filter (`60 Hz` US power line noise in PhysioNet data).
        * **Limitation:** Does not yet run ICA (Independent Component Analysis) to automatically strip eye-blink artifacts.
        """
    )
