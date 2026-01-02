# FreqSliding
#!/usr/bin/env python3
import numpy as np
from scipy.signal import hilbert, medfilt
from pathlib import Path
import pandas as pd

# ============================================================
# PARAMETERS
# ============================================================
TR = 2.3              # fMRI TR in seconds
FILT_ORDER = 10       # Median filter order
RM_TIME = 0           # Remove points at edges after median filter
MIN_LENGTH = 100      # Minimum number of time points
VAR_EPS = 1e-8        # Minimum variance to consider voxel valid

# ============================================================
# PATHS
# ============================================================
voxelwise_dir = Path('/home/stubanadean/voxelwise_timeseries_nilearn')
output_dir = Path('/home/stubanadean/freqslide_results')
output_dir.mkdir(exist_ok=True)

layers = ['Interoception', 'Exteroception', 'Cognition']

# ============================================================
# COHEN METHOD: FREQUENCY SLIDING
# ============================================================
def pf_cohen(x, filt_order=FILT_ORDER, rm_time=RM_TIME):
    if filt_order % 2 == 0:
        filt_order += 1
    x_complex = hilbert(x)
    x_phase = np.angle(x_complex)
    x_phase_cont = np.unwrap(x_phase)
    dx_phase = np.diff(x_phase_cont) / (2 * np.pi * TR)  # Convert radians/TR -> Hz
    peak_freq = medfilt(dx_phase, kernel_size=filt_order)
    if rm_time > 0:
        peak_freq = peak_freq[rm_time:-rm_time]
        x_phase = x_phase[rm_time:-rm_time]
    return peak_freq, x_phase

# ============================================================
# SANITY CHECK
# ============================================================
def sanity_check():
    print("=== FREQUENCY SLIDING SANITY CHECK ===")
    N = 500
    t = np.arange(N) * TR
    sine = np.sin(2 * np.pi * 0.1 * t)  # 0.1 Hz
    pf_sine, _ = pf_cohen(sine)
    print(f"Sine 0.1Hz -> mean freq: {np.mean(pf_sine):.3f} Hz")
    white = np.random.randn(N)
    pf_white, _ = pf_cohen(white)
    print(f"White noise -> mean freq: {np.mean(pf_white):.3f} Hz")
    # Pink noise approx 1/f
    freqs = np.fft.rfftfreq(N, TR)
    pink_fft = np.zeros(len(freqs), dtype=complex)
    pink_fft[1:] = (1 / freqs[1:]) * (np.random.randn(len(freqs[1:])) + 1j*np.random.randn(len(freqs[1:])))
    pink = np.fft.irfft(pink_fft, n=N)
    pf_pink, _ = pf_cohen(pink)
    print(f"Pink noise -> mean freq: {np.mean(pf_pink):.3f} Hz")
    random_vox = np.random.randn(N, 5)
    mean_pf = []
    for v in range(random_vox.shape[1]):
        pf_v, _ = pf_cohen(random_vox[:, v])
        mean_pf.append(np.mean(pf_v))
    print(f"Voxelwise random fMRI-like signals (5 voxels) -> mean freq: {np.mean(mean_pf):.3f} Hz")
    print("=== END OF SANITY CHECK ===\n")

sanity_check()

# ============================================================
# MAIN ANALYSIS
# ============================================================
results = []

for layer in layers:
    layer_dir = voxelwise_dir / layer
    roi_files = list(layer_dir.glob("*_voxelwise_timeseries.npy"))

    for ts_file in roi_files:
        roi_name = ts_file.name.replace("_voxelwise_timeseries.npy", "")
        ts_data = np.load(ts_file)      # shape: time x voxels
        T, V = ts_data.shape

        # ---------- QC ----------
        if T < MIN_LENGTH:
            print(f"Skipping {roi_name}: too short (T={T})")
            continue

        voxel_std = np.std(ts_data, axis=0)
        valid_voxels = voxel_std > VAR_EPS
        ts_data = ts_data[:, valid_voxels]
        voxel_std = voxel_std[valid_voxels]

        if ts_data.shape[1] == 0:
            print(f"Skipping {roi_name}: no valid voxels")
            continue

        # ---------- PER-VOXEL FREQUENCY SLIDING ----------
        pf_vals = []
        for v in range(ts_data.shape[1]):
            x = ts_data[:, v]
            pf, _ = pf_cohen(x)
            pf_vals.append(np.mean(pf))  # mean freq per voxel

        pf_vals = np.array(pf_vals)

        results.append({
            "Layer": layer,
            "ROI": roi_name,
            "Timepoints": T,
            "Num_voxels_used": ts_data.shape[1],
            "Mean_Freq_Hz": np.mean(pf_vals),
            "Median_Freq_Hz": np.median(pf_vals),
            "Std_Freq_Hz": np.std(pf_vals),
            "Min_Freq_Hz": np.min(pf_vals),
            "Max_Freq_Hz": np.max(pf_vals)
        })

        print(f"{layer} | {roi_name}")
        print(f"  Voxels used : {ts_data.shape[1]}")
        print(f"  Mean freq   : {np.mean(pf_vals):.3f} Hz")
        print("-"*50)

# ============================================================
# SAVE RESULTS
# ============================================================
outpath = output_dir / "freqslide_summary.csv"
pd.DataFrame(results).to_csv(outpath, index=False)
print(f"\nSaved results to: {outpath}")
