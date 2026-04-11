#!/usr/bin/env python3
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import hilbert, medfilt, butter, filtfilt

TR = 2.3
FILT_ORDER = 11
MIN_LENGTH = 100
VAR_EPS = 1e-8

voxelwise_dir = Path('/home/stubanadean/voxelwise_timeseries_nilearn')
output_dir = Path('/home/stubanadean/pf_results_ctrl_bands')
output_dir.mkdir(exist_ok=True)

layers = ['Cognition', 'Interoception', 'Exteroception']

# Define low-frequency bands
freq_bands = [(0.01, 0.03), (0.03, 0.05), (0.05, 0.07), (0.07, 0.10)]

# -----------------------------
# Bandpass filter function
# -----------------------------
def bandpass_filter(ts, low, high, tr):
    nyq = 0.5 / tr
    b, a = butter(2, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, ts, axis=0)

# -----------------------------
# Peak frequency computation
# -----------------------------
def pf_cohen(ts, filt_order=FILT_ORDER):
    if filt_order % 2 == 0: filt_order += 1
    x_phase = np.angle(hilbert(ts, axis=0))
    x_phase = np.unwrap(x_phase, axis=0)
    dx_phase = np.diff(x_phase, axis=0) / (2 * np.pi * TR)
    pf = medfilt(dx_phase, kernel_size=filt_order)
    return pf

# -----------------------------
# Main loop
# -----------------------------
subjects = sorted([d for d in voxelwise_dir.iterdir() if d.is_dir() and d.name.startswith("sub-0")])

for sub in subjects:
    print(f"\nProcessing subject: {sub.name}")
    subj_output_dir = output_dir / sub.name
    subj_output_dir.mkdir(exist_ok=True)
    all_results = []

    ts_files = sorted(sub.glob("*_clean.npy"))
    for ts_file in ts_files:
        ts_name = ts_file.name
        layer = [l for l in layers if l in ts_name]
        if not layer:
            continue
        layer = layer[0]
        roi_name = ts_name.replace("_clean.npy","")
        ts_data = np.load(ts_file)
        T, V = ts_data.shape
        if T < MIN_LENGTH:
            continue
        valid_voxels = np.std(ts_data, axis=0) > VAR_EPS
        ts_data = ts_data[:, valid_voxels]
        if ts_data.shape[1] == 0:
            continue

        for band_idx, (f_low, f_high) in enumerate(freq_bands):
            ts_band = bandpass_filter(ts_data, f_low, f_high, TR)
            pf_voxels = pf_cohen(ts_band)

            # Save voxelwise PF
            np.save(subj_output_dir / f"{roi_name}_PF_{f_low:.2f}-{f_high:.2f}Hz.npy", pf_voxels)

            # Summary stats
            mean_pf_voxel = pf_voxels.mean(axis=0)
            all_results.append({
                "Layer": layer,
                "ROI": roi_name,
                "Band": f"{f_low:.2f}-{f_high:.2f}",
                "Timepoints": T,
                "Num_voxels": ts_data.shape[1],
                "Mean_PF_Hz": np.mean(mean_pf_voxel),
                "Median_PF_Hz": np.median(mean_pf_voxel),
                "Std_PF_Hz": np.std(mean_pf_voxel),
                "Min_PF_Hz": np.min(mean_pf_voxel),
                "Max_PF_Hz": np.max(mean_pf_voxel)
            })

    pd.DataFrame(all_results).to_csv(subj_output_dir / f"{sub.name}_pf_summary_bands.csv", index=False)
