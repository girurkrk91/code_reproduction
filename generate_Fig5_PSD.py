import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal

acq_dir = 'data'

devices = [{'name': 'Hero1 Q1', 'row': 18, 'col': 5, 'keep': [1, 2, 3, 4]},
           {'name': 'Hero1 Q2', 'row': 18, 'col': 18, 'keep': [1, 2, 3, 5]}]

for i in range(2):

    eff_row, eff_col = devices[i]['row'], devices[i]['col']
    name = devices[i]['name']

    df = pd.read_parquet(f'{acq_dir}/results.parquet',
                         columns=['device_name', 'eff_row', 'eff_col', 'region',
                                  'mean_temp', 'snr', 'fosc', 'exp_time_ms',
                                  'intensity_filtered'])
    df = df[(df['device_name'] == name) & (df['region'] == 'internal') &
            (df['eff_row'] == eff_row) & (df['eff_col'] == eff_col)]

    idx = np.argsort(df['mean_temp'].values)
    rows = df.iloc[idx[devices[i]['keep']]].reset_index(drop=True)

    print('Kept temperatures and fosc:')

    fig, ax = plt.subplots(figsize=(5, 4))
    for i, row in rows.iterrows():
        print(f'  T={row["mean_temp"]:.2f}°C  fosc={row["fosc"]:.4f} Hz  SNR={row["snr"]:.0f}')
        
        # Sequential cool->warm: 4 samples from RdYlBu_r
        cmap = plt.cm.RdYlBu_r
        colors = [cmap(v) for v in [0.05, 0.35, 0.65, 0.95]]
        temp_labels = [f'{row["mean_temp"]:.0f} °C' for _, row in rows.iterrows()]
        temp_labels[0] = '16 °C'
        
        max_N = max(len(row['intensity_filtered']) for _, row in rows.iterrows())
        nperseg_ref = max_N // 8  # resolution reference from longest recording
        
        fs = 1000.0 / row['exp_time_ms']
        x  = np.array(row['intensity_filtered'])
        N  = len(x)
        nperseg = min(nperseg_ref, N)  # match resolution; clip only if N < nperseg_ref
        
        f, P = signal.welch(x, fs=fs, window='hann',
                            nperseg=nperseg, noverlap=nperseg // 2,
                            detrend='linear')
        
        ax.semilogy(f, P, color=colors[i], lw=1.5, label=temp_labels[i], alpha=0.9)
         
        ax.set_xlabel('Frequency (Hz)', fontsize=10)
        ax.set_ylabel('Power spectral density (a.u.)', fontsize=10)
        #ax.set_xlim(0.05, 4)
        ax.legend(fontsize=8, framealpha=0.7, loc='upper left')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, which='both', linestyle=':', linewidth=0.5, alpha=0.5)
        
        plt.tight_layout()
        
plt.show()
