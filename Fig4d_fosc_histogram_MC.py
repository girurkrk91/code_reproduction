import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

acq_dir = '.'
device_name = 'Chip10-FP-008'
samples = ['S1', 'S2', 'S3', 'S4', 'S6']
quadrant = 'Q2'
snr_threshold = 2

# --- Load and concatenate fosc from npy files ---
all_fosc = []
for sample in samples:
    fosc = np.load(f'data/fosc_{device_name}_{sample}_{quadrant}.npy')
    snr  = np.load(f'data/snr_{device_name}_{sample}_{quadrant}.npy')
    valid = fosc[snr > snr_threshold].flatten()
    all_fosc.append(valid)

all_fosc = np.concatenate(all_fosc)
print(f'Total valid devices: {len(all_fosc)}')

# --- Load MC simulation ---
mc = pd.read_csv(f'data/MC_GLRO.csv')
mc_freq = mc['Frequency'].dropna().values
print(f'MC points: {len(mc_freq)}')

# --- Plot ---
fig, ax = plt.subplots(figsize=(5.3, 4))

bins = np.linspace(0, 2, 30)
bin_width = bins[1] - bins[0]

ax.hist(all_fosc, bins=bins, color='steelblue', alpha=0.7, label='Measured')

# KDE envelope scaled to counts
kde = gaussian_kde(mc_freq, bw_method=0.2)
x_kde = np.linspace(0, 2, 300)
ax.plot(x_kde, kde(x_kde) * len(mc_freq) * bin_width,
        color='black', linewidth=1.5, label='Monte Carlo')

ax.set_xlim(0, 2)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
ax.tick_params(labelsize=11)

leg = ax.legend(fontsize=14, frameon=False)

plt.tight_layout()

plt.savefig(f'plots/fosc_histogram_chip10_mc.png', dpi=150, bbox_inches='tight')
print('Saved: plots/fosc_histogram_chip10_mc.png')
plt.close()
