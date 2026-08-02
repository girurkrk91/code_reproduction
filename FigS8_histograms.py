import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

acq_dir = '.'

df = pd.read_parquet(f'data/results.parquet',
                     columns=['device_name', 'eff_row', 'eff_col', 'region',
                               'mean_temp', 'setpoint_temp', 'snr', 'fosc'])

snr_threshold = 20
r2_threshold = 0.8

def compute_r2(t, f):
    m, c = np.polyfit(t, f, 1)
    ss_res = np.sum((f - (m*t + c))**2)
    ss_tot = np.sum((f - f.mean())**2)
    return 1 - ss_res/ss_tot if ss_tot > 0 else 1.0

# --- Q1: expand to cols 0-6, bin by setpoint, keep highest-SNR per (device, bin) ---
df_q1_raw = df[(df['device_name'] == 'Hero1 Q1') & (df['region'] == 'internal') &
               (df['eff_row'].isin(range(16, 24))) & (df['eff_col'].isin(range(0, 7)))]
df_q1 = (df_q1_raw
         .assign(temp_bin=df_q1_raw['setpoint_temp'].round(0).astype(int))
         .sort_values('snr', ascending=False)
         .groupby(['eff_row', 'eff_col', 'temp_bin'], as_index=False)
         .first())
required_bins_q1 = {16, 24, 28, 30}

slopes_q1 = []
for (er, ec), grp in df_q1.groupby(['eff_row', 'eff_col']):
    if set(grp['temp_bin'].values) != required_bins_q1:
        continue
    grp_s = grp.sort_values('mean_temp')
    t = grp_s['mean_temp'].values
    s = grp_s['snr'].values
    f = grp_s['fosc'].values
    if not all(s > snr_threshold):
        continue
    r2 = compute_r2(t, f)
    if r2 < r2_threshold:
        continue
    slope = np.polyfit(t, f, 1)[0] * 1000  # mHz/°C
    if slope > 5.0:  # drop (16,4) outlier at 5.22 mHz/°C
        continue
    slopes_q1.append(slope)

# --- Q2 ---
df_q2 = df[(df['device_name'] == 'Hero1 Q2') & (df['region'] == 'internal') &
           (df['eff_row'].isin(range(8, 24))) & (df['eff_col'].isin(range(7, 21)))]
N_max_q2 = 6
keep_q2 = [1, 2, 3, 5]

slopes_q2_all = []
for (er, ec), grp in df_q2.groupby(['eff_row', 'eff_col']):
    t = grp['mean_temp'].values
    s = grp['snr'].values
    f = grp['fosc'].values
    if len(t) != N_max_q2 or not all(s > snr_threshold):
        continue
    idx = np.argsort(t)
    t_k, f_k = t[idx][keep_q2], f[idx][keep_q2]
    r2 = compute_r2(t_k, f_k)
    if r2 < r2_threshold:
        continue
    slope = np.polyfit(t_k, f_k, 1)[0] * 1000  # mHz/°C
    slopes_q2_all.append(slope)

# Remove outliers using Tukey fences (1.5 * IQR)
slopes_q2_arr = np.array(slopes_q2_all)
q1_q2, q3_q2 = np.percentile(slopes_q2_arr, 25), np.percentile(slopes_q2_arr, 75)
iqr_q2 = q3_q2 - q1_q2
lo_q2, hi_q2 = q1_q2 - 1.5 * iqr_q2, q3_q2 + 1.5 * iqr_q2
slopes_q2 = slopes_q2_arr[(slopes_q2_arr >= lo_q2) & (slopes_q2_arr <= hi_q2)].tolist()

print(f"Q1: {len(slopes_q1)} devices, slopes: min={min(slopes_q1):.1f}, max={max(slopes_q1):.1f}, "
      f"mean={np.mean(slopes_q1):.1f}, std={np.std(slopes_q1):.1f} mHz/°C")
print(f"Q2: {len(slopes_q2)}/{len(slopes_q2_all)} devices after outlier removal, "
      f"slopes: min={min(slopes_q2):.1f}, max={max(slopes_q2):.1f}, "
      f"mean={np.mean(slopes_q2):.1f}, std={np.std(slopes_q2):.1f} mHz/°C")

# --- Plot Q1 ---
fig, ax = plt.subplots(figsize=(5.3, 4))
ax.hist(slopes_q1, bins=15, color='steelblue', edgecolor='white', linewidth=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
ax.tick_params(labelsize=11)
plt.tight_layout()
plt.savefig(f'{acq_dir}/plots/temp_sensitivity_histogram_Q1.png', dpi=600, bbox_inches='tight')
print('Saved: plots/temp_sensitivity_histogram_Q1.png')
plt.close()

# --- Plot Q2 ---
fig, ax = plt.subplots(figsize=(5.3, 4))
ax.hist(slopes_q2, bins=15, color='steelblue', edgecolor='white', linewidth=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
ax.tick_params(labelsize=11)
plt.tight_layout()
plt.savefig(f'{acq_dir}/plots/temp_sensitivity_histogram_Q2.png', dpi=600, bbox_inches='tight')
print('Saved: plots/temp_sensitivity_histogram_Q2.png')
plt.close()

# --- Combined grid: Q1 over Q2 ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.3, 7))

def annotate_stats(ax, slopes, side='right', n_y=None):
    mu, sigma = np.mean(slopes), np.std(slopes)
    ymax = ax.get_ylim()[1]
    xmin, xmax = ax.get_xlim()
    xrange = xmax - xmin
    offset = xrange * (0.03 if side == 'right' else -0.01)
    ha = 'left' if side == 'right' else 'right'
    ax.axvline(mu, color='black', lw=1.5, linestyle='--')
    ax.text(mu + offset, ymax * 0.92, f'μ = {mu:.1f} mHz/°C', ha=ha, va='top', fontsize=11, color='black')
    ax.text(mu + offset, ymax * 0.78, f'σ = {sigma:.1f} mHz/°C', ha=ha, va='top', fontsize=11, color='black')
    n_ha = 'right' if side == 'right' else 'left'
    n_x = xmax if side == 'right' else xmin + xrange * 0.05
    y_pos = n_y if n_y is not None else ymax * 0.92
    ax.text(n_x, y_pos, f'$N_{{\\mathrm{{devices}}}}$ = {len(slopes)}', ha=n_ha, va='bottom', fontsize=11, color='black')

ax1.hist(slopes_q1, bins=15, color='steelblue')
ax1.set_xlabel('Temperature sensitivity (mHz/°C)', fontsize=11)
ax1.set_ylabel('Count', fontsize=11)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
ax1.tick_params(labelsize=11)
annotate_stats(ax1, slopes_q1, side='right', n_y=4)

ax2.hist(slopes_q2, bins=15, color='steelblue')
ax2.set_xlabel('Temperature sensitivity (mHz/°C)', fontsize=11)
ax2.set_ylabel('Count', fontsize=11)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
ax2.tick_params(labelsize=11)
annotate_stats(ax2, slopes_q2, side='left', n_y=6)

plt.tight_layout()
plt.savefig(f'plots/temp_sensitivity_histogram_grid.png', dpi=600, bbox_inches='tight')
print('Saved: plots/temp_sensitivity_histogram_grid.png')
plt.close()
