import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

acq_dir = 'data'

# --- load parquet, same filters as plot_temp_dependence_Q1 ---
df = pd.read_parquet(f'{acq_dir}/results.parquet',
                     columns=['device_name', 'eff_row', 'eff_col', 'region',
                               'mean_temp', 'setpoint_temp', 'snr', 'fosc'])

# Expand to cols 0-6; bin by setpoint; keep highest-SNR measurement per (device, bin)
df_q1_raw = df[(df['device_name'] == 'Hero1 Q1') & (df['region'] == 'internal') &
               (df['eff_row'].isin(range(16, 24))) & (df['eff_col'].isin(range(0, 7)))]
df_q1 = (df_q1_raw
         .assign(temp_bin=df_q1_raw['setpoint_temp'].round(0).astype(int))
         .sort_values('snr', ascending=False)
         .groupby(['eff_row', 'eff_col', 'temp_bin'], as_index=False)
         .first())

required_bins = {16, 24, 28, 30}
snr_threshold = 20
r2_threshold = 0.8

def compute_r2(t, f):
    m, c = np.polyfit(t, f, 1)
    ss_res = np.sum((f - (m*t + c))**2)
    ss_tot = np.sum((f - f.mean())**2)
    return 1 - ss_res/ss_tot if ss_tot > 0 else 1.0

valid = []
for (er, ec), grp in df_q1.groupby(['eff_row', 'eff_col']):
    if set(grp['temp_bin'].values) != required_bins:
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
    slope = np.polyfit(t, f, 1)[0]
    valid.append({'pos': f'{er},{ec}', 't': t, 'f': f,
                  'slope': slope, 'r2': r2, 'fosc_mean': f.mean()})

valid.sort(key=lambda x: x['fosc_mean'])
n = len(valid)

# --- pick 4 representative devices spread across fosc range ---
quantiles = [0.1, 0.35, 0.65, 0.9]
bucket_size = max(1, n // (len(quantiles) * 2))
picks = []
for q in quantiles:
    centre = int(q * n)
    bucket = valid[max(0, centre - bucket_size): centre + bucket_size + 1]
    best = max(bucket, key=lambda x: x['r2'])
    if best not in picks:
        picks.append(best)

# --- plot ---
colors = [f'C{i}' for i in range(len(picks))]

fig, ax = plt.subplots(figsize=(5, 4))

for dev, color in zip(picks, colors):
    t_k, f_k = dev['t'], dev['f']
    m, c = np.polyfit(t_k, f_k, 1)
    slope_mHz = m * 1000
    t_fit = np.linspace(t_k.min() - 0.5, t_k.max() + 0.5, 100)

    ax.plot(t_k, f_k, 'o', color=color, ms=5, zorder=3)
    ax.plot(t_fit, m * t_fit + c, '--', color=color, lw=1.4, alpha=0.85)

    y_label = m * (t_k.max() + 0.8) + c
    ax.text(t_k.max() + 0.8, y_label, f'{slope_mHz:+.1f} mHz/°C',
            color=color, va='center', fontsize=8)

# Overlay GL reference data
ref = pd.read_csv(f'{acq_dir}/GL_temperature_sensitivity.csv')
t_ref, f_ref = ref['Frequency X'].values, ref['Frequency Y'].values
m_ref, c_ref = np.polyfit(t_ref, f_ref, 1)
t_fit_ref = np.linspace(t_ref.min() - 0.5, t_ref.max() + 0.5, 100)
ax.plot(t_fit_ref, m_ref * t_fit_ref + c_ref, '-', color='black', lw=1.4, alpha=0.85)

ax.set_xlabel('Temperature (°C)', fontsize=10)
ax.set_ylabel('Oscillation frequency (Hz)', fontsize=10)
t_min = min(dev['t'].min() for dev in picks)
t_max = max(dev['t'].max() for dev in picks)
ax.set_xlim(t_min - 1, t_max + 5)
ax.set_xticks([16, 24, 28, 30])
ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.6)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(f'plots/fosc_vs_temp_representative_GLRO.png', dpi=600, bbox_inches='tight')
print('Saved: plots/fosc_vs_temp_representative_GLRO.png')
plt.show()
