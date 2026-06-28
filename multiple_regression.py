"""
=============================================================
  REGRESI BERGANDA - Prediksi Gol Tim Sepak Bola
  Dataset: Statistik Tim (diperluas dari data FIFA/AFCON)
  Variabel X: possession, shots, shots_on_target, assists, fouls
  Variabel Y: goals
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ── Palette & Style ──────────────────────────────────────────
DARK_BG   = '#0d1117'
CARD_BG   = '#161b22'
ACCENT    = '#58a6ff'
GREEN     = '#3fb950'
ORANGE    = '#f0883e'
PURPLE    = '#bc8cff'
RED       = '#ff7b72'
MUTED     = '#8b949e'
WHITE     = '#e6edf3'

plt.rcParams.update({
    'figure.facecolor':  DARK_BG,
    'axes.facecolor':    CARD_BG,
    'axes.edgecolor':    '#30363d',
    'axes.labelcolor':   WHITE,
    'xtick.color':       MUTED,
    'ytick.color':       MUTED,
    'text.color':        WHITE,
    'grid.color':        '#21262d',
    'grid.alpha':        0.6,
    'font.family':       'DejaVu Sans',
})

# ══════════════════════════════════════════════════════════════
#  1. LOAD DATA
# ══════════════════════════════════════════════════════════════
df = pd.read_csv('/home/claude/football_regression_data.csv')

features = ['possession', 'shots', 'shots_on_target', 'assists', 'fouls']
target   = 'goals'

X = df[features]
y = df[target]

print("=" * 60)
print("  REGRESI BERGANDA — PREDIKSI GOL TIM SEPAK BOLA")
print("=" * 60)
print(f"\n📊 Dataset: {df.shape[0]} records × {df.shape[1]} kolom")
print(f"🎯 Target  (Y)  : {target}")
print(f"📌 Features (X) : {', '.join(features)}")

# ══════════════════════════════════════════════════════════════
#  2. STATISTIK DESKRIPTIF
# ══════════════════════════════════════════════════════════════
print("\n── Statistik Deskriptif ──────────────────────────────")
print(df[features + [target]].describe().round(3).to_string())

# ══════════════════════════════════════════════════════════════
#  3. SPLIT & MODEL
# ══════════════════════════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ══════════════════════════════════════════════════════════════
#  4. EVALUASI
# ══════════════════════════════════════════════════════════════
r2   = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae  = mean_absolute_error(y_test, y_pred)

print("\n── Persamaan Regresi ─────────────────────────────────")
eq = f"goals = {model.intercept_:.4f}"
for feat, coef in zip(features, model.coef_):
    sign = '+' if coef >= 0 else '-'
    eq  += f" {sign} {abs(coef):.4f}×{feat}"
print(f"  {eq}")

print("\n── Koefisien ─────────────────────────────────────────")
coef_df = pd.DataFrame({'Feature': features, 'Koefisien': model.coef_})
coef_df['Abs'] = coef_df['Koefisien'].abs()
coef_df = coef_df.sort_values('Abs', ascending=False)
for _, row in coef_df.iterrows():
    bar = '█' * int(row['Abs'] * 8)
    print(f"  {row['Feature']:20s}: {row['Koefisien']:+.4f}  {bar}")

print("\n── Evaluasi Model ────────────────────────────────────")
print(f"  R² Score  : {r2:.4f}  ({r2*100:.1f}% variance explained)")
print(f"  RMSE      : {rmse:.4f}")
print(f"  MAE       : {mae:.4f}")
print(f"  Intercept : {model.intercept_:.4f}")

# ══════════════════════════════════════════════════════════════
#  5. VISUALISASI — FIGURE 1: HEATMAP + DISTRIBUSI
# ══════════════════════════════════════════════════════════════
fig1 = plt.figure(figsize=(18, 7), facecolor=DARK_BG)
fig1.suptitle('Analisis Korelasi — Regresi Berganda Prediksi Gol',
              fontsize=15, fontweight='bold', color=WHITE, y=1.01)

gs1 = gridspec.GridSpec(1, 2, figure=fig1, wspace=0.35)

# ── Heatmap Korelasi ─────────────────────────────────────────
ax_heat = fig1.add_subplot(gs1[0])
corr_cols = features + [target]
corr = df[corr_cols].corr()

mask = np.zeros_like(corr, dtype=bool)
mask[np.triu_indices_from(mask, k=1)] = True    # atas diagonal → kosong

cmap = sns.diverging_palette(220, 15, sep=10, as_cmap=True)
sns.heatmap(
    corr, ax=ax_heat, annot=True, fmt='.2f',
    cmap=cmap, vmin=-1, vmax=1,
    linewidths=0.6, linecolor='#21262d',
    cbar_kws={'shrink': 0.8, 'label': 'Koefisien Korelasi'},
    annot_kws={'size': 10, 'color': WHITE},
    square=True
)
ax_heat.set_title('🔥 Heatmap Korelasi Antar Variabel',
                  fontsize=12, fontweight='bold', color=WHITE, pad=12)
ax_heat.tick_params(colors=MUTED, labelsize=9)
ax_heat.set_xticklabels(ax_heat.get_xticklabels(), rotation=30, ha='right')

# ── Koefisien Bar ────────────────────────────────────────────
ax_coef = fig1.add_subplot(gs1[1])
colors_bar = [GREEN if c > 0 else RED for c in model.coef_]
bars = ax_coef.barh(features, model.coef_, color=colors_bar,
                    edgecolor='#30363d', linewidth=0.8, height=0.6)
ax_coef.axvline(0, color=MUTED, linewidth=1.2, linestyle='--', alpha=0.7)
for bar, val in zip(bars, model.coef_):
    x_pos = val + 0.005 if val >= 0 else val - 0.005
    ha = 'left' if val >= 0 else 'right'
    ax_coef.text(x_pos, bar.get_y() + bar.get_height()/2,
                 f'{val:+.4f}', va='center', ha=ha,
                 fontsize=9, color=WHITE, fontweight='bold')

ax_coef.set_title('📊 Koefisien Regresi per Fitur',
                  fontsize=12, fontweight='bold', color=WHITE, pad=12)
ax_coef.set_xlabel('Nilai Koefisien', fontsize=10)
ax_coef.grid(True, axis='x', alpha=0.4)
ax_coef.spines[['top','right']].set_visible(False)

legend_elems = [
    plt.Rectangle((0,0),1,1, fc=GREEN, label='Pengaruh Positif'),
    plt.Rectangle((0,0),1,1, fc=RED,   label='Pengaruh Negatif'),
]
ax_coef.legend(handles=legend_elems, loc='lower right',
               facecolor=CARD_BG, edgecolor='#30363d',
               labelcolor=WHITE, fontsize=9)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/1_heatmap_korelasi.png',
            dpi=150, bbox_inches='tight', facecolor=DARK_BG)
print("\n✅ Gambar 1 disimpan: 1_heatmap_korelasi.png")

# ══════════════════════════════════════════════════════════════
#  6. VISUALISASI — FIGURE 2: SCATTER PLOTS (X vs Y)
# ══════════════════════════════════════════════════════════════
fig2, axes = plt.subplots(2, 3, figsize=(18, 10), facecolor=DARK_BG)
fig2.suptitle('Scatter Plot: Variabel X vs Gol (Y) dengan Garis Regresi',
              fontsize=15, fontweight='bold', color=WHITE, y=1.01)

plot_colors = [ACCENT, GREEN, ORANGE, PURPLE, RED]
axes_flat   = axes.flatten()

for i, (feat, col) in enumerate(zip(features, plot_colors)):
    ax = axes_flat[i]
    ax.scatter(df[feat], df[target], alpha=0.45, color=col,
               edgecolors='none', s=22)

    # Garis regresi sederhana (1 variabel)
    m_s = LinearRegression()
    m_s.fit(df[[feat]], df[target])
    x_line = np.linspace(df[feat].min(), df[feat].max(), 120).reshape(-1, 1)
    y_line = m_s.predict(x_line)
    ax.plot(x_line, y_line, color=WHITE, linewidth=1.8, linestyle='--', alpha=0.85)

    r_val = df[[feat, target]].corr().iloc[0, 1]
    ax.set_title(f'{feat}  (r = {r_val:.2f})', fontsize=11,
                 fontweight='bold', color=col, pad=8)
    ax.set_xlabel(feat, fontsize=9, color=MUTED)
    ax.set_ylabel('Goals', fontsize=9, color=MUTED)
    ax.grid(True, alpha=0.3)
    ax.spines[['top','right']].set_visible(False)

    ax.text(0.97, 0.05, f'r = {r_val:.2f}',
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=10, color=WHITE,
            bbox=dict(boxstyle='round,pad=0.3', facecolor=DARK_BG,
                      edgecolor=col, alpha=0.8))

# Slot ke-6: Predicted vs Actual
ax_pva = axes_flat[5]
ax_pva.scatter(y_test, y_pred, alpha=0.6, color=PURPLE,
               edgecolors='none', s=25)
lim = (min(y_test.min(), y_pred.min()) - 0.5,
       max(y_test.max(), y_pred.max()) + 0.5)
ax_pva.plot(lim, lim, color=WHITE, linewidth=1.8,
            linestyle='--', alpha=0.85, label='Ideal (y=x)')
ax_pva.set_xlim(lim); ax_pva.set_ylim(lim)
ax_pva.set_xlabel('Actual Goals',    fontsize=9, color=MUTED)
ax_pva.set_ylabel('Predicted Goals', fontsize=9, color=MUTED)
ax_pva.set_title(f'Actual vs Predicted  (R²={r2:.3f})',
                 fontsize=11, fontweight='bold', color=PURPLE, pad=8)
ax_pva.grid(True, alpha=0.3)
ax_pva.spines[['top','right']].set_visible(False)
ax_pva.legend(facecolor=CARD_BG, edgecolor='#30363d',
              labelcolor=WHITE, fontsize=9)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/2_scatter_plots.png',
            dpi=150, bbox_inches='tight', facecolor=DARK_BG)
print("✅ Gambar 2 disimpan: 2_scatter_plots.png")

# ══════════════════════════════════════════════════════════════
#  7. VISUALISASI — FIGURE 3: DASHBOARD EVALUASI MODEL
# ══════════════════════════════════════════════════════════════
fig3 = plt.figure(figsize=(18, 8), facecolor=DARK_BG)
fig3.suptitle('Dashboard Evaluasi Model Regresi Berganda',
              fontsize=15, fontweight='bold', color=WHITE, y=1.01)

gs3 = gridspec.GridSpec(2, 3, figure=fig3, hspace=0.45, wspace=0.35)

# ── Panel A: Residual vs Fitted ───────────────────────────────
ax_res = fig3.add_subplot(gs3[0, 0])
residuals = y_test.values - y_pred
ax_res.scatter(y_pred, residuals, alpha=0.5, color=ACCENT, s=18)
ax_res.axhline(0, color=RED, linewidth=1.5, linestyle='--')
ax_res.set_xlabel('Fitted Values', fontsize=9, color=MUTED)
ax_res.set_ylabel('Residuals',     fontsize=9, color=MUTED)
ax_res.set_title('Residual vs Fitted', fontsize=11,
                 fontweight='bold', color=ACCENT, pad=8)
ax_res.grid(True, alpha=0.3)
ax_res.spines[['top','right']].set_visible(False)

# ── Panel B: Distribusi Residual ──────────────────────────────
ax_hist = fig3.add_subplot(gs3[0, 1])
ax_hist.hist(residuals, bins=25, color=GREEN, edgecolor='#21262d',
             alpha=0.85, density=True)
from scipy import stats
xr = np.linspace(residuals.min(), residuals.max(), 200)
ax_hist.plot(xr, stats.norm.pdf(xr, residuals.mean(), residuals.std()),
             color=WHITE, linewidth=2, label='Normal Fit')
ax_hist.set_xlabel('Residual', fontsize=9, color=MUTED)
ax_hist.set_ylabel('Density',  fontsize=9, color=MUTED)
ax_hist.set_title('Distribusi Residual', fontsize=11,
                  fontweight='bold', color=GREEN, pad=8)
ax_hist.legend(facecolor=CARD_BG, edgecolor='#30363d',
               labelcolor=WHITE, fontsize=8)
ax_hist.grid(True, alpha=0.3)
ax_hist.spines[['top','right']].set_visible(False)

# ── Panel C: Q-Q Plot ─────────────────────────────────────────
ax_qq = fig3.add_subplot(gs3[0, 2])
(osm, osr), (slope, intercept, _) = stats.probplot(residuals, dist='norm')
ax_qq.scatter(osm, osr, color=ORANGE, alpha=0.6, s=18)
ax_qq.plot(osm, slope*np.array(osm)+intercept,
           color=WHITE, linewidth=1.8, linestyle='--')
ax_qq.set_xlabel('Theoretical Quantiles', fontsize=9, color=MUTED)
ax_qq.set_ylabel('Sample Quantiles',      fontsize=9, color=MUTED)
ax_qq.set_title('Q-Q Plot Residual', fontsize=11,
                fontweight='bold', color=ORANGE, pad=8)
ax_qq.grid(True, alpha=0.3)
ax_qq.spines[['top','right']].set_visible(False)

# ── Panel D: Metrik Kartu ─────────────────────────────────────
ax_met = fig3.add_subplot(gs3[1, :])
ax_met.set_axis_off()

metrics = [
    ('R² Score',    f'{r2:.4f}',  f'{r2*100:.1f}% variance\nexplained',   ACCENT),
    ('RMSE',        f'{rmse:.4f}', 'Root Mean\nSquared Error',              GREEN),
    ('MAE',         f'{mae:.4f}',  'Mean Absolute\nError',                  ORANGE),
    ('Intercept',   f'{model.intercept_:.4f}', 'Nilai awal\nwhen X=0',     PURPLE),
    ('Train Size',  f'{len(X_train)}',  'Records\ntraining',                MUTED),
    ('Test Size',   f'{len(X_test)}',   'Records\ntesting',                 MUTED),
]

card_w, card_h = 0.14, 0.70
gap = (1 - len(metrics) * card_w) / (len(metrics) + 1)

for k, (title, val, desc, col) in enumerate(metrics):
    x0 = gap + k * (card_w + gap)
    rect = plt.Rectangle((x0, 0.05), card_w, card_h,
                          transform=ax_met.transAxes,
                          facecolor=DARK_BG, edgecolor=col,
                          linewidth=1.5, zorder=1, clip_on=False)
    ax_met.add_patch(rect)
    cx = x0 + card_w / 2
    ax_met.text(cx, 0.80, title, transform=ax_met.transAxes,
                ha='center', va='center', fontsize=9, color=MUTED, clip_on=False)
    ax_met.text(cx, 0.52, val,  transform=ax_met.transAxes,
                ha='center', va='center', fontsize=16, fontweight='bold',
                color=col, clip_on=False)
    ax_met.text(cx, 0.22, desc, transform=ax_met.transAxes,
                ha='center', va='center', fontsize=8, color=MUTED,
                multialignment='center', clip_on=False)

plt.savefig('/mnt/user-data/outputs/3_evaluasi_model.png',
            dpi=150, bbox_inches='tight', facecolor=DARK_BG)
print("✅ Gambar 3 disimpan: 3_evaluasi_model.png")

# ══════════════════════════════════════════════════════════════
#  8. RINGKASAN AKHIR
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  RINGKASAN HASIL")
print("=" * 60)
print(f"  Model   : Multiple Linear Regression")
print(f"  Dataset : 500 records, 5 variabel X, 1 variabel Y")
print(f"  Split   : 80% train ({len(X_train)}) / 20% test ({len(X_test)})")
print(f"  R²      : {r2:.4f}  → model menjelaskan {r2*100:.1f}% variasi gol")
print(f"  RMSE    : {rmse:.4f} gol")
print(f"  MAE     : {mae:.4f} gol")
print(f"\n  Variabel paling berpengaruh:")
for _, row in coef_df.head(3).iterrows():
    arah = '▲ positif' if row['Koefisien'] > 0 else '▼ negatif'
    print(f"    • {row['Feature']:20s}: {row['Koefisien']:+.4f}  ({arah})")
print("\n✅ Semua visualisasi berhasil disimpan!")
EOF