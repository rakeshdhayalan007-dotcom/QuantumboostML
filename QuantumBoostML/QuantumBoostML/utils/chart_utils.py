"""
Chart generation utilities using Matplotlib/Seaborn.
All charts use sampled data for performance.
"""
import os
import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

CHART_DIR = os.path.join(os.path.dirname(__file__), '..', 'static', 'charts')
os.makedirs(CHART_DIR, exist_ok=True)

BLUE_PALETTE = ['#1e40af', '#3b82f6', '#60a5fa', '#93c5fd', '#bfdbfe']
RISK_COLORS = {'Low': '#22c55e', 'Medium': '#f59e0b', 'High': '#ef4444'}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.facecolor': '#f8faff',
    'figure.facecolor': 'white',
    'grid.color': '#e5e7eb',
    'grid.alpha': 0.7,
})


def _save_fig(fig, name):
    path = os.path.join(CHART_DIR, name)
    fig.savefig(path, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=90, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return f"data:image/png;base64,{encoded}"


def generate_all_charts(df, sample_size=500):
    """Generate bar, pie, line charts from dataframe. Returns dict of base64 images."""
    if df is None or df.empty:
        return {}

    sample = df.sample(min(len(df), sample_size), random_state=42) if len(df) > sample_size else df
    numeric_cols = sample.select_dtypes(include=[np.number]).columns.tolist()

    charts = {}

    # 1. Bar chart – top 6 feature means
    if len(numeric_cols) >= 2:
        top_cols = numeric_cols[:6]
        means = sample[top_cols].mean()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bars = ax.bar(range(len(means)), means.values, color=BLUE_PALETTE * 2, edgecolor='white', linewidth=0.5)
        ax.set_xticks(range(len(means)))
        ax.set_xticklabels([c.replace('_', ' ')[:12] for c in means.index],
                           rotation=30, ha='right', fontsize=9)
        ax.set_title('Feature Mean Values (Sample)', fontweight='bold', fontsize=12,
                     color='#1e3a8a', pad=10)
        ax.set_ylabel('Mean Value', color='#374151', fontsize=9)
        ax.yaxis.grid(True, alpha=0.5)
        ax.set_axisbelow(True)
        for bar, val in zip(bars, means.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=7.5, color='#374151')
        fig.tight_layout()
        charts['bar'] = fig_to_base64(fig)

    # 2. Pie chart – value distribution of first categorical-like column
    pie_col = None
    for col in df.columns:
        if df[col].nunique() <= 6 and df[col].nunique() >= 2:
            pie_col = col
            break
    if pie_col is None and numeric_cols:
        # Bin first numeric col
        col = numeric_cols[0]
        sample = sample.copy()
        sample['_bin'] = pd.cut(sample[col], bins=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        pie_col = '_bin'

    if pie_col:
        counts = sample[pie_col].value_counts()
        if len(counts) >= 2:
            fig, ax = plt.subplots(figsize=(6, 5))
            wedges, texts, autotexts = ax.pie(
                counts.values,
                labels=[str(l)[:12] for l in counts.index],
                autopct='%1.1f%%',
                colors=BLUE_PALETTE[:len(counts)],
                startangle=140,
                wedgeprops={'edgecolor': 'white', 'linewidth': 1.5},
                pctdistance=0.82,
            )
            for t in autotexts:
                t.set_fontsize(9)
                t.set_color('#1e3a8a')
            ax.set_title(f'Distribution: {pie_col.replace("_"," ").title()}',
                         fontweight='bold', fontsize=11, color='#1e3a8a', pad=12)
            fig.tight_layout()
            charts['pie'] = fig_to_base64(fig)

    # 3. Line chart – first 2 numeric cols trend (rolling mean)
    if len(numeric_cols) >= 2:
        col1, col2 = numeric_cols[0], numeric_cols[1]
        line_df = sample[[col1, col2]].reset_index(drop=True).rolling(window=max(1, len(sample)//30)).mean()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(line_df[col1], color='#1e40af', linewidth=1.8, label=col1.replace('_', ' ')[:16], alpha=0.9)
        ax.plot(line_df[col2], color='#f59e0b', linewidth=1.8, label=col2.replace('_', ' ')[:16], alpha=0.9)
        ax.set_title('Feature Trend (Rolling Average)', fontweight='bold', fontsize=11,
                     color='#1e3a8a', pad=8)
        ax.legend(fontsize=8)
        ax.yaxis.grid(True, alpha=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel('Sample Index', fontsize=9, color='#374151')
        fig.tight_layout()
        charts['line'] = fig_to_base64(fig)

    # 4. Correlation heatmap
    if len(numeric_cols) >= 3:
        top_n = numeric_cols[:8]
        corr = sample[top_n].corr()
        fig, ax = plt.subplots(figsize=(7, 5.5))
        sns.heatmap(corr, ax=ax, cmap='Blues', annot=True, fmt='.2f',
                    linewidths=0.5, linecolor='white',
                    annot_kws={'size': 7},
                    cbar_kws={'shrink': 0.8})
        ax.set_title('Feature Correlation Matrix', fontweight='bold',
                     fontsize=11, color='#1e3a8a', pad=8)
        ax.tick_params(axis='x', rotation=35, labelsize=7)
        ax.tick_params(axis='y', rotation=0, labelsize=7)
        fig.tight_layout()
        charts['heatmap'] = fig_to_base64(fig)

    return charts


def generate_feature_importance_chart(feat_imp):
    """Bar chart for feature importance."""
    if not feat_imp:
        return None
    names = [f[0].replace('_', ' ')[:18] for f in feat_imp[:8]]
    values = [f[1] * 100 for f in feat_imp[:8]]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors_list = [BLUE_PALETTE[i % len(BLUE_PALETTE)] for i in range(len(names))]
    bars = ax.barh(names[::-1], values[::-1], color=colors_list[::-1], edgecolor='white')
    ax.set_xlabel('Importance (%)', fontsize=9, color='#374151')
    ax.set_title('Feature Importance (Random Forest)', fontweight='bold',
                 fontsize=11, color='#1e3a8a', pad=8)
    for bar, val in zip(bars, values[::-1]):
        ax.text(val + 0.2, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=8, color='#374151')
    ax.xaxis.grid(True, alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig_to_base64(fig)
