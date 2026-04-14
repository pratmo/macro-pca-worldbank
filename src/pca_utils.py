"""
pca_utils.py
────────────
Reusable helper functions for PCA-based macro analysis.
Import in notebook or other scripts as:
    from src.pca_utils import plot_scree, plot_loadings, get_factor_summary
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame, features: list, log_cols: list = None) -> pd.DataFrame:
    """
    Full preprocessing pipeline: log-transform → impute → standardize.

    Parameters
    ----------
    df       : raw DataFrame
    features : list of feature column names
    log_cols : columns to log1p-transform before scaling (e.g. GNI per Capita)

    Returns
    -------
    X_scaled : standardized DataFrame, same index as df
    """
    X = df[features].copy()

    if log_cols:
        for col in log_cols:
            if col in X.columns:
                X[col] = np.log1p(X[col])

    imputer = SimpleImputer(strategy='median')
    X_imp   = pd.DataFrame(imputer.fit_transform(X), columns=features, index=df.index)

    scaler  = StandardScaler()
    X_sc    = pd.DataFrame(scaler.fit_transform(X_imp), columns=features, index=df.index)

    return X_sc


# ─────────────────────────────────────────────────────────────────────────────
# PCA fit + summary
# ─────────────────────────────────────────────────────────────────────────────

def fit_pca(X_scaled: pd.DataFrame, random_state: int = 42):
    """
    Fit full PCA and return (pca, pc_scores_df, summary_df).

    Returns
    -------
    pca        : fitted sklearn PCA object
    pc_df      : DataFrame of PC scores, same index as X_scaled
    summary    : DataFrame with eigenvalue / variance per PC
    """
    pca    = PCA(random_state=random_state)
    scores = pca.fit_transform(X_scaled)
    n      = pca.n_components_
    var    = pca.explained_variance_ratio_ * 100

    pc_df  = pd.DataFrame(scores,
                          columns=[f'PC{i+1}' for i in range(n)],
                          index=X_scaled.index)

    summary = pd.DataFrame({
        'PC':               [f'PC{i+1}' for i in range(n)],
        'Eigenvalue':       pca.explained_variance_.round(4),
        'Var Explained (%)': var.round(2),
        'Cumulative (%)':   np.cumsum(var).round(2),
        'Keep (Kaiser)':    ['✓' if e > 1 else '✗' for e in pca.explained_variance_],
    })

    return pca, pc_df, summary


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_scree(pca: PCA, save_path: str = None, figsize=(13, 5)):
    """Scree plot: individual + cumulative variance."""
    var_each  = pca.explained_variance_ratio_ * 100
    var_cumul = np.cumsum(var_each)
    eigenvals = pca.explained_variance_
    kaiser_n  = int((eigenvals > 1).sum())
    pcs_labels = [f'PC{i+1}' for i in range(len(var_each))]

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    axes[0].bar(pcs_labels, var_each, color='#1565C0', alpha=0.82,
                edgecolor='white', width=0.65)
    for i, val in enumerate(var_each):
        if val > 1.5:
            axes[0].text(i, val + 0.2, f'{val:.1f}%', ha='center',
                         fontsize=9, fontweight='bold', color='#1565C0')
    axes[0].set(xlabel='Principal Component', ylabel='Variance Explained (%)',
                title='Individual Variance per PC\n(Scree Plot)')

    axes[1].plot(range(len(var_cumul)), var_cumul, 'o-', color='#1565C0',
                 lw=2.5, markersize=9, markerfacecolor='white', markeredgewidth=2.2)
    axes[1].fill_between(range(len(var_cumul)), var_cumul, alpha=0.12, color='#1565C0')
    axes[1].axhline(90, color='#E24B4A', ls='--', lw=1.8, label='90% threshold')
    axes[1].axvline(kaiser_n - 1, color='#0F6E56', ls='--', lw=1.6,
                    label=f'Kaiser: {kaiser_n} PCs')
    for i, val in enumerate(var_cumul):
        axes[1].text(i, val + 1.2, f'{val:.0f}%', ha='center', fontsize=8)
    axes[1].set(xlabel='Number of Components', ylabel='Cumulative Variance (%)',
                title=f'Cumulative Explained Variance')
    axes[1].set_ylim(0, 110)
    axes[1].legend(fontsize=9)
    axes[1].set_xticks(range(len(pcs_labels)))
    axes[1].set_xticklabels(pcs_labels, fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_loadings(pca: PCA, feature_names: list, n_pcs: int = None,
                  save_path: str = None):
    """Heatmap of feature loadings (eigenvector components)."""
    n_pcs     = n_pcs or int((pca.explained_variance_ > 1).sum())
    loadings  = pd.DataFrame(
        pca.components_[:n_pcs].T,
        index=feature_names,
        columns=[f'PC{i+1}' for i in range(n_pcs)]
    )
    fig, ax = plt.subplots(figsize=(max(8, n_pcs * 2), len(feature_names) * 0.65 + 1.5))
    sns.heatmap(loadings, ax=ax, cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                annot=True, fmt='.3f', annot_kws={'size': 10, 'weight': 'bold'},
                linewidths=0.5, linecolor='white',
                cbar_kws={'label': 'Loading weight', 'shrink': 0.8})
    ax.set_title(f'PCA Feature Loadings ({n_pcs} factors by Kaiser criterion)',
                 fontsize=12, fontweight='bold', pad=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return loadings


def plot_biplot(pc_df: pd.DataFrame, pca: PCA, feature_names: list,
                color_col: str = 'income_group',
                color_map: dict = None, n_label: int = 14,
                arrow_scale: float = 2.0, save_path: str = None,
                title: str = None):
    """
    Biplot: country scatter (PC1 vs PC2) + loading arrows.
    pc_df must have 'PC1', 'PC2', 'country_name', and color_col columns.
    """
    var_each = pca.explained_variance_ratio_ * 100
    if color_map is None:
        unique_vals = pc_df[color_col].dropna().unique()
        palette = plt.get_cmap('tab10')
        color_map = {v: palette(i) for i, v in enumerate(unique_vals)}

    from matplotlib.patheffects import withStroke
    pe = [withStroke(linewidth=2.2, foreground='white')]

    fig, ax = plt.subplots(figsize=(15, 11))

    for group, color in color_map.items():
        mask = pc_df[color_col] == group
        if mask.sum() == 0:
            continue
        ax.scatter(pc_df.loc[mask, 'PC1'], pc_df.loc[mask, 'PC2'],
                   c=color, s=70, alpha=0.78, label=group,
                   edgecolors='white', linewidths=0.6, zorder=5)

    to_label = pd.concat([
        pc_df.nlargest(n_label // 2, 'PC1'),  pc_df.nsmallest(n_label // 2, 'PC1'),
        pc_df.nlargest(n_label // 2, 'PC2'),  pc_df.nsmallest(n_label // 2, 'PC2'),
    ]).drop_duplicates()

    for idx, row in to_label.iterrows():
        name = row.get('country_name', idx)
        if pd.isna(name):
            name = idx
        ax.annotate(name, xy=(row['PC1'], row['PC2']),
                    xytext=(5, 4), textcoords='offset points',
                    fontsize=8, color='#212121', path_effects=pe, zorder=10)

    for j, feat in enumerate(feature_names):
        dx = pca.components_[0, j] * arrow_scale
        dy = pca.components_[1, j] * arrow_scale
        ax.annotate('', xy=(dx, dy), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='->', color='#8B0000', lw=1.5, alpha=0.75))
        ax.text(dx * 1.1, dy * 1.1, feat, fontsize=7.5, color='#8B0000',
                fontweight='bold', ha='center', va='center')

    ax.axhline(0, color='gray', lw=0.8, alpha=0.45)
    ax.axvline(0, color='gray', lw=0.8, alpha=0.45)
    ax.set_xlabel(f'PC1 — {var_each[0]:.1f}% variance', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'PC2 — {var_each[1]:.1f}% variance', fontsize=12, fontweight='bold')
    ax.set_title(title or f'Biplot: Countries in Macro Factor Space',
                 fontsize=13, fontweight='bold')
    ax.legend(title=color_col.replace('_', ' ').title(), fontsize=10,
              framealpha=0.92, loc='lower right')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Factor summary helper
# ─────────────────────────────────────────────────────────────────────────────

def get_factor_summary(loadings: pd.DataFrame, threshold: float = 0.35) -> pd.DataFrame:
    """
    For each PC, return the dominant features (|loading| > threshold).

    Returns a DataFrame with columns: PC, Positive, Negative
    """
    rows = []
    for col in loadings.columns:
        pos = loadings[col][loadings[col] >  threshold].sort_values(ascending=False)
        neg = loadings[col][loadings[col] < -threshold].sort_values()
        rows.append({
            'PC':       col,
            'Positive': ', '.join([f'{k}({v:+.2f})' for k, v in pos.items()]),
            'Negative': ', '.join([f'{k}({v:+.2f})' for k, v in neg.items()]),
        })
    return pd.DataFrame(rows)
