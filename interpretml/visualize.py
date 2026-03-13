"""
InterpretML — Visualization Modules
Matplotlib-based summary plots, dependence graphs, and drift heatmaps.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import shap


class InterpretVisualizer:
    """Visualization module for model interpretability.

    Generates publication-quality plots for SHAP analysis:
    - Summary plots (beeswarm): feature importance + direction of effect
    - Dependence plots: how one feature affects predictions
    - Force plots: explain individual predictions
    - Drift comparison heatmaps
    """

    def __init__(self, figsize=(12, 8), dpi=150, style='seaborn-v0_8-whitegrid'):
        self.figsize = figsize
        self.dpi = dpi
        try:
            plt.style.use(style)
        except OSError:
            plt.style.use('default')

    def summary_plot(self, shap_values, X, feature_names=None, save_path=None):
        """Generate SHAP summary (beeswarm) plot.

        Shows feature importance AND direction of effect:
        - Y-axis: features sorted by importance
        - X-axis: SHAP value (impact on prediction)
        - Color: feature value (red=high, blue=low)

        Args:
            shap_values: SHAP values array
            X: Feature data
            feature_names: Optional feature names
            save_path: Optional save path
        """
        plt.figure(figsize=self.figsize)
        shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

    def dependence_plot(self, shap_values, X, feature_idx, feature_names=None,
                        save_path=None):
        """Generate SHAP dependence plot for a specific feature.

        Shows how a feature's value relates to its SHAP value (impact).
        Reveals non-linear relationships and interactions.

        Args:
            shap_values: SHAP values array
            X: Feature data
            feature_idx: Feature index or name
            feature_names: Optional feature names
            save_path: Optional save path
        """
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(feature_idx, shap_values, X,
                            feature_names=feature_names, show=False)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

    def importance_bar_plot(self, feature_importance, top_n=15, save_path=None):
        """Bar chart of feature importance.

        Args:
            feature_importance: List of (name, importance) tuples
            top_n: Number of top features to show
            save_path: Optional save path
        """
        top_features = feature_importance[:top_n]
        names = [f[0] for f in top_features]
        values = [f[1] for f in top_features]

        fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.4)))
        bars = ax.barh(range(len(names)), values, color='#1f77b4', alpha=0.8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xlabel('Mean |SHAP Value|')
        ax.set_title('Feature Importance (SHAP)')
        ax.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

    def drift_heatmap(self, drifted_features, save_path=None):
        """Visualize drifted features with KS statistics.

        Args:
            drifted_features: List of (name, ks_stat, p_value)
            save_path: Optional save path
        """
        if not drifted_features:
            return

        names = [f[0] for f in drifted_features]
        ks_stats = [f[1] for f in drifted_features]
        p_values = [f[2] for f in drifted_features]

        fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.5)))

        colors = ['#d32f2f' if p < 0.01 else '#ff9800' if p < 0.05 else '#4caf50'
                  for p in p_values]

        bars = ax.barh(range(len(names)), ks_stats, color=colors, alpha=0.85)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xlabel('KS Statistic')
        ax.set_title('Feature Drift Detection (KS-Test)')

        # Add p-value annotations
        for i, (bar, pval) in enumerate(zip(bars, p_values)):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    f'p={pval:.4f}', va='center', fontsize=9)

        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

    def confusion_heatmap(self, confusion_matrix, class_names=None, save_path=None):
        """Visualize confusion matrix as heatmap.

        Args:
            confusion_matrix: numpy array (n_classes, n_classes)
            class_names: Optional class labels
            save_path: Optional save path
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(confusion_matrix, cmap='Blues', aspect='auto')

        n_classes = confusion_matrix.shape[0]
        if class_names is None:
            class_names = [str(i) for i in range(n_classes)]

        ax.set_xticks(range(n_classes))
        ax.set_yticks(range(n_classes))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')

        # Add text annotations
        for i in range(n_classes):
            for j in range(n_classes):
                color = 'white' if confusion_matrix[i, j] > confusion_matrix.max() / 2 else 'black'
                ax.text(j, i, str(confusion_matrix[i, j]),
                       ha='center', va='center', color=color, fontsize=12)

        plt.colorbar(im)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
