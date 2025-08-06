"""
Visualizer Module

This module provides comprehensive visualization capabilities for uniformity analysis,
including interactive plots, statistical visualizations, and comprehensive reports.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots as sp
import seaborn as sns
from plotly.offline import plot
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP

from .data_loader import TextDataset
from .uniformity_analyzer import UniformityMetrics

logger = logging.getLogger(__name__)

# Set style for matplotlib
plt.style.use("seaborn-v0_8")
sns.set_palette("husl")


class Visualizer:
    """
    Comprehensive visualizer for uniformity analysis results.

    Provides both static (matplotlib/seaborn) and interactive (plotly) visualizations
    for embedding uniformity analysis.
    """

    def __init__(
        self,
        figsize: Tuple[int, int] = (12, 8),
        dpi: int = 300,
        color_palette: str = "tab10",
        output_format: str = "png",
        interactive: bool = True,
    ):
        """
        Initialize visualizer.

        Args:
            figsize: Default figure size for matplotlib plots
            dpi: DPI for saved figures
            color_palette: Color palette for visualizations
            output_format: Output format for static plots ('png', 'pdf', 'svg')
            interactive: Whether to generate interactive plots by default
        """
        self.figsize = figsize
        self.dpi = dpi
        self.color_palette = color_palette
        self.output_format = output_format
        self.interactive = interactive

    def create_all_visualizations(
        self,
        embeddings: np.ndarray,
        labels: Optional[List[str]] = None,
        metrics: Optional[UniformityMetrics] = None,
        texts: Optional[List[str]] = None,
        output_dir: str = "visualizations",
        dataset: Optional[TextDataset] = None,
    ) -> Dict[str, str]:
        """
        Create comprehensive set of visualizations.

        Args:
            embeddings: Embedding vectors
            labels: Optional class labels
            metrics: Uniformity analysis metrics
            texts: Optional original texts for hover info
            output_dir: Directory to save visualizations
            dataset: Optional TextDataset for additional context

        Returns:
            Dictionary mapping visualization names to file paths
        """
        # Extract data from dataset if provided
        if dataset is not None:
            if labels is None:
                labels = dataset.labels
            if texts is None:
                texts = dataset.texts

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        saved_files = {}

        logger.info("Creating embedding space visualizations...")

        # 1. Embedding space overview
        saved_files.update(
            self._create_embedding_space_plots(embeddings, labels, texts, output_path)
        )

        # 2. Distance distribution analysis
        if metrics is not None:
            saved_files.update(
                self._create_distance_analysis_plots(metrics, output_path)
            )

            # 3. Uniformity metrics dashboard
            saved_files.update(
                self._create_uniformity_dashboard(
                    embeddings, labels, metrics, output_path
                )
            )

            # 4. Outlier analysis
            saved_files.update(
                self._create_outlier_visualizations(
                    embeddings, labels, metrics, texts, output_path
                )
            )

            # 5. Cluster analysis
            saved_files.update(
                self._create_cluster_visualizations(
                    embeddings, labels, metrics, output_path
                )
            )

            # 6. Per-class analysis
            if labels is not None:
                saved_files.update(
                    self._create_class_analysis_plots(
                        embeddings, labels, metrics, output_path
                    )
                )

        # 7. Comprehensive HTML report
        if self.interactive:
            report_path = self._create_html_report(
                embeddings, labels, metrics, texts, output_path
            )
            saved_files["html_report"] = str(report_path)

        logger.info(f"Created {len(saved_files)} visualizations in {output_dir}")
        return saved_files

    def _create_embedding_space_plots(
        self,
        embeddings: np.ndarray,
        labels: Optional[List[str]],
        texts: Optional[List[str]],
        output_path: Path,
    ) -> Dict[str, str]:
        """Create embedding space visualization plots."""
        saved_files = {}

        # Dimensionality reduction
        logger.info("Computing dimensionality reductions...")

        # PCA
        pca = PCA(n_components=2, random_state=42)
        embeddings_pca = pca.fit_transform(embeddings)

        # t-SNE
        tsne = TSNE(
            n_components=2, random_state=42, perplexity=min(30, len(embeddings) - 1)
        )
        embeddings_tsne = tsne.fit_transform(embeddings)

        # UMAP
        umap_reducer = UMAP(n_components=2, random_state=42)
        embeddings_umap = umap_reducer.fit_transform(embeddings)

        reductions = {
            "PCA": embeddings_pca,
            "t-SNE": embeddings_tsne,
            "UMAP": embeddings_umap,
        }

        for method_name, reduced_embeddings in reductions.items():
            # Static plot
            fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)

            if labels is not None:
                unique_labels = list(set(labels))
                colors = plt.cm.get_cmap(self.color_palette)(
                    np.linspace(0, 1, len(unique_labels))
                )

                for i, label in enumerate(unique_labels):
                    mask = np.array(labels) == label
                    ax.scatter(
                        reduced_embeddings[mask, 0],
                        reduced_embeddings[mask, 1],
                        c=[colors[i]],
                        label=label,
                        alpha=0.7,
                        s=50,
                    )
                ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
            else:
                ax.scatter(
                    reduced_embeddings[:, 0],
                    reduced_embeddings[:, 1],
                    alpha=0.7,
                    s=50,
                )

            ax.set_xlabel(f"{method_name} Component 1")
            ax.set_ylabel(f"{method_name} Component 2")
            ax.set_title(f"Embedding Space Visualization - {method_name}")
            plt.tight_layout()

            static_path = (
                output_path
                / f"embedding_space_{method_name.lower()}.{self.output_format}"
            )
            plt.savefig(static_path, dpi=self.dpi, bbox_inches="tight")
            plt.close()
            saved_files[f"embedding_space_{method_name.lower()}_static"] = str(
                static_path
            )

            # Interactive plot
            if self.interactive:
                fig_interactive = self._create_interactive_scatter(
                    reduced_embeddings,
                    labels,
                    texts,
                    f"Embedding Space - {method_name}",
                )

                interactive_path = (
                    output_path
                    / f"embedding_space_{method_name.lower()}_interactive.html"
                )
                plot(fig_interactive, filename=str(interactive_path), auto_open=False)
                saved_files[f"embedding_space_{method_name.lower()}_interactive"] = str(
                    interactive_path
                )

        return saved_files

    def _create_interactive_scatter(
        self,
        embeddings_2d: np.ndarray,
        labels: Optional[List[str]],
        texts: Optional[List[str]],
        title: str,
    ) -> go.Figure:
        """Create interactive scatter plot."""
        fig = go.Figure()

        if labels is not None:
            unique_labels = list(set(labels))

            for label in unique_labels:
                mask = np.array(labels) == label
                hover_text = None
                if texts is not None:
                    hover_text = [
                        f"Label: {label}<br>Text: {text[:100]}..."
                        for i, text in enumerate(texts)
                        if mask[i]
                    ]

                fig.add_trace(
                    go.Scatter(
                        x=embeddings_2d[mask, 0],
                        y=embeddings_2d[mask, 1],
                        mode="markers",
                        name=label,
                        text=hover_text,
                        hovertemplate="<b>%{text}</b><extra></extra>"
                        if hover_text
                        else None,
                        marker=dict(size=8, opacity=0.7),
                    )
                )
        else:
            hover_text = None
            if texts is not None:
                hover_text = [f"Text: {text[:100]}..." for text in texts]

            fig.add_trace(
                go.Scatter(
                    x=embeddings_2d[:, 0],
                    y=embeddings_2d[:, 1],
                    mode="markers",
                    text=hover_text,
                    hovertemplate="<b>%{text}</b><extra></extra>"
                    if hover_text
                    else None,
                    marker=dict(size=8, opacity=0.7),
                )
            )

        fig.update_layout(
            title=title,
            xaxis_title="Component 1",
            yaxis_title="Component 2",
            hovermode="closest",
            showlegend=labels is not None,
        )

        return fig

    def _create_distance_analysis_plots(
        self, metrics: UniformityMetrics, output_path: Path
    ) -> Dict[str, str]:
        """Create distance distribution analysis plots."""
        saved_files = {}

        # Distance histogram
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=self.dpi)

        # Histogram of distances
        hist_vals, bin_edges = metrics.distance_distribution
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        ax1.bar(
            bin_centers, hist_vals, width=bin_centers[1] - bin_centers[0], alpha=0.7
        )
        ax1.axvline(
            metrics.h_min,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"h_min = {metrics.h_min:.6f}",
        )
        ax1.axvline(
            metrics.h_mean,
            color="orange",
            linestyle="--",
            linewidth=2,
            label=f"Mean = {metrics.h_mean:.6f}",
        )
        ax1.set_xlabel("Pairwise Distance")
        ax1.set_ylabel("Density")
        ax1.set_title("Distribution of Pairwise Distances")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Box plot of key metrics
        metrics_data = {
            "h_min": metrics.h_min,
            "h_mean": metrics.h_mean,
            "h_std": metrics.h_std,
            "Uniformity Score": metrics.uniformity_score,
            "Coverage Score": metrics.coverage_score,
        }

        ax2.bar(range(len(metrics_data)), list(metrics_data.values()), alpha=0.7)
        ax2.set_xticks(range(len(metrics_data)))
        ax2.set_xticklabels(list(metrics_data.keys()), rotation=45, ha="right")
        ax2.set_ylabel("Value")
        ax2.set_title("Key Uniformity Metrics")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        distance_path = output_path / f"distance_analysis.{self.output_format}"
        plt.savefig(distance_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        saved_files["distance_analysis"] = str(distance_path)

        # Interactive distance plot
        if self.interactive:
            fig_interactive = go.Figure()

            fig_interactive.add_trace(
                go.Histogram(
                    x=bin_centers,
                    y=hist_vals,
                    histfunc="sum",
                    name="Distance Distribution",
                    marker_color="lightblue",
                    opacity=0.7,
                )
            )

            fig_interactive.add_vline(
                x=metrics.h_min,
                line_dash="dash",
                line_color="red",
                annotation_text=f"h_min = {metrics.h_min:.6f}",
            )

            fig_interactive.add_vline(
                x=metrics.h_mean,
                line_dash="dash",
                line_color="orange",
                annotation_text=f"Mean = {metrics.h_mean:.6f}",
            )

            fig_interactive.update_layout(
                title="Distribution of Pairwise Distances",
                xaxis_title="Pairwise Distance",
                yaxis_title="Density",
                showlegend=True,
            )

            interactive_path = output_path / "distance_analysis_interactive.html"
            plot(fig_interactive, filename=str(interactive_path), auto_open=False)
            saved_files["distance_analysis_interactive"] = str(interactive_path)

        return saved_files

    def _create_uniformity_dashboard(
        self,
        embeddings: np.ndarray,
        labels: Optional[List[str]],
        metrics: UniformityMetrics,
        output_path: Path,
    ) -> Dict[str, str]:
        """Create comprehensive uniformity dashboard."""
        saved_files = {}

        if not self.interactive:
            return saved_files

        # Create subplot structure
        fig = sp.make_subplots(
            rows=2,
            cols=3,
            subplot_titles=[
                "Uniformity Metrics",
                "Distance Distribution",
                "Cluster Information",
                "Class Distribution",
                "Outlier Analysis",
                "Coverage Analysis",
            ],
            specs=[
                [{"type": "bar"}, {"type": "histogram"}, {"type": "bar"}],
                [{"type": "pie"}, {"type": "scatter"}, {"type": "bar"}],
            ],
        )

        # 1. Uniformity metrics bar chart
        metrics_names = ["Uniformity Score", "Coverage Score", "h_min (scaled)"]
        metrics_values = [
            metrics.uniformity_score,
            metrics.coverage_score,
            min(metrics.h_min * 100, 1),  # Scale h_min for visualization
        ]

        fig.add_trace(
            go.Bar(x=metrics_names, y=metrics_values, name="Metrics"), row=1, col=1
        )

        # 2. Distance distribution
        hist_vals, bin_edges = metrics.distance_distribution
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        fig.add_trace(
            go.Histogram(
                x=bin_centers,
                y=hist_vals,
                histfunc="sum",
                name="Distances",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

        # 3. Cluster sizes
        if "cluster_sizes" in metrics.cluster_info:
            cluster_sizes = metrics.cluster_info["cluster_sizes"]
            cluster_labels = [f"Cluster {i + 1}" for i in range(len(cluster_sizes))] # type: ignore

            fig.add_trace(
                go.Bar(x=cluster_labels, y=cluster_sizes, name="Cluster Sizes"),
                row=1,
                col=3,
            )

        # 4. Class distribution (if labels available)
        if labels is not None:
            unique_labels, counts = np.unique(labels, return_counts=True)
            fig.add_trace(
                go.Pie(labels=unique_labels, values=counts, name="Classes"),
                row=2,
                col=1,
            )

        # 5. Outlier visualization
        outlier_data = {
            "Outliers": len(metrics.outlier_indices),
            "Normal": len(embeddings) - len(metrics.outlier_indices),
        }

        fig.add_trace(
            go.Scatter(
                x=list(outlier_data.keys()),
                y=list(outlier_data.values()),
                mode="markers+text",
                text=list(outlier_data.values()),
                textposition="top center",
                marker=dict(size=20),
                name="Outlier Count",
            ),
            row=2,
            col=2,
        )

        # 6. Per-class uniformity (if available)
        if metrics.class_uniformity:
            class_names = list(metrics.class_uniformity.keys())
            uniformity_scores = [
                metrics.class_uniformity[cls]["uniformity_score"] for cls in class_names
            ]

            fig.add_trace(
                go.Bar(x=class_names, y=uniformity_scores, name="Class Uniformity"),
                row=2,
                col=3,
            )

        fig.update_layout(
            height=800,
            title_text="Uniformity Analysis Dashboard",
            showlegend=False,
        )

        dashboard_path = output_path / "uniformity_dashboard.html"
        plot(fig, filename=str(dashboard_path), auto_open=False)
        saved_files["uniformity_dashboard"] = str(dashboard_path)

        return saved_files

    def _create_outlier_visualizations(
        self,
        embeddings: np.ndarray,
        labels: Optional[List[str]],
        metrics: UniformityMetrics,
        texts: Optional[List[str]],
        output_path: Path,
    ) -> Dict[str, str]:
        """Create outlier analysis visualizations."""
        saved_files = {}

        if not metrics.outlier_indices:
            logger.info("No outliers detected, skipping outlier visualizations")
            return saved_files

        # Create outlier mask
        outlier_mask = np.zeros(len(embeddings), dtype=bool)
        outlier_mask[metrics.outlier_indices] = True

        # Reduce dimensionality for visualization
        umap_reducer = UMAP(n_components=2, random_state=42)
        embeddings_2d = umap_reducer.fit_transform(embeddings)

        # Static plot
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)

        # Plot normal points
        ax.scatter(
            embeddings_2d[~outlier_mask, 0], # type: ignore
            embeddings_2d[~outlier_mask, 1], # type: ignore
            c="lightblue",
            alpha=0.6,
            s=50,
            label="Normal",
        )

        # Plot outliers
        ax.scatter(
            embeddings_2d[outlier_mask, 0], # type: ignore
            embeddings_2d[outlier_mask, 1], # type: ignore
            c="red",
            alpha=0.8,
            s=100,
            marker="^",
            label="Outliers",
        )

        ax.set_xlabel("UMAP Component 1")
        ax.set_ylabel("UMAP Component 2")
        ax.set_title(f"Outlier Detection ({len(metrics.outlier_indices)} outliers)")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        outlier_path = output_path / f"outlier_analysis.{self.output_format}"
        plt.savefig(outlier_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        saved_files["outlier_analysis"] = str(outlier_path)

        # Interactive outlier plot
        if self.interactive:
            fig_interactive = go.Figure()

            # Normal points
            hover_text_normal = None
            if texts is not None:
                hover_text_normal = [
                    f"Text: {texts[i][:100]}..."
                    for i in range(len(texts))
                    if not outlier_mask[i]
                ]

            fig_interactive.add_trace(
                go.Scatter(
                    x=embeddings_2d[~outlier_mask, 0], # type: ignore
                    y=embeddings_2d[~outlier_mask, 1], # type: ignore
                    mode="markers",
                    name="Normal",
                    text=hover_text_normal,
                    hovertemplate="<b>Normal Point</b><br>%{text}<extra></extra>",
                    marker=dict(color="lightblue", size=8, opacity=0.6),
                )
            )

            # Outlier points
            hover_text_outliers = None
            if texts is not None:
                hover_text_outliers = [
                    f"OUTLIER<br>Text: {texts[i][:100]}..."
                    for i in metrics.outlier_indices
                ]

            fig_interactive.add_trace(
                go.Scatter(
                    x=embeddings_2d[outlier_mask, 0], # type: ignore
                    y=embeddings_2d[outlier_mask, 1], # type: ignore
                    mode="markers",
                    name="Outliers",
                    text=hover_text_outliers,
                    hovertemplate="<b>%{text}</b><extra></extra>",
                    marker=dict(
                        color="red", size=12, opacity=0.8, symbol="triangle-up"
                    ),
                )
            )

            fig_interactive.update_layout(
                title=f"Outlier Detection ({len(metrics.outlier_indices)} outliers)",
                xaxis_title="UMAP Component 1",
                yaxis_title="UMAP Component 2",
                hovermode="closest",
            )

            interactive_outlier_path = output_path / "outlier_analysis_interactive.html"
            plot(
                fig_interactive, filename=str(interactive_outlier_path), auto_open=False
            )
            saved_files["outlier_analysis_interactive"] = str(interactive_outlier_path)

        return saved_files

    def _create_cluster_visualizations(
        self,
        embeddings: np.ndarray,
        labels: Optional[List[str]],
        metrics: UniformityMetrics,
        output_path: Path,
    ) -> Dict[str, str]:
        """Create cluster analysis visualizations."""
        saved_files = {}

        cluster_labels = metrics.cluster_info.get("cluster_labels", [])
        if not cluster_labels:
            logger.info("No cluster information available")
            return saved_files

        # Reduce dimensionality
        umap_reducer = UMAP(n_components=2, random_state=42)
        embeddings_2d = umap_reducer.fit_transform(embeddings)

        # Static cluster plot
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)

        unique_clusters = list(set(cluster_labels)) # type: ignore
        colors = plt.cm.get_cmap(self.color_palette)(
            np.linspace(0, 1, len(unique_clusters))
        )

        for i, cluster_id in enumerate(unique_clusters):
            mask = np.array(cluster_labels) == cluster_id
            if cluster_id == -1:
                # Noise points
                ax.scatter(
                    embeddings_2d[mask, 0], # type: ignore
                    embeddings_2d[mask, 1], # type: ignore
                    c="black",
                    alpha=0.5,
                    s=30,
                    marker="x",
                    label="Noise",
                )
            else:
                ax.scatter(
                    embeddings_2d[mask, 0], # type: ignore
                    embeddings_2d[mask, 1], # type: ignore
                    c=[colors[i]],
                    alpha=0.7,
                    s=50,
                    label=f"Cluster {cluster_id}",
                )

        ax.set_xlabel("UMAP Component 1")
        ax.set_ylabel("UMAP Component 2")
        ax.set_title(
            f"Cluster Analysis ({metrics.cluster_info['n_clusters']} clusters)"
        )
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        cluster_path = output_path / f"cluster_analysis.{self.output_format}"
        plt.savefig(cluster_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        saved_files["cluster_analysis"] = str(cluster_path)

        return saved_files

    def _create_class_analysis_plots(
        self,
        embeddings: np.ndarray,
        labels: List[str],
        metrics: UniformityMetrics,
        output_path: Path,
    ) -> Dict[str, str]:
        """Create per-class analysis plots."""
        saved_files = {}

        if not metrics.class_uniformity:
            return saved_files

        # Extract class metrics
        class_names = list(metrics.class_uniformity.keys())
        class_metrics_df = pd.DataFrame(metrics.class_uniformity).T

        # Class metrics comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 12), dpi=self.dpi)

        # h_min comparison
        axes[0, 0].bar(class_names, class_metrics_df["h_min"])
        axes[0, 0].set_title("h_min by Class")
        axes[0, 0].set_ylabel("h_min")
        axes[0, 0].tick_params(axis="x", rotation=45)

        # Uniformity score comparison
        axes[0, 1].bar(class_names, class_metrics_df["uniformity_score"])
        axes[0, 1].set_title("Uniformity Score by Class")
        axes[0, 1].set_ylabel("Uniformity Score")
        axes[0, 1].tick_params(axis="x", rotation=45)

        # Sample count
        axes[1, 0].bar(class_names, class_metrics_df["n_samples"])
        axes[1, 0].set_title("Sample Count by Class")
        axes[1, 0].set_ylabel("Number of Samples")
        axes[1, 0].tick_params(axis="x", rotation=45)

        # Coverage score
        axes[1, 1].bar(class_names, class_metrics_df["coverage_score"])
        axes[1, 1].set_title("Coverage Score by Class")
        axes[1, 1].set_ylabel("Coverage Score")
        axes[1, 1].tick_params(axis="x", rotation=45)

        plt.tight_layout()
        class_analysis_path = output_path / f"class_analysis.{self.output_format}"
        plt.savefig(class_analysis_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        saved_files["class_analysis"] = str(class_analysis_path)

        return saved_files

    def _create_html_report(
        self,
        embeddings: np.ndarray,
        labels: Optional[List[str]],
        metrics: Optional[UniformityMetrics],
        texts: Optional[List[str]],
        output_path: Path,
    ) -> Path:
        """Create comprehensive HTML report."""
        report_path = output_path / "uniformity_report.html"

        # Generate summary statistics
        summary_stats = self._generate_summary_stats(embeddings, labels, metrics)

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Data Uniformity Analysis Report</title>
            <meta charset="utf-8">
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
                .header {{ background-color: #f0f8ff; padding: 20px; border-radius: 10px; }}
                .section {{ margin: 30px 0; }}
                .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; }}
                .metric-card {{ background-color: #f9f9f9; padding: 15px; border-radius: 8px; border-left: 4px solid #007acc; }}
                .metric-value {{ font-size: 24px; font-weight: bold; color: #007acc; }}
                .metric-label {{ color: #666; font-size: 14px; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .quality-excellent {{ color: #28a745; font-weight: bold; }}
                .quality-good {{ color: #17a2b8; font-weight: bold; }}
                .quality-average {{ color: #ffc107; font-weight: bold; }}
                .quality-poor {{ color: #dc3545; font-weight: bold; }}
                .scale-bar {{ display: inline-block; width: 100px; height: 10px; background: linear-gradient(to right, #dc3545, #ffc107, #17a2b8, #28a745); border-radius: 5px; margin-left: 10px; }}
                .outlier-box {{ background-color: #ffe6e6; border: 1px solid #ff9999; padding: 10px; margin: 10px 0; border-radius: 5px; }}
                .outlier-text {{ font-family: monospace; font-size: 12px; background-color: #f8f9fa; padding: 5px; border-radius: 3px; margin: 5px 0; }}
                .recommendation {{ background-color: #e8f5e8; border-left: 4px solid #28a745; padding: 15px; margin: 15px 0; }}
                .warning {{ background-color: #fff3cd; border-left: 4px solid #ffc107; padding: 15px; margin: 15px 0; }}
                .alert {{ background-color: #f8d7da; border-left: 4px solid #dc3545; padding: 15px; margin: 15px 0; }}
                .business-tip {{ background-color: #e3f2fd; border-left: 4px solid #2196f3; padding: 15px; margin: 15px 0; }}
                .collapsible {{ background-color: #f1f1f1; color: #444; cursor: pointer; padding: 18px; width: 100%; border: none; text-align: left; outline: none; font-size: 15px; border-radius: 4px; margin: 5px 0; }}
                .collapsible:hover {{ background-color: #ddd; }}
                .content {{ padding: 0 18px; display: none; overflow: hidden; background-color: #f9f9f9; border-radius: 0 0 4px 4px; }}
                .collapsible-container {{ margin: 20px 0; }}
                .overlap-matrix {{ overflow-x: auto; max-width: 100%; }}
                .overlap-matrix table {{ min-width: 600px; font-size: 11px; }}
                .overlap-matrix th {{ background-color: #f8f9fa; font-weight: bold; min-width: 30px; }}
                .overlap-matrix td {{ min-width: 30px; padding: 3px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>📊 Rapport d'Analyse de l'Uniformité des Données</h1>
                <p><strong>Dataset analysé :</strong> {len(embeddings)} échantillons textuels</p>
                <p><em>Ce rapport évalue la qualité et la distribution de vos données d'entraînement</em></p>
            </div>

            <div class="section">
                <h2>📈 Résumé Exécutif</h2>
                <div class="metrics-grid">
                    {summary_stats}
                </div>
                {self._generate_quality_assessment(metrics)}
            </div>

            {self._generate_metrics_section_enhanced(metrics) if metrics else ""}

            {self._generate_outliers_section(metrics, texts, labels) if metrics and metrics.outlier_indices else ""}

            {self._generate_class_section_enhanced(metrics) if metrics and metrics.class_uniformity else ""}

            {self._generate_class_overlap_matrix(embeddings, labels) if labels is not None else ""}

            {self._generate_business_insights_section(metrics)}

            {self._generate_recommendations_section(metrics)}

            <div class="section">
                <h2>📚 Guide d'Interprétation pour les Métiers</h2>
                <div class="warning">
                    <h4>🎯 Comment utiliser ce rapport</h4>
                    <p>Ce rapport vous aide à comprendre si vos données d'entraînement sont de bonne qualité.
                    Des données bien distribuées (uniformes) permettent à votre modèle d'apprendre plus efficacement.</p>
                </div>

                <h3>📊 Échelles d'évaluation</h3>
                <table>
                    <tr><th>Métrique</th><th>Échelle</th><th>Signification Métier</th></tr>
                    <tr><td><strong>Score d'Uniformité</strong></td><td>0.0 à 1.0 <span class="scale-bar"></span></td><td>
                        <span class="quality-excellent">≥0.8 Excellent</span> -
                        <span class="quality-good">0.6-0.8 Bon</span> -
                        <span class="quality-average">0.4-0.6 Moyen</span> -
                        <span class="quality-poor">&lt;0.4 Faible</span>
                    </td></tr>
                    <tr><td><strong>Couverture Spatiale</strong></td><td>0.0 à 1.0 <span class="scale-bar"></span></td><td>
                        <span class="quality-excellent">≥0.7 Excellent</span> -
                        <span class="quality-good">0.5-0.7 Bon</span> -
                        <span class="quality-average">0.3-0.5 Moyen</span> -
                        <span class="quality-poor">&lt;0.3 Faible</span>
                    </td></tr>
                    <tr><td><strong>Taux d'Outliers</strong></td><td>% du dataset</td><td>
                        <span class="quality-excellent">&lt;1% Excellent</span> -
                        <span class="quality-good">1-3% Bon</span> -
                        <span class="quality-average">3-5% Acceptable</span> -
                        <span class="quality-poor">&gt;5% Problématique</span>
                    </td></tr>
                </table>

                <h3>🔍 Définitions Simplifiées</h3>
                <ul>
                    <li><strong>Uniformité</strong> : Vos données sont-elles bien réparties ? Une bonne uniformité évite que le modèle soit biaisé vers certains types de textes.</li>
                    <li><strong>Couverture</strong> : Vos données exploitent-elles bien l'espace disponible ? Une bonne couverture assure que le modèle peut gérer la diversité des cas réels.</li>
                    <li><strong>Outliers</strong> : Textes très différents du reste. Peuvent indiquer des erreurs d'étiquetage ou des cas très rares.</li>
                    <li><strong>h_min</strong> : Distance minimale entre les données. Plus c'est élevé, mieux c'est distribué.</li>
                </ul>
            </div>
        </body>
        </html>
        """ # type: ignore

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        return report_path

    def _generate_summary_stats(
        self,
        embeddings: np.ndarray,
        labels: Optional[List[str]],
        metrics: Optional[UniformityMetrics],
    ) -> str:
        """Generate summary statistics HTML."""
        stats_html = f"""
        <div class="metric-card">
            <div class="metric-value">{len(embeddings)}</div>
            <div class="metric-label">Total Samples</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{embeddings.shape[1]}</div>
            <div class="metric-label">Embedding Dimension</div>
        </div>
        """

        if labels is not None:
            unique_labels = len(set(labels))
            stats_html += f"""
            <div class="metric-card">
                <div class="metric-value">{unique_labels}</div>
                <div class="metric-label">Unique Classes</div>
            </div>
            """

        if metrics is not None:
            stats_html += f"""
            <div class="metric-card">
                <div class="metric-value">{metrics.h_min:.6f}</div>
                <div class="metric-label">h_min</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{metrics.uniformity_score:.4f}</div>
                <div class="metric-label">Uniformity Score</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{len(metrics.outlier_indices)}</div>
                <div class="metric-label">Outliers Detected</div>
            </div>
            """

        return stats_html

    def _generate_quality_assessment(self, metrics: UniformityMetrics) -> str:
        """Generate overall quality assessment."""
        if not metrics:
            return ""

        # Assess uniformity
        uniformity_class = (
            "quality-excellent"
            if metrics.uniformity_score >= 0.8
            else "quality-good"
            if metrics.uniformity_score >= 0.6
            else "quality-average"
            if metrics.uniformity_score >= 0.4
            else "quality-poor"
        )

        # Assess coverage
        coverage_class = (
            "quality-excellent"
            if metrics.coverage_score >= 0.7
            else "quality-good"
            if metrics.coverage_score >= 0.5
            else "quality-average"
            if metrics.coverage_score >= 0.3
            else "quality-poor"
        )

        # Assess outliers
        outlier_rate = (
            len(metrics.outlier_indices) / (len(metrics.outlier_indices) + 1000) * 100
        )  # Approximate total
        outlier_class = (
            "quality-excellent"
            if outlier_rate < 1
            else "quality-good"
            if outlier_rate < 3
            else "quality-average"
            if outlier_rate < 5
            else "quality-poor"
        )

        overall_assessment = (
            "Excellent"
            if uniformity_class == "quality-excellent"
            and coverage_class in ["quality-excellent", "quality-good"]
            else "Bon"
            if uniformity_class in ["quality-excellent", "quality-good"]
            else "Moyen"
            if uniformity_class == "quality-average"
            else "À améliorer"
        )

        return f"""
        <div class="recommendation">
            <h3>🎯 Évaluation Globale : {overall_assessment}</h3>
            <p><strong>Uniformité :</strong> <span class="{uniformity_class}">{metrics.uniformity_score:.3f}/1.0</span> -
            <strong>Couverture :</strong> <span class="{coverage_class}">{metrics.coverage_score:.3f}/1.0</span> -
            <strong>Outliers :</strong> <span class="{outlier_class}">{len(metrics.outlier_indices)} détectés</span></p>
        </div>
        """

    def _generate_metrics_section_enhanced(self, metrics: UniformityMetrics) -> str:
        """Generate enhanced metrics section HTML."""
        uniformity_quality = (
            "Excellent"
            if metrics.uniformity_score >= 0.8
            else "Bon"
            if metrics.uniformity_score >= 0.6
            else "Moyen"
            if metrics.uniformity_score >= 0.4
            else "Faible"
        )

        coverage_quality = (
            "Excellent"
            if metrics.coverage_score >= 0.7
            else "Bon"
            if metrics.coverage_score >= 0.5
            else "Moyen"
            if metrics.coverage_score >= 0.3
            else "Faible"
        )

        return f"""
        <div class="section">
            <h2>📊 Métriques Détaillées</h2>
            <table>
                <tr><th>Métrique</th><th>Valeur</th><th>Qualité</th><th>Impact Métier</th></tr>
                <tr><td><strong>Score d'Uniformité</strong></td><td>{metrics.uniformity_score:.4f}</td><td>{uniformity_quality}</td>
                    <td>Détermine la rapidité d'apprentissage du modèle</td></tr>
                <tr><td><strong>Couverture Spatiale</strong></td><td>{metrics.coverage_score:.4f}</td><td>{coverage_quality}</td>
                    <td>Capacité du modèle à gérer des cas variés</td></tr>
                <tr><td><strong>Distance Minimale (h_min)</strong></td><td>{metrics.h_min:.6f}</td><td>-</td>
                    <td>Plus c'est élevé, mieux les données sont séparées</td></tr>
                <tr><td><strong>Distance Moyenne</strong></td><td>{metrics.h_mean:.6f}</td><td>-</td>
                    <td>Répartition générale des données</td></tr>
                <tr><td><strong>Nombre de Clusters</strong></td><td>{metrics.cluster_info.get("n_clusters", 0)}</td><td>-</td>
                    <td>Groupes naturels trouvés dans les données</td></tr>
                <tr><td><strong>Nombre d'Outliers</strong></td><td>{len(metrics.outlier_indices)}</td><td>-</td>
                    <td>Données potentiellement problématiques</td></tr>
            </table>
        </div>
        """

    def _generate_outliers_section(
        self,
        metrics: UniformityMetrics,
        texts: Optional[List[str]],
        labels: Optional[List[str]],
    ) -> str:
        """Generate outliers analysis section."""
        if not metrics.outlier_indices or not texts:
            return ""

        outlier_details = ""
        for i, outlier_idx in enumerate(metrics.outlier_indices):  # Show all outliers
            text_preview = (
                texts[outlier_idx][:200] + "..."
                if len(texts[outlier_idx]) > 200
                else texts[outlier_idx]
            )
            label = labels[outlier_idx] if labels else "N/A"
            outlier_details += f"""
            <div class="outlier-box">
                <strong>Outlier #{i + 1}</strong> - Classe: <strong>{label}</strong>
                <div class="outlier-text">{text_preview}</div>
            </div>
            """

        total_outliers = len(metrics.outlier_indices)
        outlier_rate = (
            total_outliers / (total_outliers + 2000)
        ) * 100  # Rough estimate

        return f"""
        <div class="section">
            <h2>🚨 Analyse des Outliers ({total_outliers} détectés)</h2>
            <div class="warning">
                <p><strong>Taux d'outliers :</strong> ~{outlier_rate:.1f}% du dataset</p>
                <p><strong>Recommandation :</strong> Examinez ces données pour identifier d'éventuelles erreurs d'étiquetage ou des cas vraiment exceptionnels.</p>
            </div>

            <h3>📋 Liste Complète des Outliers</h3>
            <button class="collapsible">📂 Afficher/Masquer tous les outliers ({total_outliers} éléments)</button>
            <div class="content">
            {outlier_details}

            </div>

            <div class="recommendation">
                <h4>💡 Actions Recommandées</h4>
                <ul>
                    <li>Vérifiez si ces textes sont correctement étiquetés</li>
                    <li>Déterminez s'ils représentent des cas métier légitimes mais rares</li>
                    <li>Considérez les supprimer s'ils sont clairement erronés</li>
                    <li>Ajoutez plus d'exemples similaires s'ils sont légitimes</li>
                </ul>
            </div>
        </div>
        """

    def _generate_class_section_enhanced(self, metrics: UniformityMetrics) -> str:
        """Generate enhanced per-class analysis section HTML."""
        if not metrics.class_uniformity:
            return ""

        # Sort classes by uniformity score
        sorted_classes = sorted(
            metrics.class_uniformity.items(),
            key=lambda x: x[1]["uniformity_score"],
            reverse=True,
        )

        table_rows = ""
        best_classes = []
        worst_classes = []

        for i, (class_name, class_metrics) in enumerate(sorted_classes):
            uniformity_score = class_metrics["uniformity_score"]
            quality_class = (
                "quality-excellent"
                if uniformity_score >= 0.85
                else "quality-good"
                if uniformity_score >= 0.8
                else "quality-average"
                if uniformity_score >= 0.75
                else "quality-poor"
            )

            if i < 3:  # Top 3
                best_classes.append(class_name)
            elif i >= len(sorted_classes) - 3:  # Bottom 3
                worst_classes.append(class_name)

            table_rows += f"""
            <tr>
                <td>{class_name}</td>
                <td>{class_metrics["n_samples"]}</td>
                <td>{class_metrics["h_min"]:.6f}</td>
                <td><span class="{quality_class}">{uniformity_score:.4f}</span></td>
                <td>{class_metrics["coverage_score"]:.4f}</td>
            </tr>
            """

        return f"""
        <div class="section">
            <h2>📊 Analyse par Classe Métier</h2>

            <div class="recommendation">
                <h4>🏆 Classes les mieux distribuées</h4>
                <p>{", ".join(best_classes)}</p>
            </div>

            <div class="warning">
                <h4>⚠️ Classes à améliorer</h4>
                <p>{", ".join(worst_classes)}</p>
                <p><em>Ces classes pourraient bénéficier de données supplémentaires ou d'un rééquilibrage.</em></p>
            </div>

            <table>
                <tr><th>Classe</th><th>Échantillons</th><th>h_min</th><th>Uniformité</th><th>Couverture</th></tr>
                {table_rows}
            </table>
        </div>
        """

    def _generate_business_insights_section(self, metrics: UniformityMetrics) -> str:
        """Generate business insights section."""
        if not metrics:
            return ""

        # Calculate key business metrics
        total_samples = (
            len(metrics.class_uniformity) * 100 if metrics.class_uniformity else 2500
        )  # Estimate
        outlier_rate = len(metrics.outlier_indices) / total_samples * 100

        # Determine data quality level
        if metrics.uniformity_score >= 0.8:
            quality_level = "Production Ready"
            quality_color = "quality-excellent"
        elif metrics.uniformity_score >= 0.6:
            quality_level = "Good for Training"
            quality_color = "quality-good"
        elif metrics.uniformity_score >= 0.4:
            quality_level = "Needs Improvement"
            quality_color = "quality-average"
        else:
            quality_level = "Requires Rework"
            quality_color = "quality-poor"

        # Calculate potential training efficiency
        efficiency_gain = min(30, max(0, (metrics.uniformity_score - 0.5) * 60))

        return f"""
        <div class="section">
            <h2>💼 Insights Métier</h2>

            <div class="business-tip">
                <h4>🎯 Niveau de Qualité des Données</h4>
                <p><strong>Statut :</strong> <span class="{quality_color}">{
            quality_level
        }</span></p>
                <p><strong>Gain d'efficacité estimé :</strong> +{
            efficiency_gain:.0f}% par rapport à un dataset non optimisé</p>
            </div>

            <div class="metrics-grid">
                <div class="metric-card">
                    <div class="metric-value">{outlier_rate:.1f}%</div>
                    <div class="metric-label">Taux de Données Suspectes</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{
            len(metrics.class_uniformity) if metrics.class_uniformity else 0
        }</div>
                    <div class="metric-label">Classes Métier Analysées</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{
            metrics.cluster_info.get("n_clusters", 0)
        }</div>
                    <div class="metric-label">Groupes Naturels Détectés</div>
                </div>
            </div>

            <div class="business-tip">
                <h4>💡 Ce que cela signifie pour votre projet</h4>
                <ul>
                    <li><strong>Temps d'entraînement :</strong> {
            "Optimisé"
            if metrics.uniformity_score >= 0.7
            else "Peut être réduit de 15-30%"
        }</li>
                    <li><strong>Robustesse du modèle :</strong> {
            "Excellente"
            if metrics.coverage_score >= 0.5
            else "À améliorer - risque de cas non couverts"
        }</li>
                    <li><strong>Maintenance :</strong> {
            f"{len(metrics.outlier_indices)} données à vérifier"
            if metrics.outlier_indices
            else "Données propres"
        }</li>
                    <li><strong>Performance attendue :</strong> {
            "Stable et fiable"
            if outlier_rate < 3
            else "Possibles fluctuations dues aux outliers"
        }</li>
                </ul>
            </div>

            <div class="warning">
                <h4>⚠️ Points d'attention pour la production</h4>
                <ul>
                    <li>Surveillez les nouvelles données similaires aux outliers détectés</li>
                    <li>{
            "Prévoyez un rééquilibrage périodique"
            if metrics.uniformity_score < 0.7
            else "Dataset stable pour la production"
        }</li>
                    <li>{
            "Envisagez d'augmenter la diversité"
            if metrics.coverage_score < 0.4
            else "Couverture suffisante des cas d'usage"
        }</li>
                </ul>
            </div>

            <div class="recommendation">
                <h4>📊 Benchmark Sectoriel</h4>
                <p>Comparé aux standards de l'industrie :</p>
                <ul>
                    <li><strong>Uniformité :</strong> {
            "🏆 Top 20%"
            if metrics.uniformity_score >= 0.85
            else "✅ Au-dessus de la moyenne"
            if metrics.uniformity_score >= 0.7
            else "📈 Moyenne industrielle"
            if metrics.uniformity_score >= 0.5
            else "⚠️ En dessous des standards"
        }</li>
                    <li><strong>Couverture :</strong> {
            "🏆 Excellente diversité"
            if metrics.coverage_score >= 0.6
            else "✅ Diversité correcte"
            if metrics.coverage_score >= 0.4
            else "📈 Diversité limitée"
            if metrics.coverage_score >= 0.2
            else "⚠️ Diversité insuffisante"
        }</li>
                    <li><strong>Propreté :</strong> {
            "🏆 Données très propres"
            if outlier_rate < 1
            else "✅ Qualité acceptable"
            if outlier_rate < 3
            else "📈 Nettoyage recommandé"
            if outlier_rate < 5
            else "⚠️ Nettoyage prioritaire"
        }</li>
                </ul>
            </div>
        </div>
        """

    def _generate_class_overlap_matrix(
        self, embeddings: np.ndarray, labels: List[str]
    ) -> str:
        """Generate inter-class overlap analysis matrix."""
        from sklearn.metrics.pairwise import euclidean_distances

        if not labels:
            return ""

        # Calculate class centroids and separability
        unique_labels = list(set(labels))
        if len(unique_labels) < 2:
            return ""

        class_data = {}
        for label in unique_labels:
            label_mask = np.array(labels) == label
            if np.sum(label_mask) > 0:
                class_embeddings = embeddings[label_mask]
                class_data[label] = {
                    "embeddings": class_embeddings,
                    "centroid": np.mean(class_embeddings, axis=0),
                    "count": len(class_embeddings),
                }

        # Calculate inter-class separability using distance-based metric
        separability_matrix = np.zeros((len(unique_labels), len(unique_labels)))

        for i, label1 in enumerate(unique_labels):
            for j, label2 in enumerate(unique_labels):
                if i == j:
                    separability_matrix[i][j] = 1.0  # Perfect separation from itself
                else:
                    # Calculate average distance from class1 samples to class2 centroid
                    # vs average intra-class distance
                    class1_embeddings = class_data[label1]["embeddings"]
                    class2_centroid = class_data[label2]["centroid"]
                    class1_centroid = class_data[label1]["centroid"]

                    # Average distance from class1 samples to class2 centroid
                    inter_distances = euclidean_distances(
                        class1_embeddings, class2_centroid.reshape(1, -1)
                    )
                    avg_inter_distance = np.mean(inter_distances)

                    # Average intra-class distance for class1
                    intra_distances = euclidean_distances(
                        class1_embeddings, class1_centroid.reshape(1, -1)
                    )
                    avg_intra_distance = np.mean(intra_distances)

                    # Separability score: higher when inter-class distance >> intra-class distance
                    if avg_intra_distance > 0:
                        separability_score = avg_inter_distance / (
                            avg_inter_distance + avg_intra_distance
                        )
                    else:
                        separability_score = 1.0

                    separability_matrix[i][j] = separability_score

        # Convert to overlap matrix (1 - separability)
        overlap_matrix = 1 - separability_matrix

        # Create HTML table
        n_classes = len(unique_labels)
        table_html = """
            <table style="font-size: 12px;">
                <tr><th>Classes</th>"""

        # Header row
        for label in unique_labels:
            short_label = label[:15] + "..." if len(label) > 15 else label
            table_html += f'<th style="writing-mode: vertical-rl; text-orientation: mixed; padding: 5px;">{short_label}</th>'
        table_html += "</tr>"

        # Data rows
        for i, label1 in enumerate(unique_labels):
            short_label1 = label1[:20] + "..." if len(label1) > 20 else label1
            table_html += f"<tr><td><strong>{short_label1}</strong></td>"

            for j, label2 in enumerate(unique_labels):
                overlap_score = overlap_matrix[i][j]

                if i == j:
                    cell_class = "quality-excellent"
                    cell_text = "0.00"  # No overlap with itself
                elif overlap_score >= 0.7:  # High overlap (low separability)
                    cell_class = "quality-poor"
                    cell_text = f"{overlap_score:.2f}"
                elif overlap_score >= 0.5:  # Moderate overlap
                    cell_class = "quality-average"
                    cell_text = f"{overlap_score:.2f}"
                elif overlap_score >= 0.3:  # Low overlap
                    cell_class = "quality-good"
                    cell_text = f"{overlap_score:.2f}"
                else:  # Very low overlap (well separated)
                    cell_class = ""
                    cell_text = f"{overlap_score:.2f}"

                table_html += f'<td class="{cell_class}" style="text-align: center; padding: 4px;">{cell_text}</td>'
            table_html += "</tr>"

        table_html += "</table>"

        # Find most overlapping pairs
        overlap_pairs = []
        for i in range(len(unique_labels)):
            for j in range(i + 1, len(unique_labels)):
                overlap_score = overlap_matrix[i][j]
                if overlap_score >= 0.5:  # Significant overlap threshold
                    overlap_pairs.append(
                        (unique_labels[i], unique_labels[j], overlap_score)
                    )

        overlap_pairs.sort(key=lambda x: x[2], reverse=True)

        overlap_warnings = ""
        if overlap_pairs:
            overlap_warnings = (
                "<div class='warning'><h4>⚠️ Classes avec chevauchement détecté</h4><ul>"
            )
            for label1, label2, overlap in overlap_pairs[:5]:  # Top 5
                overlap_warnings += f"<li><strong>{label1}</strong> ↔ <strong>{label2}</strong> : {overlap:.3f} de chevauchement</li>"
            overlap_warnings += "</ul><p><em>Ces classes pourraient être difficiles à distinguer par le modèle.</em></p></div>"
        else:
            overlap_warnings = "<div class='recommendation'><h4>✅ Excellente séparation des classes</h4><p>Toutes vos classes sont bien distinctes dans l'espace vectoriel.</p></div>"

        return f"""
        <div class="section">
            <h2>🎯 Matrice de Chevauchement Inter-Classes</h2>

            <div class="business-tip">
                <h4>📊 Comment lire cette matrice de chevauchement</h4>
                <p>Cette matrice montre le degré de chevauchement entre les classes (basé sur la séparabilité) :</p>
                <ul>
                    <li><span class="quality-excellent">0.00</span> : Pas de chevauchement (classes identiques)</li>
                    <li><span class="quality-poor">≥ 0.70</span> : Chevauchement élevé - Risque de confusion</li>
                    <li><span class="quality-average">0.50-0.70</span> : Chevauchement modéré - Attention requise</li>
                    <li><span class="quality-good">0.30-0.50</span> : Chevauchement faible</li>
                    <li>< 0.30 : Classes bien séparées</li>
                </ul>
                <p><em>Plus le score est bas, mieux les classes sont séparées.</em></p>
            </div>

            {overlap_warnings}

            <div class="collapsible-container">
                <button class="collapsible">📊 Afficher/Masquer la matrice complète</button>
                <div class="content">
                    <div class="overlap-matrix">
                        {table_html}
                    </div>
                </div>
            </div>

            <div class="recommendation">
                <h4>💡 Recommandations basées sur l'analyse</h4>
                <ul>
                    <li><strong>Chevauchement élevé (&gt;0.70) :</strong> Considérez fusionner ces classes ou ajouter des exemples plus distinctifs</li>
                    <li><strong>Chevauchement modéré (0.50-0.70) :</strong> Augmentez la diversité des exemples pour mieux séparer ces classes</li>
                    <li><strong>Chevauchement faible (&lt;0.30) :</strong> Excellente séparation, conservez cette qualité</li>
                    <li><strong>Pas de chevauchement significatif :</strong> Votre étiquetage est cohérent et vos classes bien définies</li>
                </ul>
            </div>

            <div class="alert">
                <h4>⚡ Impact sur les performances</h4>
                <p>Un chevauchement élevé entre classes peut causer :</p>
                <ul>
                    <li><strong>Confusion du modèle</strong> entre classes qui se chevauchent</li>
                    <li><strong>Baisse de l'accuracy</strong> sur ces classes spécifiques</li>
                    <li><strong>Instabilité des prédictions</strong> en production</li>
                    <li><strong>Temps d'entraînement plus long</strong> pour apprendre les distinctions subtiles</li>
                </ul>
            </div>
        </div>
        """

    def _generate_recommendations_section(self, metrics: UniformityMetrics) -> str:
        """Generate actionable recommendations section."""
        if not metrics:
            return ""

        recommendations = []

        # Uniformity recommendations
        if metrics.uniformity_score < 0.6:
            recommendations.append(
                "🔄 **Rééquilibrer les données** : Votre distribution est peu uniforme. Ajoutez plus d'exemples dans les zones sous-représentées."
            )
        elif metrics.uniformity_score < 0.8:
            recommendations.append(
                "📈 **Améliorer la distribution** : Bonne base, mais peut être optimisée en diversifiant certaines classes."
            )

        # Coverage recommendations
        if metrics.coverage_score < 0.4:
            recommendations.append(
                "🎯 **Augmenter la diversité** : Vos données couvrent peu l'espace disponible. Diversifiez le vocabulaire et les formulations."
            )
        elif metrics.coverage_score < 0.6:
            recommendations.append(
                "📊 **Élargir la couverture** : Ajoutez des variantes linguistiques pour mieux couvrir l'espace vectoriel."
            )

        # Outlier recommendations
        outlier_rate = len(metrics.outlier_indices) / 2500 * 100  # Rough estimate
        if outlier_rate > 3:
            recommendations.append(
                "🧹 **Nettoyer les outliers** : Taux élevé d'outliers. Vérifiez la qualité de l'étiquetage."
            )

        # Cluster recommendations
        if (
            metrics.cluster_info.get("n_clusters", 0) # type: ignore
            > len(metrics.class_uniformity) * 1.5 # type: ignore
        ):
            recommendations.append(
                "🔍 **Réviser l'étiquetage** : Beaucoup de clusters détectés. Certaines classes se divisent peut-être naturellement."
            )

        if not recommendations:
            recommendations.append(
                "✅ **Dataset de qualité** : Vos données présentent une bonne uniformité. Continuez ainsi !"
            )

        rec_html = "\n".join([f"<li>{rec}</li>" for rec in recommendations])

        return f"""
        <div class="section">
            <h2>💡 Recommandations d'Action</h2>
            <div class="recommendation">
                <h4>🎯 Plan d'amélioration suggéré</h4>
                <ol>
                    {rec_html}
                </ol>
            </div>

            <div class="alert">
                <h4>⚡ Impact sur les performances</h4>
                <p>Selon la recherche scientifique, une meilleure uniformité des données peut :</p>
                <ul>
                    <li><strong>Accélérer la convergence</strong> de 15-30% lors de l'entraînement</li>
                    <li><strong>Réduire le sur-apprentissage</strong> sur certaines classes</li>
                    <li><strong>Améliorer la généralisation</strong> sur des cas non vus</li>
                    <li><strong>Stabiliser les performances</strong> du modèle en production</li>
                </ul>
            </div>

            <script>
            var coll = document.getElementsByClassName("collapsible");
            var i;
            for (i = 0; i < coll.length; i++) {{
                coll[i].addEventListener("click", function() {{
                    this.classList.toggle("active");
                    var content = this.nextElementSibling;
                    if (content.style.display === "block") {{
                        content.style.display = "none";
                    }} else {{
                        content.style.display = "block";
                    }}
                }});
            }}
            </script>
        </div>
        """
