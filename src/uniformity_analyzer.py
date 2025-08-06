"""
Uniformity Analyzer Module

This module implements the uniformity analysis concepts from the paper
"Data Uniformity Improves Training Efficiency and More, with a Convergence Framework Beyond the NTK Regime"

The core idea is that more uniform (less biased) data distribution leads to larger minimum
pairwise distances (h_min) which improves training dynamics and reduces approximation error.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

from .data_loader import TextDataset

logger = logging.getLogger(__name__)


@dataclass
class UniformityMetrics:
    """
    Container for uniformity analysis results.

    Attributes:
        h_min: Minimum pairwise distance in the dataset
        h_mean: Mean pairwise distance
        h_std: Standard deviation of pairwise distances
        uniformity_score: Overall uniformity score [0,1] where 1 is most uniform
        coverage_score: How well the data covers the embedding space [0,1]
        density_variance: Variance in local density across the space
        outlier_indices: Indices of detected outliers
        cluster_info: Information about detected clusters
        class_uniformity: Per-class uniformity metrics
        distance_distribution: Histogram of pairwise distances
    """

    h_min: float
    h_mean: float
    h_std: float
    uniformity_score: float
    coverage_score: float
    density_variance: float
    outlier_indices: List[int]
    cluster_info: Dict[str, Union[int, List[int]]]
    class_uniformity: Dict[str, Dict[str, float]]
    distance_distribution: Tuple[np.ndarray, np.ndarray]


class UniformityAnalyzer:
    """
    Analyzer for measuring data uniformity in embedding space.

    Implements metrics based on the research paper to quantify how uniformly
    distributed the data points are in the embedding space.
    """

    def __init__(
        self,
        distance_metric: str = "euclidean",
        outlier_threshold: float = 2.5,
        min_cluster_size: int = 5,
        density_radius: Optional[float] = None,
        n_neighbors: int = 10,
    ):
        """
        Initialize uniformity analyzer.

        Args:
            distance_metric: Distance metric to use ('euclidean', 'cosine', 'manhattan')
            outlier_threshold: Threshold for outlier detection (in standard deviations)
            min_cluster_size: Minimum size for cluster detection
            density_radius: Radius for local density estimation (auto if None)
            n_neighbors: Number of neighbors for local density estimation
        """
        self.distance_metric = distance_metric
        self.outlier_threshold = outlier_threshold
        self.min_cluster_size = min_cluster_size
        self.density_radius = density_radius
        self.n_neighbors = n_neighbors

    def analyze(
        self,
        embeddings: np.ndarray,
        labels: Optional[List[str]] = None,
        dataset: Optional[TextDataset] = None,
    ) -> UniformityMetrics:
        """
        Perform complete uniformity analysis on embeddings.

        Args:
            embeddings: Embedding vectors of shape (n_samples, embedding_dim)
            labels: Optional list of labels for per-class analysis
            dataset: Optional TextDataset for additional context

        Returns:
            UniformityMetrics object containing all analysis results
        """
        if embeddings.size == 0:
            raise ValueError("Embeddings array is empty")

        logger.info(f"Analyzing uniformity for {embeddings.shape[0]} embeddings")

        # Use labels from dataset if not provided
        if labels is None and dataset is not None:
            labels = dataset.labels

        # Compute pairwise distances
        distances = self._compute_pairwise_distances(embeddings)

        # Core uniformity metrics
        h_min = self._compute_h_min(distances)
        h_mean = np.mean(distances)
        h_std = np.std(distances)

        # Uniformity score based on distance distribution
        uniformity_score = self._compute_uniformity_score(distances)

        # Coverage score
        coverage_score = self._compute_coverage_score(embeddings)

        # Local density analysis
        density_variance = self._compute_density_variance(embeddings)

        # Outlier detection
        outlier_indices = self._detect_outliers(embeddings, distances)

        # Cluster analysis
        cluster_info = self._analyze_clusters(embeddings)

        # Per-class analysis if labels available
        class_uniformity = {}
        if labels is not None:
            class_uniformity = self._analyze_per_class_uniformity(embeddings, labels)

        # Distance distribution for visualization
        distance_distribution = self._compute_distance_distribution(distances)

        metrics = UniformityMetrics(
            h_min=h_min,
            h_mean=h_mean, # type: ignore
            h_std=h_std, # type: ignore
            uniformity_score=uniformity_score,
            coverage_score=coverage_score,
            density_variance=density_variance,
            outlier_indices=outlier_indices,
            cluster_info=cluster_info,
            class_uniformity=class_uniformity,
            distance_distribution=distance_distribution,
        )

        logger.info(
            f"Analysis complete. h_min={h_min:.4f}, uniformity_score={uniformity_score:.4f}"
        )
        return metrics

    def _compute_pairwise_distances(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Compute pairwise distances between all embeddings.

        Args:
            embeddings: Embedding vectors

        Returns:
            Flattened array of pairwise distances
        """
        if self.distance_metric == "euclidean":
            distances = pdist(embeddings, metric="euclidean")
        elif self.distance_metric == "cosine":
            distances = pdist(embeddings, metric="cosine")
        elif self.distance_metric == "manhattan":
            distances = pdist(embeddings, metric="manhattan") # type: ignore
        else:
            raise ValueError(f"Unsupported distance metric: {self.distance_metric}")

        return distances

    def _compute_h_min(self, distances: np.ndarray) -> float:
        """
        Compute h_min: the minimum pairwise distance.

        This is the key metric from the paper - larger h_min indicates
        more uniform distribution.

        Args:
            distances: Pairwise distances

        Returns:
            Minimum pairwise distance
        """
        return np.min(distances[distances > 0])  # Exclude zero distances (self-pairs)

    def _compute_uniformity_score(self, distances: np.ndarray) -> float:
        """
        Compute overall uniformity score based on distance distribution.

        A uniform distribution should have:
        - Low variance in distances
        - High minimum distance
        - Balanced distance distribution

        Args:
            distances: Pairwise distances

        Returns:
            Uniformity score between 0 and 1
        """
        # Normalize distances to [0, 1]
        distances_norm = (distances - np.min(distances)) / (
            np.max(distances) - np.min(distances)
        )

        # Compute entropy of distance distribution (higher = more uniform)
        hist, _ = np.histogram(distances_norm, bins=50, density=True)
        hist = hist[hist > 0]  # Remove zero bins
        distance_entropy = entropy(hist)

        # Normalize entropy (log of max possible entropy)
        max_entropy = np.log(len(hist))
        normalized_entropy = distance_entropy / max_entropy if max_entropy > 0 else 0

        # Coefficient of variation (lower = more uniform)
        cv = np.std(distances) / np.mean(distances)
        cv_score = 1 / (1 + cv)  # Transform to [0, 1] where 1 is better

        # Combine metrics
        uniformity_score = 0.6 * normalized_entropy + 0.4 * cv_score

        return np.clip(uniformity_score, 0, 1)

    def _compute_coverage_score(self, embeddings: np.ndarray) -> float:
        """
        Compute how well the data covers the embedding space.

        Based on the effective rank of the embedding matrix and
        the distribution of points in the space.

        Args:
            embeddings: Embedding vectors

        Returns:
            Coverage score between 0 and 1
        """
        # Compute effective rank of embeddings
        U, s, Vt = np.linalg.svd(embeddings, full_matrices=False)

        # Normalize singular values
        s_norm = s / np.sum(s)

        # Effective rank based on entropy of singular values
        effective_rank = np.exp(entropy(s_norm))
        max_rank = min(embeddings.shape)

        # Coverage score based on effective rank
        coverage_score = effective_rank / max_rank

        return np.clip(coverage_score, 0, 1)

    def _compute_density_variance(self, embeddings: np.ndarray) -> float:
        """
        Compute variance in local density across the embedding space.

        Lower variance indicates more uniform distribution.

        Args:
            embeddings: Embedding vectors

        Returns:
            Variance in local density
        """
        # Use k-nearest neighbors to estimate local density
        nbrs = NearestNeighbors(
            n_neighbors=self.n_neighbors, metric=self.distance_metric
        )
        nbrs.fit(embeddings)

        distances, indices = nbrs.kneighbors(embeddings)

        # Local density is inverse of mean distance to k neighbors
        mean_distances = np.mean(distances[:, 1:], axis=1)  # Exclude self (distance 0)
        local_densities = 1 / (
            mean_distances + 1e-8
        )  # Add small epsilon to avoid division by zero

        # Return variance of local densities
        return np.var(local_densities) # type: ignore

    def _detect_outliers(
        self, embeddings: np.ndarray, distances: np.ndarray
    ) -> List[int]:
        """
        Detect outliers based on distance to nearest neighbors.

        Args:
            embeddings: Embedding vectors
            distances: Pairwise distances

        Returns:
            List of outlier indices
        """
        # Convert to square distance matrix
        dist_matrix = squareform(distances)

        # For each point, find distance to nearest neighbor
        np.fill_diagonal(dist_matrix, np.inf)  # Exclude self-distances
        nearest_distances = np.min(dist_matrix, axis=1)

        # Detect outliers using z-score
        z_scores = np.abs(
            (nearest_distances - np.mean(nearest_distances)) / np.std(nearest_distances)
        )
        outlier_indices = np.where(z_scores > self.outlier_threshold)[0].tolist()

        logger.info(f"Detected {len(outlier_indices)} outliers")
        return outlier_indices

    def _analyze_clusters(
        self, embeddings: np.ndarray
    ) -> Dict[str, Union[int, List[int]]]:
        """
        Analyze cluster structure in the embeddings.

        Args:
            embeddings: Embedding vectors

        Returns:
            Dictionary with cluster information
        """
        # Use DBSCAN for cluster detection
        # Estimate eps based on k-distance graph
        nbrs = NearestNeighbors(n_neighbors=4)
        nbrs.fit(embeddings)
        distances, indices = nbrs.kneighbors(embeddings)

        # Use 4th nearest neighbor distance as eps estimate
        eps = np.median(distances[:, -1])

        # Run DBSCAN
        dbscan = DBSCAN(
            eps=eps, min_samples=self.min_cluster_size, # type: ignore metric=self.distance_metric
        )
        cluster_labels = dbscan.fit_predict(embeddings)

        # Analyze results
        n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
        n_noise = list(cluster_labels).count(-1)

        # Find cluster sizes
        cluster_sizes = []
        for cluster_id in set(cluster_labels):
            if cluster_id != -1:  # Exclude noise points
                cluster_size = list(cluster_labels).count(cluster_id)
                cluster_sizes.append(cluster_size)

        cluster_info = {
            "n_clusters": n_clusters,
            "n_noise_points": n_noise,
            "cluster_labels": cluster_labels.tolist(),
            "cluster_sizes": cluster_sizes,
            "eps_used": eps,
        }

        logger.info(f"Found {n_clusters} clusters, {n_noise} noise points")
        return cluster_info

    def _analyze_per_class_uniformity(
        self, embeddings: np.ndarray, labels: List[str]
    ) -> Dict[str, Dict[str, float]]:
        """
        Analyze uniformity metrics per class.

        Args:
            embeddings: Embedding vectors
            labels: Class labels

        Returns:
            Dictionary with per-class uniformity metrics
        """
        unique_labels = list(set(labels))
        class_uniformity = {}

        for label in unique_labels:
            # Get embeddings for this class
            class_indices = [i for i, l in enumerate(labels) if l == label]
            class_embeddings = embeddings[class_indices]

            if len(class_embeddings) < 2:
                # Skip classes with fewer than 2 samples
                continue

            # Compute class-specific metrics
            class_distances = self._compute_pairwise_distances(class_embeddings)

            class_metrics = {
                "n_samples": len(class_embeddings),
                "h_min": self._compute_h_min(class_distances),
                "h_mean": np.mean(class_distances),
                "h_std": np.std(class_distances),
                "uniformity_score": self._compute_uniformity_score(class_distances),
                "coverage_score": self._compute_coverage_score(class_embeddings),
                "density_variance": self._compute_density_variance(class_embeddings),
            }

            class_uniformity[label] = class_metrics

        return class_uniformity

    def _compute_distance_distribution(
        self, distances: np.ndarray, n_bins: int = 50
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute histogram of pairwise distances for visualization.

        Args:
            distances: Pairwise distances
            n_bins: Number of histogram bins

        Returns:
            Tuple of (histogram values, bin edges)
        """
        hist, bin_edges = np.histogram(distances, bins=n_bins, density=True)
        return hist, bin_edges

    def get_summary_report(self, metrics: UniformityMetrics) -> str:
        """
        Generate a human-readable summary report.

        Args:
            metrics: UniformityMetrics object

        Returns:
            Formatted summary report
        """
        report = f"""
Uniformity Analysis Report
==========================

Global Metrics:
- h_min (minimum pairwise distance): {metrics.h_min:.6f}
- Mean pairwise distance: {metrics.h_mean:.6f}
- Std pairwise distance: {metrics.h_std:.6f}
- Uniformity score: {metrics.uniformity_score:.4f}
- Coverage score: {metrics.coverage_score:.4f}
- Density variance: {metrics.density_variance:.6f}

Outliers and Clusters:
- Number of outliers detected: {len(metrics.outlier_indices)}
- Number of clusters: {metrics.cluster_info.get("n_clusters", 0)}
- Noise points: {metrics.cluster_info.get("n_noise_points", 0)}

Per-Class Analysis:
"""

        for label, class_metrics in metrics.class_uniformity.items():
            report += f"- {label}: {class_metrics['n_samples']} samples, "
            report += f"h_min={class_metrics['h_min']:.6f}, "
            report += f"uniformity={class_metrics['uniformity_score']:.4f}\n"

        return report
