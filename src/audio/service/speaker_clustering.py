"""Adapter for the established 3D-Speaker/SpectralCluster diarization path.

This module deliberately does not implement a new clustering algorithm.
``spectralcluster`` 0.2.22 provides the clustering engine.  The speech-window
layout, affinity pruning, minor-cluster filtering, centroid merge, and
overlapping-window compression follow the Apache-2.0 3D-Speaker reference
pipeline:

https://github.com/modelscope/3D-Speaker/blob/main/speakerlab/bin/infer_diarization.py
https://github.com/modelscope/3D-Speaker/blob/main/speakerlab/process/cluster.py

Only the glue needed to feed the project's Sherpa-ONNX ERes2Net embeddings to
that engine and convert its labels back to millisecond boundaries lives here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from spectralcluster import EigenGapType, LaplacianType, SpectralClusterer
from spectralcluster.fallback_clusterer import (
    FallbackClustererType,
    FallbackOptions,
    SingleClusterCondition,
)
from threadpoolctl import threadpool_limits


THREE_D_SPEAKER_WINDOW_SECONDS = 1.5
THREE_D_SPEAKER_STEP_SECONDS = 0.75
THREE_D_SPEAKER_MIN_NEIGHBORS = 6
THREE_D_SPEAKER_MIN_CLUSTER_SIZE = 4
THREE_D_SPEAKER_MERGE_COSINE = 0.8


def speaker_windows(
    speech_ranges: Sequence[tuple[float, float]],
    *,
    duration_seconds: float = THREE_D_SPEAKER_WINDOW_SECONDS,
    step_seconds: float = THREE_D_SPEAKER_STEP_SECONDS,
    minimum_seconds: float = 0.5,
) -> list[tuple[float, float]]:
    """Return overlapping speech windows using the 3D-Speaker layout."""

    if duration_seconds <= 0 or step_seconds <= 0:
        raise ValueError("speaker window duration and step must be positive")
    if minimum_seconds <= 0 or minimum_seconds > duration_seconds:
        raise ValueError("minimum speaker window duration is invalid")

    windows: list[tuple[float, float]] = []
    for raw_start, raw_end in sorted(speech_ranges):
        start = max(0.0, float(raw_start))
        end = float(raw_end)
        if not np.isfinite([start, end]).all() or end <= start:
            continue
        first_window = len(windows)
        cursor = start
        # This is the same stopping rule as 3D-Speaker's ``chunk`` method.
        while cursor + duration_seconds < end + step_seconds:
            window_end = min(cursor + duration_seconds, end)
            if window_end - cursor >= minimum_seconds:
                windows.append((cursor, window_end))
            cursor += step_seconds
        # Silero can emit a complete short utterance below one step.  Preserve
        # it when the existing Sherpa embedding model can accept it so the
        # transcript does not silently lose that speech.
        if len(windows) == first_window and end - start >= minimum_seconds:
            windows.append((start, end))
    return windows


def _three_d_speaker_affinity(
    embeddings: np.ndarray,
    *,
    minimum_neighbors: int = THREE_D_SPEAKER_MIN_NEIGHBORS,
) -> np.ndarray:
    """Build the symmetrized, row-pruned 3D-Speaker cosine affinity."""

    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("speaker embeddings must have shape [N, D]")
    if minimum_neighbors <= 0:
        raise ValueError("minimum_neighbors must be positive")
    if not np.isfinite(matrix).all():
        raise ValueError("speaker embeddings contain non-finite values")

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("speaker embeddings must have non-zero norms")
    normalized = matrix / norms
    affinity = normalized @ normalized.T

    # 3D-Speaker keeps at least ``min_pnum`` neighbors per row.  Its default
    # pval=0.012 has the same effect for normal meeting-sized inputs; expressing
    # the invariant directly also keeps short recordings valid.
    remove_count = max(0, affinity.shape[0] - minimum_neighbors)
    if remove_count:
        for row in range(affinity.shape[0]):
            low = np.argsort(affinity[row])[:remove_count]
            affinity[row, low] = 0.0
    return 0.5 * (affinity + affinity.T)


def _filter_minor_clusters(
    labels: np.ndarray,
    embeddings: np.ndarray,
    *,
    minimum_cluster_size: int,
) -> np.ndarray:
    """Apply 3D-Speaker's nearest-major-cluster cleanup."""

    if minimum_cluster_size < 0:
        raise ValueError("minimum_cluster_size must not be negative")
    result = np.asarray(labels, dtype=np.int64).copy()
    clusters, counts = np.unique(result, return_counts=True)
    minor = clusters[counts <= minimum_cluster_size]
    if len(minor) == 0:
        return result
    major = clusters[counts > minimum_cluster_size]
    if len(major) == 0:
        return np.zeros_like(result)

    centers = np.stack(
        [embeddings[result == cluster].mean(axis=0) for cluster in major]
    )
    for index in np.flatnonzero(np.isin(result, minor)):
        scores = cosine_similarity(embeddings[index : index + 1], centers)[0]
        result[index] = int(major[int(np.argmax(scores))])
    return result


def _merge_similar_clusters(
    labels: np.ndarray,
    embeddings: np.ndarray,
    *,
    cosine_threshold: float,
) -> np.ndarray:
    """Apply 3D-Speaker's cluster-center cosine merge."""

    if not 0.0 < cosine_threshold <= 1.0:
        raise ValueError("cosine_threshold must be in (0, 1]")
    result = np.asarray(labels, dtype=np.int64).copy()
    while True:
        clusters = np.unique(result)
        if len(clusters) <= 1:
            break
        centers = np.stack(
            [embeddings[result == cluster].mean(axis=0) for cluster in clusters]
        )
        affinity = np.triu(cosine_similarity(centers, centers), 1)
        left, right = np.unravel_index(np.argmax(affinity), affinity.shape)
        if float(affinity[left, right]) < cosine_threshold:
            break
        result[result == clusters[right]] = clusters[left]
    return result


def _labels_by_first_appearance(labels: np.ndarray) -> np.ndarray:
    mapping: dict[int, int] = {}
    output = np.empty(len(labels), dtype=np.int64)
    for index, raw in enumerate(np.asarray(labels, dtype=np.int64)):
        value = int(raw)
        if value not in mapping:
            mapping[value] = len(mapping)
        output[index] = mapping[value]
    return output


def spectral_cluster_labels(
    embeddings: Any,
    *,
    max_speakers: int = 20,
    max_spectral_size: int = 400,
    minimum_neighbors: int = THREE_D_SPEAKER_MIN_NEIGHBORS,
    minimum_cluster_size: int = THREE_D_SPEAKER_MIN_CLUSTER_SIZE,
    merge_cosine: float = THREE_D_SPEAKER_MERGE_COSINE,
    blas_threads: int = 1,
) -> list[int]:
    """Estimate an unknown speaker count with the SpectralCluster engine."""

    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("speaker embeddings must have shape [N, D]")
    if not np.isfinite(matrix).all():
        raise ValueError("speaker embeddings contain non-finite values")
    if max_speakers <= 0 or max_spectral_size <= max_speakers:
        raise ValueError("invalid spectral speaker limits")
    if blas_threads <= 0:
        raise ValueError("blas_threads must be positive")
    if matrix.shape[0] == 1:
        return [0]

    normalized = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    fallback = FallbackOptions(
        spectral_min_embeddings=8,
        single_cluster_condition=SingleClusterCondition.AffinityGmmBic,
        single_cluster_affinity_diagonal_offset=2,
        fallback_clusterer_type=FallbackClustererType.Agglomerative,
        # 3D-Speaker AHC uses a cosine-similarity cutoff of 0.4.
        agglomerative_threshold=0.6,
    )
    clusterer = SpectralClusterer(
        min_clusters=1,
        max_clusters=min(max_speakers, max(2, matrix.shape[0] - 1)),
        fallback_options=fallback,
        laplacian_type=LaplacianType.Unnormalized,
        eigengap_type=EigenGapType.NormalizedDiff,
        max_spectral_size=max_spectral_size,
        affinity_function=lambda values: _three_d_speaker_affinity(
            values,
            minimum_neighbors=minimum_neighbors,
        ),
        custom_dist="cosine",
    )
    with threadpool_limits(limits=blas_threads, user_api="blas"):
        labels = clusterer.predict(normalized)
    labels = _filter_minor_clusters(
        labels,
        normalized,
        minimum_cluster_size=minimum_cluster_size,
    )
    labels = _merge_similar_clusters(
        labels,
        normalized,
        cosine_threshold=merge_cosine,
    )
    return _labels_by_first_appearance(labels).tolist()


def compress_labeled_windows(
    windows: Sequence[tuple[float, float]],
    labels: Sequence[int],
) -> list[dict[str, int | str]]:
    """Convert overlapping windows to non-overlapping speaker boundaries.

    This is the millisecond form of 3D-Speaker's ``compressed_seg`` routine.
    """

    if len(windows) != len(labels):
        raise ValueError("speaker windows and labels must have equal length")
    compressed: list[list[float | int]] = []
    for (raw_start, raw_end), raw_label in zip(windows, labels, strict=True):
        start = float(raw_start)
        end = float(raw_end)
        label = int(raw_label)
        if not np.isfinite([start, end]).all() or end <= start:
            continue
        if not compressed:
            compressed.append([start, end, label])
            continue

        previous = compressed[-1]
        if label == int(previous[2]):
            if start > float(previous[1]):
                compressed.append([start, end, label])
            else:
                previous[1] = max(float(previous[1]), end)
            continue

        if start < float(previous[1]):
            midpoint = (float(previous[1]) + start) / 2.0
            previous[1] = midpoint
            start = midpoint
        compressed.append([start, end, label])

    output: list[dict[str, int | str]] = []
    for start, end, label in compressed:
        start_ms = max(0, int(round(float(start) * 1000)))
        end_ms = max(start_ms + 1, int(round(float(end) * 1000)))
        output.append({"start": start_ms, "end": end_ms, "spk": str(label)})
    return output


__all__ = [
    "compress_labeled_windows",
    "speaker_windows",
    "spectral_cluster_labels",
]
