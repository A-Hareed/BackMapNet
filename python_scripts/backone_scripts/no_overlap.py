"""End-aligned, nominally non-overlapping fixed-width windows."""

from __future__ import annotations

import numpy as np


def end_aligned_window_starts(total_len: int, window_size: int) -> np.ndarray:
    """Return disjoint starts plus one end-aligned start when needed.

    The nominal stride equals ``window_size``. If the final nominal window
    does not reach the end, one additional full-width window is aligned to the
    right edge. Only that final window can overlap its predecessor.
    """
    total_len = int(total_len)
    window_size = int(window_size)
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    if total_len < window_size:
        raise ValueError(
            f"window_size={window_size} is larger than data width={total_len}"
        )

    final_start = total_len - window_size
    starts = list(range(0, final_start + 1, window_size))
    if starts[-1] != final_start:
        starts.append(final_start)
    return np.asarray(starts, dtype=np.int64)


def create_nonoverlapping_windows_endaligned(data, window_size):
    """Extract window-major rows using :func:`end_aligned_window_starts`.

    ``data`` must be shaped ``(samples, width)``. The result is shaped
    ``(windows, samples, window_size)`` so flattening the first two axes keeps
    the established window-major/frame-inner ordering.
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D data, got shape {data.shape}")

    starts = end_aligned_window_starts(data.shape[1], window_size)
    windows = [data[:, start : start + window_size] for start in starts]
    return np.stack(windows, axis=0)


def reconstruct_windows_at_starts(
    sequence: np.ndarray,
    window_starts: np.ndarray,
    original_length: int | None = None,
) -> np.ndarray:
    """Reconstruct one flattened sequence and average any overlap."""
    sequence = np.asarray(sequence)
    if sequence.ndim != 2 or sequence.shape[0] == 0 or sequence.shape[1] == 0:
        raise ValueError(
            "sequence must have shape (num_windows, window_size) with nonzero axes; "
            f"got {sequence.shape}"
        )

    raw_starts = np.asarray(window_starts)
    if raw_starts.ndim != 1 or raw_starts.size != sequence.shape[0]:
        raise ValueError(
            "window_starts must contain one value per window; "
            f"got shape {raw_starts.shape} for {sequence.shape[0]} windows"
        )
    if not np.all(np.isfinite(raw_starts)):
        raise ValueError("window_starts contains non-finite values")
    starts = raw_starts.astype(np.int64)
    if not np.array_equal(raw_starts, starts):
        raise ValueError("window_starts must contain integers")
    if np.any(starts < 0) or np.any(np.diff(starts) <= 0):
        raise ValueError("window_starts must be non-negative and strictly increasing")

    window_size = sequence.shape[1]
    minimum_length = int(starts[-1]) + window_size
    if original_length is None:
        original_length = minimum_length
    original_length = int(original_length)
    if original_length < minimum_length:
        raise ValueError(
            f"original_length={original_length} is shorter than the final window end "
            f"at {minimum_length}"
        )

    reconstructed = np.zeros(original_length, dtype=np.float64)
    counts = np.zeros(original_length, dtype=np.float64)
    for window, start in zip(sequence, starts):
        end = int(start) + window_size
        reconstructed[start:end] += window
        counts[start:end] += 1.0

    if np.any(counts == 0.0):
        first_gap = int(np.flatnonzero(counts == 0.0)[0])
        raise ValueError(
            "Window layout leaves values uncovered; "
            f"first uncovered index is {first_gap}"
        )
    return reconstructed / counts
