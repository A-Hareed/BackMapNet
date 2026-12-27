#!/usr/bin/env python3
"""CG-derived fragment-local coordinates for BackMapNet backbone windows.

The rotation matrix uses the row-vector convention

    local = (global - O_global) @ R_local_to_global
    global = local @ R_local_to_global.T + O_global

The name ``R_local_to_global`` is retained in saved metadata because its
transpose maps row-vector local coordinates back to the global frame.  The
columns of ``R_local_to_global`` are the local basis vectors expressed in the
global coordinate system.
"""

from __future__ import annotations

import numpy as np


REPRESENTATION = "fragment_local_v1"
DEFAULT_EPS = 1e-7
DEFAULT_DEGENERACY_TOL = 1e-4


def _coordinate_batch(coords: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(coords, dtype=np.float32)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (N,L,3), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite coordinates")
    return array


def normalize_vectors(
    vectors: np.ndarray, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, eps), norms


def build_fragment_frames(
    cg_xyz: np.ndarray,
    eps: float = DEFAULT_EPS,
    degeneracy_tol: float = DEFAULT_DEGENERACY_TOL,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a right-handed, rotation-equivariant frame from each CG window.

    This is the same algorithm used to construct the fragment-local training
    dataset, kept here as the reusable runtime implementation.

    Returns
    -------
    R_local_to_global
        Shape ``(N,3,3)``. Local basis vectors are stored as columns.
    O_global
        Shape ``(N,1,3)``. The CG window centroid in global coordinates.
    """
    cg_xyz = np.asarray(cg_xyz, dtype=np.float32)
    if cg_xyz.ndim != 3 or cg_xyz.shape[-1] != 3:
        raise ValueError(f"Expected CG shape (N,L,3), got {cg_xyz.shape}")
    if not np.all(np.isfinite(cg_xyz)):
        raise ValueError("CG coordinates contain non-finite values")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError(f"eps must be finite and positive, got {eps}")
    if not np.isfinite(degeneracy_tol) or degeneracy_tol <= 0:
        raise ValueError(
            "degeneracy_tol must be finite and positive, "
            f"got {degeneracy_tol}"
        )

    n_samples, length, _ = cg_xyz.shape
    if length < 4:
        raise ValueError("At least four CG points are required.")

    O = np.mean(cg_xyz, axis=1, keepdims=True, dtype=np.float32)
    centered = cg_xyz - O

    q = max(1, min(4, length // 4))
    i1 = length // 4
    i2 = (3 * length) // 4
    i3 = length // 3
    i4 = (2 * length) // 3

    # Sequence-directed primary-axis candidates. Choosing the longest makes
    # the frame more stable without introducing a global-axis dependency.
    candidates = np.stack(
        [
            cg_xyz[:, -1] - cg_xyz[:, 0],
            np.mean(cg_xyz[:, -q:], axis=1) - np.mean(cg_xyz[:, :q], axis=1),
            cg_xyz[:, i2] - cg_xyz[:, i1],
            cg_xyz[:, i4] - cg_xyz[:, i3],
        ],
        axis=1,
    )
    norm_sq = np.sum(candidates * candidates, axis=2)
    best = np.argmax(norm_sq, axis=1)
    e1_raw = candidates[np.arange(n_samples), best]
    e1, e1_norm = normalize_vectors(e1_raw, eps)

    bad = np.where(e1_norm[:, 0] < degeneracy_tol)[0]
    if bad.size:
        raise ValueError(
            "Could not define a stable primary axis for "
            f"{bad.size} fragment(s); first indices: {bad[:10].tolist()}"
        )

    projection = np.einsum("nlj,nj->nl", centered, e1)
    perpendicular = centered - projection[:, :, None] * e1[:, None, :]
    perp_norm_sq = np.sum(perpendicular * perpendicular, axis=2)

    # Furthest bead from the primary axis defines the second direction.
    # argmax uses the lowest index in an exact tie.
    anchor_idx = np.argmax(perp_norm_sq, axis=1)
    e2_raw = perpendicular[np.arange(n_samples), anchor_idx]
    e2, e2_norm = normalize_vectors(e2_raw, eps)

    bad = np.where(e2_norm[:, 0] < degeneracy_tol)[0]
    if bad.size:
        raise ValueError(
            "Effectively collinear fragment(s) encountered. A unique "
            "rotation-independent second axis does not exist. "
            f"Count={bad.size}; first indices: {bad[:10].tolist()}"
        )

    e3, e3_norm = normalize_vectors(np.cross(e1, e2), eps)
    bad = np.where(e3_norm[:, 0] < degeneracy_tol)[0]
    if bad.size:
        raise ValueError(
            f"Could not define a third axis; first indices: {bad[:10].tolist()}"
        )

    # Re-orthogonalize e2 and stack basis vectors as columns.
    e2, _ = normalize_vectors(np.cross(e3, e1), eps)
    R = np.stack([e1, e2, e3], axis=-1).astype(np.float32)
    return R, O.astype(np.float32)


def _validate_frame_arrays(
    R_local_to_global: np.ndarray,
    O_global: np.ndarray,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    R = np.asarray(R_local_to_global, dtype=np.float32)
    O = np.asarray(O_global, dtype=np.float32)
    if R.shape != (n_samples, 3, 3):
        raise ValueError(
            "R_local_to_global must have shape "
            f"({n_samples},3,3), got {R.shape}"
        )
    if O.shape != (n_samples, 1, 3):
        raise ValueError(
            f"O_global must have shape ({n_samples},1,3), got {O.shape}"
        )
    if not np.all(np.isfinite(R)) or not np.all(np.isfinite(O)):
        raise ValueError("Frame arrays contain non-finite values")
    return R, O


def to_local(
    coords_global: np.ndarray,
    R_local_to_global: np.ndarray,
    O_global: np.ndarray,
) -> np.ndarray:
    """Transform global row-vector coordinates into their local frames."""
    coords = _coordinate_batch(coords_global, "coords_global")
    R, O = _validate_frame_arrays(R_local_to_global, O_global, coords.shape[0])
    return np.matmul(coords - O, R).astype(np.float32)


def from_local(
    coords_local: np.ndarray,
    R_local_to_global: np.ndarray,
    O_global: np.ndarray,
) -> np.ndarray:
    """Transform local row-vector coordinates back into the global frame."""
    coords = _coordinate_batch(coords_local, "coords_local")
    R, O = _validate_frame_arrays(R_local_to_global, O_global, coords.shape[0])
    return (
        np.matmul(coords, np.swapaxes(R, 1, 2)) + O
    ).astype(np.float32)


def _validate_local_range(
    local_range: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    scale = np.asarray(local_range, dtype=np.float32)
    expected = (n_samples, 1, 3)
    if scale.shape != expected:
        raise ValueError(f"local_range must have shape {expected}, got {scale.shape}")
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("local_range must contain only finite positive values")
    if not np.allclose(scale, scale[:, :, :1], rtol=1e-6, atol=1e-6):
        raise ValueError("local_range must be isotropic within each fragment")
    return scale


def denormalize_fragment_local(
    normalized_coords: np.ndarray,
    local_range: np.ndarray,
) -> np.ndarray:
    """Recover local Angstrom coordinates from normalized coordinates."""
    normalized = _coordinate_batch(normalized_coords, "normalized_coords")
    scale = _validate_local_range(local_range, normalized.shape[0])
    return ((normalized - 0.5) * scale).astype(np.float32)


def inverse_fragment_local(
    normalized_coords: np.ndarray,
    local_range: np.ndarray,
    R_local_to_global: np.ndarray,
    O_global: np.ndarray,
) -> np.ndarray:
    """Recover global Angstrom coordinates from normalized local coordinates."""
    coords_local = denormalize_fragment_local(normalized_coords, local_range)
    return from_local(coords_local, R_local_to_global, O_global)


def normalize_local_backbone(
    cg_xyz: np.ndarray,
    target_xyz: np.ndarray | None = None,
    padding: float = 4.0,
    eps: float = DEFAULT_EPS,
    degeneracy_tol: float = DEFAULT_DEGENERACY_TOL,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Normalize aligned Cartesian CG and optional AA backbone fragments.

    One isotropic range is derived from CG only and repeated over xyz to retain
    the existing BackMapNet model interface ``(N,1,3)``. Targets are not
    clipped: backbone atoms can legitimately lie outside the CG-derived range.

    Returns ``(cg_normalized, target_normalized, local_range,
    R_local_to_global, O_global)``.
    """
    cg = _coordinate_batch(cg_xyz, "cg_xyz")
    if not np.isfinite(padding) or padding <= 0:
        raise ValueError(f"padding must be finite and positive, got {padding}")

    target = None
    if target_xyz is not None:
        target = _coordinate_batch(target_xyz, "target_xyz")
        if target.shape[0] != cg.shape[0]:
            raise ValueError(
                "CG and target sample counts differ: "
                f"{cg.shape[0]} != {target.shape[0]}"
            )

    R, O = build_fragment_frames(cg, eps=eps, degeneracy_tol=degeneracy_tol)
    cg_local = to_local(cg, R, O)
    target_local = None if target is None else to_local(target, R, O)

    half_range = (
        np.max(np.abs(cg_local), axis=(1, 2), keepdims=True) + padding
    ).astype(np.float32)
    local_range = np.repeat(2.0 * half_range, 3, axis=2).astype(np.float32)
    _validate_local_range(local_range, cg.shape[0])

    cg_normalized = (0.5 + cg_local / local_range).astype(np.float32)
    target_normalized = (
        None
        if target_local is None
        else (0.5 + target_local / local_range).astype(np.float32)
    )

    if not np.all(np.isfinite(cg_normalized)):
        raise ValueError("Local CG normalization produced non-finite values")
    if target_normalized is not None and not np.all(np.isfinite(target_normalized)):
        raise ValueError("Local target normalization produced non-finite values")
    if np.any(cg_normalized < 0.0) or np.any(cg_normalized > 1.0):
        raise ValueError("CG coordinates fell outside the padded local range")

    return cg_normalized, target_normalized, local_range, R, O


def normalize_fragment_local(
    cg_xyz: np.ndarray,
    target_xyz: np.ndarray | None = None,
    padding: float = 4.0,
    eps: float = DEFAULT_EPS,
    degeneracy_tol: float = DEFAULT_DEGENERACY_TOL,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Backward-compatible descriptive alias for :func:`normalize_local_backbone`."""
    return normalize_local_backbone(
        cg_xyz,
        target_xyz,
        padding=padding,
        eps=eps,
        degeneracy_tol=degeneracy_tol,
    )
