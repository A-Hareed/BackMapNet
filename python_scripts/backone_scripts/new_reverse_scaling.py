import os
import numpy as np
import sys

try:
    from no_overlap import (
        end_aligned_window_starts,
        reconstruct_windows_at_starts,
    )
except ImportError:  # Support importing as a package in tests.
    from python_scripts.backone_scripts.no_overlap import (
        end_aligned_window_starts,
        reconstruct_windows_at_starts,
    )


WINDOW_RESIDUES = 32
COORDS_PER_RESIDUE = 12
COORDS_PER_WINDOW = WINDOW_RESIDUES * COORDS_PER_RESIDUE
LEGACY_LAYOUT = "sliding"
END_ALIGNED_LAYOUT = "end-aligned"
MEAN_AGGREGATION = "mean"
CG_GATED_AGGREGATION = "cg-gated"


def sliding_window_reconstruct(
    sequence,
    stride=12,
    *,
    window_starts=None,
    original_length=None,
):
    """
    Reconstruct 1D sequence from overlapping windows by averaging overlaps.
    sequence shape: [num_windows, window_size]
    """
    sequence = np.asarray(sequence)
    if window_starts is None:
        window_starts = np.arange(sequence.shape[0], dtype=np.int64) * int(stride)
    return reconstruct_windows_at_starts(
        sequence,
        window_starts,
        original_length=original_length,
    )


def calculate_rmsd(array1, array2):
    if array1.shape != array2.shape:
        raise ValueError(f"Shape mismatch for RMSD: {array1.shape} vs {array2.shape}")
    diff = array1 - array2
    return float(np.sqrt(np.mean(np.square(diff))))


def reverse_normalize_fragments_per_axis(normalized_fragments, custom_min, custom_range):
    """
    Reverse min-max normalization with per-window/per-axis min and range.
    """
    return (normalized_fragments * custom_range) + custom_min


def regroup_window_major(flat_rows, num_frames):
    """
    Convert [num_windows*num_frames, ...] (window-major) to [num_frames, num_windows, ...].
    """
    total_rows = flat_rows.shape[0]
    if total_rows % num_frames != 0:
        raise ValueError(
            f"Cannot regroup {total_rows} rows into {num_frames} frames."
        )
    num_windows = total_rows // num_frames
    reshaped = flat_rows.reshape(num_windows, num_frames, *flat_rows.shape[1:])
    return np.transpose(reshaped, [1, 0] + list(range(2, reshaped.ndim)))


def infer_num_frames(
    total_rows,
    expected_length,
    window_size=384,
    stride=12,
    end_aligned=False,
):
    """
    Infer frame count using expected reconstructed length when provided.
    Falls back to 1 for backwards compatibility.
    """
    if expected_length is None:
        return 1
    if expected_length < window_size:
        return 1
    if end_aligned:
        windows_per_frame = end_aligned_window_starts(
            expected_length, window_size
        ).size
    else:
        if (expected_length - window_size) % stride != 0:
            return 1
        windows_per_frame = ((expected_length - window_size) // stride) + 1
    if windows_per_frame <= 0:
        return 1
    if total_rows % windows_per_frame != 0:
        return 1
    return total_rows // windows_per_frame


def parse_optional_int(args, idx):
    if len(args) <= idx:
        return None
    try:
        return int(args[idx])
    except (TypeError, ValueError):
        return None


def parse_window_layout(args):
    """Remove the optional layout flag while preserving the legacy CLI."""
    args = list(args)
    layout = LEGACY_LAYOUT
    layout_explicit = False
    if "--window-layout" in args:
        layout_explicit = True
        index = args.index("--window-layout")
        if index + 1 >= len(args):
            raise SystemExit("Missing value after --window-layout")
        layout = args[index + 1].strip().lower().replace("_", "-")
        del args[index : index + 2]

    aliases = {
        "legacy": LEGACY_LAYOUT,
        "legacy-sliding": LEGACY_LAYOUT,
        LEGACY_LAYOUT: LEGACY_LAYOUT,
        END_ALIGNED_LAYOUT: END_ALIGNED_LAYOUT,
    }
    if layout not in aliases:
        raise SystemExit(
            "--window-layout must be 'sliding' or 'end-aligned'; "
            f"got {layout!r}"
        )
    return args, aliases[layout], layout_explicit


def pop_named_option(args, option, default=None):
    """Remove one ``--option value`` pair from a legacy positional argv."""
    args = list(args)
    occurrences = [index for index, value in enumerate(args) if value == option]
    if not occurrences:
        return args, default, False
    if len(occurrences) > 1:
        raise SystemExit(f"{option} may be provided only once")
    index = occurrences[0]
    if index + 1 >= len(args):
        raise SystemExit(f"Missing value after {option}")
    value = args[index + 1]
    del args[index : index + 2]
    return args, value, True


def cg_gated_window_reconstruct(
    predicted_windows,
    cg_windows,
    residue_starts,
    original_residues,
    threshold,
):
    """Reject windows using median predicted CA-to-CG distance.

    Accepted windows are averaged residue-wise. If rejection leaves a residue
    uncovered, that residue falls back to the covering window with the lowest
    median CA-to-CG score.
    """
    predicted = np.asarray(predicted_windows, dtype=np.float64)
    cg = np.asarray(cg_windows, dtype=np.float64)
    starts = np.asarray(residue_starts, dtype=np.int64)
    original_residues = int(original_residues)
    threshold = float(threshold)

    if predicted.ndim != 2 or predicted.shape[1] != COORDS_PER_WINDOW:
        raise ValueError(
            "predicted_windows must have shape (N, 384); "
            f"got {predicted.shape}"
        )
    expected_cg_shape = (predicted.shape[0], WINDOW_RESIDUES, 3)
    if cg.shape != expected_cg_shape:
        raise ValueError(
            f"cg_windows must have shape {expected_cg_shape}; got {cg.shape}"
        )
    if starts.shape != (predicted.shape[0],):
        raise ValueError(
            "residue_starts must contain one start per predicted window; "
            f"got {starts.shape} for {predicted.shape[0]} windows"
        )
    if original_residues <= 0:
        raise ValueError(f"original_residues must be positive, got {original_residues}")
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(
            f"CG gate threshold must be finite and positive, got {threshold}"
        )
    if not np.all(np.isfinite(predicted)) or not np.all(np.isfinite(cg)):
        raise ValueError("CG-gated reconstruction inputs must be finite")
    if np.any(starts < 0) or np.any(starts + WINDOW_RESIDUES > original_residues):
        raise ValueError("A gated window lies outside the requested chain length")

    predicted_atoms = predicted.reshape(-1, WINDOW_RESIDUES, 4, 3)
    ca_distances = np.linalg.norm(predicted_atoms[:, :, 1, :] - cg, axis=2)
    window_scores = np.median(ca_distances, axis=1)
    accepted = window_scores <= threshold

    coordinate_sum = np.zeros((original_residues, 4, 3), dtype=np.float64)
    counts = np.zeros(original_residues, dtype=np.int64)
    for window_index in np.flatnonzero(accepted):
        start = int(starts[window_index])
        stop = start + WINDOW_RESIDUES
        coordinate_sum[start:stop] += predicted_atoms[window_index]
        counts[start:stop] += 1

    fallback_residues = 0
    for residue_index in np.flatnonzero(counts == 0):
        candidates = np.flatnonzero(
            (starts <= residue_index)
            & (residue_index < starts + WINDOW_RESIDUES)
        )
        if candidates.size == 0:
            raise ValueError(
                "CG-gated layout leaves a residue without any covering window; "
                f"first uncovered residue is {residue_index + 1}"
            )
        best_window = int(candidates[np.argmin(window_scores[candidates])])
        local_index = int(residue_index - starts[best_window])
        coordinate_sum[residue_index] = predicted_atoms[best_window, local_index]
        counts[residue_index] = 1
        fallback_residues += 1

    reconstructed = coordinate_sum / counts[:, None, None]
    summary = {
        "accepted_windows": int(np.count_nonzero(accepted)),
        "rejected_windows": int(np.count_nonzero(~accepted)),
        "fallback_residues": int(fallback_residues),
        "median_window_score": float(np.median(window_scores)),
        "max_window_score": float(np.max(window_scores)),
    }
    return reconstructed.reshape(-1), summary


def main():
    argv, window_layout, layout_explicit = parse_window_layout(sys.argv)
    argv, window_aggregation, _aggregation_explicit = pop_named_option(
        argv, "--window-aggregation", MEAN_AGGREGATION
    )
    argv, feature_path, _feature_explicit = pop_named_option(
        argv, "--feature", None
    )
    argv, gate_threshold_text, _gate_explicit = pop_named_option(
        argv, "--cg-gate-threshold", "3.0"
    )
    window_aggregation = str(window_aggregation).strip().lower().replace("_", "-")
    if window_aggregation not in {MEAN_AGGREGATION, CG_GATED_AGGREGATION}:
        raise SystemExit(
            "--window-aggregation must be 'mean' or 'cg-gated'; "
            f"got {window_aggregation!r}"
        )
    try:
        gate_threshold = float(gate_threshold_text)
    except (TypeError, ValueError) as error:
        raise SystemExit(
            "--cg-gate-threshold must be a finite positive number"
        ) from error
    if not np.isfinite(gate_threshold) or gate_threshold <= 0.0:
        raise SystemExit("--cg-gate-threshold must be a finite positive number")
    if window_aggregation == CG_GATED_AGGREGATION:
        if window_layout != LEGACY_LAYOUT:
            raise SystemExit(
                "CG-gated aggregation requires --window-layout sliding"
            )
        if not feature_path:
            raise SystemExit(
                "CG-gated aggregation requires --feature with the normalized "
                "CG window array"
            )
    if len(argv) < 6:
        raise SystemExit(
            "Usage: python new_reverse_scaling.py pred.npy actual.npy custom_min.npy custom_range.npy "
            "chain_num [pdb_name] [frame_id] [expected_length] [num_frames] "
            "[--window-layout sliding|end-aligned] "
            "[--window-aggregation mean|cg-gated] "
            "[--feature train_feat.npy] [--cg-gate-threshold 3.0]\n"
            "Use '-' for actual.npy in CG-only mode. The default 'sliding' layout "
            "supports intermediates created before end-aligned splitting."
        )

    pred_path = argv[1]
    actual_path = argv[2]
    min_path = argv[3]
    range_path = argv[4]
    chain_num = argv[5]

    pdb_name = argv[6] if len(argv) > 6 else None
    frame_id = argv[7] if len(argv) > 7 else None
    expected_length = parse_optional_int(argv, 8)
    explicit_num_frames = parse_optional_int(argv, 9)

    end_aligned_starts = None
    if window_layout == END_ALIGNED_LAYOUT:
        if expected_length is None:
            raise ValueError(
                "expected_length is required for end-aligned window reconstruction"
            )
        if expected_length % COORDS_PER_RESIDUE != 0:
            raise ValueError(
                "expected_length must be divisible by 12 backbone coordinates; "
                f"got {expected_length}"
            )
        expected_residues = expected_length // COORDS_PER_RESIDUE
        end_aligned_starts = (
            end_aligned_window_starts(expected_residues, WINDOW_RESIDUES)
            * COORDS_PER_RESIDUE
        )

    verbose = os.environ.get("RAMA_VERBOSE", "0") == "1"

    pred_norm = np.load(pred_path)
    has_actual = (actual_path != "-") and os.path.exists(actual_path)
    actual_norm = np.load(actual_path) if has_actual else None
    custom_min = np.load(min_path)
    custom_range = np.load(range_path)
    feature_norm = (
        np.load(feature_path)
        if window_aggregation == CG_GATED_AGGREGATION
        else None
    )

    pred_3d = pred_norm.reshape(-1, 128, 3)
    actual_3d = actual_norm.reshape(-1, 128, 3) if has_actual else None
    min_3d = custom_min.reshape(-1, 1, 3)
    range_3d = custom_range.reshape(-1, 1, 3)
    feature_3d = (
        feature_norm.reshape(-1, WINDOW_RESIDUES, 3)
        if feature_norm is not None
        else None
    )

    n_rows = pred_3d.shape[0]
    actual_rows_ok = True if not has_actual else (actual_3d.shape[0] == n_rows)
    if (not actual_rows_ok) or min_3d.shape[0] != n_rows or range_3d.shape[0] != n_rows:
        raise ValueError(
            "Input row counts do not match: "
            f"pred={pred_3d.shape[0]}, actual={'NA' if actual_3d is None else actual_3d.shape[0]}, "
            f"custom_min={min_3d.shape[0]}, custom_range={range_3d.shape[0]}"
        )
    if feature_3d is not None and feature_3d.shape[0] != n_rows:
        raise ValueError(
            "Input row counts do not match for CG gating: "
            f"pred={n_rows}, feature={feature_3d.shape[0]}"
        )

    if explicit_num_frames is not None:
        num_frames = explicit_num_frames
    elif window_layout == END_ALIGNED_LAYOUT:
        windows_per_frame = end_aligned_starts.size
        if n_rows % windows_per_frame != 0:
            raise ValueError(
                f"Cannot divide {n_rows} rows into {windows_per_frame} "
                "end-aligned windows per frame"
            )
        num_frames = n_rows // windows_per_frame
    elif layout_explicit and expected_length is not None:
        if (
            expected_length < COORDS_PER_WINDOW
            or (expected_length - COORDS_PER_WINDOW) % COORDS_PER_RESIDUE != 0
        ):
            raise ValueError(
                "expected_length is incompatible with 32-residue sliding windows; "
                f"got {expected_length}"
            )
        windows_per_frame = (
            (expected_length - COORDS_PER_WINDOW) // COORDS_PER_RESIDUE
        ) + 1
        if n_rows % windows_per_frame != 0:
            raise ValueError(
                f"Cannot divide {n_rows} rows into {windows_per_frame} "
                "sliding windows per frame"
            )
        num_frames = n_rows // windows_per_frame
    else:
        num_frames = infer_num_frames(
            n_rows,
            expected_length,
            window_size=COORDS_PER_WINDOW,
            stride=COORDS_PER_RESIDUE,
        )

    if num_frames <= 0:
        raise ValueError(f"Invalid num_frames inferred/provided: {num_frames}")

    original_pred_rows = reverse_normalize_fragments_per_axis(pred_3d, min_3d, range_3d).reshape(-1, 384)
    original_actual_rows = (
        reverse_normalize_fragments_per_axis(actual_3d, min_3d, range_3d).reshape(-1, 384)
        if has_actual
        else None
    )
    original_cg_rows = (
        reverse_normalize_fragments_per_axis(feature_3d, min_3d, range_3d)
        if feature_3d is not None
        else None
    )

    original_fragments_pred = regroup_window_major(original_pred_rows, num_frames)  # [F, W, 384]
    original_fragments_actual = (
        regroup_window_major(original_actual_rows, num_frames) if has_actual else None
    )  # [F, W, 384]
    original_fragments_cg = (
        regroup_window_major(original_cg_rows, num_frames)
        if original_cg_rows is not None
        else None
    )  # [F, W, 32, 3]

    windows_per_frame = original_fragments_pred.shape[1]
    if window_layout == END_ALIGNED_LAYOUT:
        window_starts = end_aligned_starts
        reconstruction_length = expected_length
        if window_starts.size != windows_per_frame:
            raise ValueError(
                f"Expected {window_starts.size} end-aligned windows per frame for "
                f"length {expected_length}, but found {windows_per_frame}"
            )
    else:
        window_starts = (
            np.arange(windows_per_frame, dtype=np.int64) * COORDS_PER_RESIDUE
        )
        reconstruction_length = expected_length

    if has_actual and verbose:
        diff_rows = original_fragments_actual.reshape(-1, 3) - original_fragments_pred.reshape(-1, 3)
        print(
            "max/min/mean diff before reconstruction:",
            diff_rows.max(axis=0),
            diff_rows.min(axis=0),
            diff_rows.mean(axis=0),
            diff_rows.shape,
        )
        print("regrouped shapes:", original_fragments_pred.shape, original_fragments_actual.shape)
        print("num_frames:", num_frames)

    # Reconstruct per frame to full chain coordinates
    recon_pred = []
    recon_actual = [] if has_actual else None
    gate_summaries = []
    for frame in range(num_frames):
        if window_aggregation == CG_GATED_AGGREGATION:
            if reconstruction_length is None:
                raise ValueError(
                    "expected_length is required for CG-gated reconstruction"
                )
            if reconstruction_length % COORDS_PER_RESIDUE != 0:
                raise ValueError(
                    "expected_length must be divisible by 12 backbone coordinates; "
                    f"got {reconstruction_length}"
                )
            pred_full, gate_summary = cg_gated_window_reconstruct(
                original_fragments_pred[frame],
                original_fragments_cg[frame],
                window_starts // COORDS_PER_RESIDUE,
                reconstruction_length // COORDS_PER_RESIDUE,
                gate_threshold,
            )
            gate_summaries.append(gate_summary)
        else:
            pred_full = sliding_window_reconstruct(
                original_fragments_pred[frame],
                window_starts=window_starts,
                original_length=reconstruction_length,
            )
        act_full = (
            sliding_window_reconstruct(
                original_fragments_actual[frame],
                window_starts=window_starts,
                original_length=reconstruction_length,
            )
            if has_actual
            else None
        )

        if expected_length is not None and pred_full.shape[0] != expected_length:
            raise ValueError(
                f"Reconstructed length {pred_full.shape[0]} does not match expected_length {expected_length}"
            )

        recon_pred.append(pred_full)
        if has_actual:
            recon_actual.append(act_full)

    yhat_array = np.asarray(recon_pred)
    actual_array = np.asarray(recon_actual) if has_actual else None

    if gate_summaries:
        accepted_windows = sum(
            summary["accepted_windows"] for summary in gate_summaries
        )
        rejected_windows = sum(
            summary["rejected_windows"] for summary in gate_summaries
        )
        fallback_residues = sum(
            summary["fallback_residues"] for summary in gate_summaries
        )
        median_scores = np.asarray(
            [summary["median_window_score"] for summary in gate_summaries]
        )
        max_score = max(summary["max_window_score"] for summary in gate_summaries)
        print(
            "CG-gated aggregation: "
            f"threshold={gate_threshold:g} A, frames={num_frames}, "
            f"accepted_windows={accepted_windows}, "
            f"rejected_windows={rejected_windows}, "
            f"fallback_residues={fallback_residues}, "
            f"median_frame_score={np.median(median_scores):.3f} A, "
            f"max_window_score={max_score:.3f} A"
        )

    if has_actual and verbose:
        diff_recon = yhat_array.reshape(-1, 3) - actual_array.reshape(-1, 3)
        print(
            "max/min/mean diff after reconstruction:",
            diff_recon.max(axis=0),
            diff_recon.min(axis=0),
            diff_recon.mean(axis=0),
            diff_recon.shape,
        )
        print("final reconstructed shapes:", yhat_array.shape, actual_array.shape)

    arr_rmsd = None
    if has_actual:
        lst_rmsd = []
        for frame in range(num_frames):
            rmsd_actual = calculate_rmsd(actual_array[frame].reshape(-1, 3), yhat_array[frame].reshape(-1, 3))
            if verbose:
                print(f"frame {frame} rmsd: {rmsd_actual}")
            lst_rmsd.append(rmsd_actual)
        arr_rmsd = np.asarray(lst_rmsd, dtype=np.float64)
        if verbose:
            print("rmsd shape:", arr_rmsd.shape)

    # Keep old outputs for compatibility with existing downstream scripts.
    legacy_suffix = os.path.basename(range_path)
    np.save(f"pred_chain{legacy_suffix}", yhat_array)
    if has_actual:
        np.save(f"actual_chain{legacy_suffix}", actual_array)

    # Also save stable, explicit names.
    name_parts = []
    if pdb_name:
        name_parts.append(str(pdb_name))
    if frame_id:
        name_parts.append(f"frame{frame_id}")
    name_parts.append(f"chain{chain_num}")
    name_parts.append(f"frames{num_frames}")
    tag = "_".join(name_parts)

    np.save(f"pred_{tag}.npy", yhat_array)
    if has_actual:
        np.save(f"actual_{tag}.npy", actual_array)
        np.save(f"rmsd_{tag}.npy", arr_rmsd)


if __name__ == "__main__":
    main()
