#!/usr/bin/env python3
"""Fast, legacy-compatible batch PDB preprocessing for BackMapNet.

The historical shell path launched two to four NumPy/Python processes per
frame and scanned each CG PDB twice when side-chain inputs were enabled.  This
module keeps a persistent worker pool, extracts backbone and side-chain CG
arrays in one file pass, and writes each final cluster array once.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import errno
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ARRAY_CG = "cg"
ARRAY_AA = "aa"
ARRAY_SC_CG = "sc_cg"
ARRAY_SC_AA = "sc_aa"


@dataclass(frozen=True)
class FrameTask:
    frame: str
    cg_pdb: str
    archive_path: str
    aa_pdb: str | None = None
    aa_sc_pdb: str | None = None
    run_sidechain: bool = False


@dataclass
class FrameResult:
    frame: str
    archive_path: str
    shapes: dict[str, tuple[int, int]]
    warning_counts: dict[str, int]
    sequences: dict[str, list[str]] | None = None


def _xyz(line: str) -> tuple[float, float, float]:
    return (
        float(line[30:38].strip()),
        float(line[38:46].strip()),
        float(line[46:54].strip()),
    )


def _model_array(
    models: list[list[float]],
    path: str | os.PathLike[str],
    label: str,
) -> np.ndarray:
    if not models:
        raise ValueError(f"No {label} coordinates found in {path}")
    try:
        array = np.asarray(models, dtype=np.float32)
    except ValueError as exc:
        widths = [len(model) for model in models]
        raise ValueError(
            f"Inconsistent {label} model widths in {path}: {widths[:10]}"
        ) from exc
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError(f"Invalid {label} coordinate shape from {path}: {array.shape}")
    return array


def parse_combined_cg_pdb(
    path: str | os.PathLike[str],
    *,
    run_sidechain: bool,
    collect_sequences: bool,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]], dict[str, int]]:
    """Extract legacy CG-backbone and CG-side-chain products in one scan."""
    path = str(path)
    bb_current: list[float] = []
    bb_models: list[list[float]] = []
    sc_current: list[float] = []
    sc_models: list[list[float]] = []

    bb_sequence: list[str] = []
    full_sequence: list[str] = []
    sc_sequence: list[str] = []
    bb_sequence_done = False
    bb_previous_resseq: int | None = None
    sc_first_model_done = False
    sc_previous_residue: tuple[str, int, str] | None = None
    warnings: Counter[str] = Counter()

    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                if bb_current:
                    bb_models.append(bb_current)
                    bb_current = []
                    if collect_sequences and not bb_sequence_done:
                        bb_sequence_done = True
                bb_previous_resseq = None

                if run_sidechain:
                    if sc_current:
                        sc_models.append(sc_current)
                        sc_current = []
                    sc_first_model_done = True
                continue

            if not line.startswith("ATOM") or len(line) < 54:
                continue

            atom_name = line[12:16].strip()
            residue_name = line[17:21].strip()
            chain_id = line[21].strip() or "_"
            insertion_code = line[26].strip()
            try:
                residue_number = int(line[22:26].strip())
            except ValueError:
                warnings["invalid_residue_number"] += 1
                continue

            bb_coordinates: tuple[float, float, float] | None = None
            bb_coordinate_ok = False
            if atom_name == "BB":
                try:
                    bb_coordinates = _xyz(line)
                except ValueError:
                    warnings["invalid_cg_coordinate"] += 1
                else:
                    bb_current.extend(bb_coordinates)
                    bb_coordinate_ok = True

                # The legacy backbone sequence only accepted BB records whose
                # coordinates parsed successfully.
                if (
                    collect_sequences
                    and not bb_sequence_done
                    and bb_coordinate_ok
                    and residue_name != "CRAZY"
                ):
                    if (
                        bb_previous_resseq is None
                        or residue_number != bb_previous_resseq
                    ):
                        if residue_number == 1 and len(bb_sequence) > 1:
                            bb_sequence.append("|")
                        bb_sequence.append(residue_name)
                        bb_previous_resseq = residue_number

            if run_sidechain:
                keep_sc_coordinate = atom_name != "BB" or residue_name == "ALA"
                sc_coordinate_ok = True
                if keep_sc_coordinate:
                    if atom_name == "BB":
                        # ALA BB is the side-chain surrogate. Reuse the common
                        # parse and preserve the legacy bad-coordinate skip.
                        sc_coordinates = bb_coordinates
                        sc_coordinate_ok = bb_coordinate_ok
                    else:
                        try:
                            sc_coordinates = _xyz(line)
                        except ValueError:
                            warnings["invalid_cg_coordinate"] += 1
                            sc_coordinates = None
                            sc_coordinate_ok = False

                    if sc_coordinate_ok and sc_coordinates is not None:
                        sc_current.extend(sc_coordinates)

                # For non-ALA BB records, the legacy side-chain sequence did
                # not require parseable xyz because BB was not a kept SC bead.
                if (
                    collect_sequences
                    and not sc_first_model_done
                    and atom_name == "BB"
                    and sc_coordinate_ok
                ):
                    residue_key = (chain_id, residue_number, insertion_code)
                    if (
                        sc_previous_residue is None
                        or residue_key != sc_previous_residue
                    ):
                        full_sequence.append(residue_name)
                        if residue_name != "GLY":
                            sc_sequence.append(residue_name)
                        sc_previous_residue = residue_key

    if bb_current:
        bb_models.append(bb_current)
    if run_sidechain and sc_current:
        sc_models.append(sc_current)

    arrays = {ARRAY_CG: _model_array(bb_models, path, "backbone CG")}
    if run_sidechain:
        arrays[ARRAY_SC_CG] = _model_array(
            sc_models, path, "side-chain CG"
        )

    sequences = {
        "backbone": bb_sequence,
        "full": full_sequence,
        "sidechain": sc_sequence,
    }
    return arrays, sequences, dict(warnings)


def parse_heavy_atom_pdb(
    path: str | os.PathLike[str],
    *,
    sidechain: bool,
) -> tuple[np.ndarray, dict[str, int]]:
    """Extract one legacy flattened heavy-atom row from an AA PDB."""
    path = str(path)
    coordinates: list[float] = []
    warnings: Counter[str] = Counter()

    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith("ATOM") or len(line) < 54:
                continue
            atom_name = line[12:16].strip()
            keep = not atom_name.startswith("H") and atom_name != "OXT"
            if sidechain:
                keep = keep and "OT" not in atom_name
            if not keep:
                continue
            try:
                coordinates.extend(_xyz(line))
            except ValueError:
                warnings["invalid_aa_coordinate"] += 1

    if not coordinates:
        label = "side-chain AA" if sidechain else "backbone AA"
        raise ValueError(f"No {label} coordinates found in {path}")
    return np.asarray(coordinates, dtype=np.float32).reshape(1, -1), dict(warnings)


def _merge_warning_counts(target: Counter[str], values: dict[str, int]) -> None:
    target.update(values)


def process_frame(task: FrameTask, collect_sequences: bool = False) -> FrameResult:
    arrays, sequences, cg_warnings = parse_combined_cg_pdb(
        task.cg_pdb,
        run_sidechain=task.run_sidechain,
        collect_sequences=collect_sequences,
    )
    warnings: Counter[str] = Counter(cg_warnings)

    if task.aa_pdb is not None:
        arrays[ARRAY_AA], aa_warnings = parse_heavy_atom_pdb(
            task.aa_pdb, sidechain=False
        )
        _merge_warning_counts(warnings, aa_warnings)
    if task.aa_sc_pdb is not None:
        arrays[ARRAY_SC_AA], aa_sc_warnings = parse_heavy_atom_pdb(
            task.aa_sc_pdb, sidechain=True
        )
        _merge_warning_counts(warnings, aa_sc_warnings)

    np.savez(task.archive_path, **arrays)
    return FrameResult(
        frame=task.frame,
        archive_path=task.archive_path,
        shapes={key: tuple(value.shape) for key, value in arrays.items()},
        warning_counts=dict(warnings),
        sequences=sequences if collect_sequences else None,
    )


def _write_sequence_if_missing(path: Path, values: list[str]) -> bool:
    if not values or path.exists():
        return False
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(",".join(values))
    except FileExistsError:
        return False
    return True


def _existing_array(
    output_path: Path,
    fresh_start: bool,
) -> np.ndarray | None:
    if fresh_start or not output_path.exists():
        return None
    existing = np.load(output_path, mmap_mode="r")
    if existing.ndim == 1:
        existing = existing.reshape(1, -1)
    if existing.ndim != 2:
        raise ValueError(
            f"Existing output must be 1D/2D, got {output_path}: {existing.shape}"
        )
    return existing


def aggregate_array(
    key: str,
    results: list[FrameResult],
    output_path: Path,
    *,
    fresh_start: bool,
) -> tuple[tuple[int, int], np.dtype]:
    """Atomically build one final .npy with bounded peak memory."""
    shapes = [result.shapes[key] for result in results]
    widths = {shape[1] for shape in shapes}
    if len(widths) != 1:
        detail = ", ".join(
            f"frame {result.frame}: {result.shapes[key]}" for result in results
        )
        raise ValueError(f"Inconsistent widths for {key}: {detail}")
    width = widths.pop()
    new_rows = sum(shape[0] for shape in shapes)

    existing = _existing_array(output_path, fresh_start)
    existing_rows = 0
    output_dtype = np.dtype(np.float32)
    if existing is not None:
        if existing.shape[1] != width:
            raise ValueError(
                f"Cannot append to {output_path}: existing width "
                f"{existing.shape[1]} != new width {width}"
            )
        existing_rows = existing.shape[0]
        output_dtype = np.result_type(existing.dtype, np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(
        f".{output_path.name}.tmp-{os.getpid()}.npy"
    )
    try:
        output = np.lib.format.open_memmap(
            temp_path,
            mode="w+",
            dtype=output_dtype,
            shape=(existing_rows + new_rows, width),
        )
        cursor = 0
        if existing is not None:
            output[:existing_rows] = existing
            cursor = existing_rows

        for result in results:
            with np.load(result.archive_path, allow_pickle=False) as archive:
                array = np.asarray(archive[key])
                expected_shape = result.shapes[key]
                if array.shape != expected_shape:
                    raise ValueError(
                        f"Frame {result.frame} {key} changed shape: "
                        f"{array.shape} vs {expected_shape}"
                    )
                next_cursor = cursor + array.shape[0]
                output[cursor:next_cursor] = array
                cursor = next_cursor

        output.flush()
        del output
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    return (existing_rows + new_rows, width), np.dtype(output_dtype)


def validate_aggregation(
    key: str,
    results: list[FrameResult],
    output_path: Path,
    *,
    fresh_start: bool,
) -> None:
    """Validate every predictable failure before any output is replaced."""
    try:
        shapes = [result.shapes[key] for result in results]
    except KeyError as exc:
        missing = [result.frame for result in results if key not in result.shapes]
        raise ValueError(f"Missing {key} arrays for frame(s): {missing}") from exc

    invalid = [
        shape
        for shape in shapes
        if len(shape) != 2 or shape[0] < 1 or shape[1] < 1
    ]
    if invalid:
        raise ValueError(f"Invalid shapes for {key}: {invalid[:10]}")
    widths = {shape[1] for shape in shapes}
    if len(widths) != 1:
        detail = ", ".join(
            f"frame {result.frame}: {result.shapes[key]}" for result in results
        )
        raise ValueError(f"Inconsistent widths for {key}: {detail}")

    existing = _existing_array(output_path, fresh_start)
    if existing is not None and existing.shape[1] != next(iter(widths)):
        raise ValueError(
            f"Cannot append to {output_path}: existing width "
            f"{existing.shape[1]} != new width {next(iter(widths))}"
        )


def validate_frame_alignment(
    keys: list[str],
    results: list[FrameResult],
) -> None:
    """Require products from each frame to describe the same model rows."""
    if len(keys) < 2:
        return
    for result in results:
        row_counts = {key: result.shapes[key][0] for key in keys}
        if len(set(row_counts.values())) != 1:
            detail = ", ".join(
                f"{key}={rows}" for key, rows in row_counts.items()
            )
            raise ValueError(
                f"Frame {result.frame} has mismatched model rows: {detail}"
            )


def _copy_backbone_cg(source: Path, destination: Path) -> None:
    temp_path = destination.with_name(
        f".{destination.name}.tmp-{os.getpid()}"
    )
    try:
        shutil.copyfile(source, temp_path)
        os.replace(temp_path, destination)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def build_task(
    frame: str | int,
    archive_path: Path,
    *,
    cg_pdb_dir: Path,
    aa_pdb_dir: Path | None,
    aa_sc_pdb_dir: Path | None,
    run_sidechain: bool,
) -> FrameTask:
    frame = str(frame)
    return FrameTask(
        frame=frame,
        cg_pdb=str(cg_pdb_dir / f"CG_frame_{frame}.pdb"),
        aa_pdb=(
            None if aa_pdb_dir is None else str(aa_pdb_dir / f"frame_{frame}.pdb")
        ),
        aa_sc_pdb=(
            None
            if aa_sc_pdb_dir is None
            else str(aa_sc_pdb_dir / f"frame_{frame}_SC.pdb")
        ),
        run_sidechain=run_sidechain,
        archive_path=str(archive_path),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fast parallel PDB-to-cluster preprocessing for BackMapNet."
    )
    parser.add_argument("--pdb-name", required=True)
    parser.add_argument("--cg-pdb-dir", required=True, type=Path)
    parser.add_argument("--aa-pdb-dir", type=Path)
    parser.add_argument("--aa-sc-pdb-dir", type=Path)
    parser.add_argument("--run-sidechain", action="store_true")
    parser.add_argument(
        "--sc-cluster-id",
        default="2",
        help="Side-chain cluster filename token; leading zeroes are preserved.",
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--fresh-start", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    parser.add_argument(
        "--frames",
        nargs="+",
        required=True,
        help="Frame filename tokens; leading zeroes are preserved.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=0,
        help="Progress interval in frames; 0 chooses a concise automatic interval.",
    )
    return parser


def run_batch(args: argparse.Namespace) -> dict[str, tuple[int, int]]:
    if args.jobs <= 0:
        raise ValueError("--jobs must be positive")
    cluster_id = str(args.sc_cluster_id)
    if not cluster_id.isdigit():
        raise ValueError("--sc-cluster-id must be a non-negative integer token")
    if args.progress_every < 0:
        raise ValueError("--progress-every cannot be negative")
    if not args.frames:
        raise ValueError("--frames cannot be empty")
    frames = [str(frame) for frame in args.frames]
    if any(not frame.isdigit() for frame in frames):
        raise ValueError("--frames must contain non-negative integer tokens")
    if len(set(frames)) != len(frames):
        raise ValueError("--frames contains duplicates")
    if args.aa_sc_pdb_dir is not None and not args.run_sidechain:
        raise ValueError("--aa-sc-pdb-dir requires --run-sidechain")
    if args.aa_pdb_dir is not None and args.run_sidechain and args.aa_sc_pdb_dir is None:
        raise ValueError("Full side-chain mode requires --aa-sc-pdb-dir")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    total = len(frames)
    workers = min(args.jobs, total)
    print(
        f"[pdb] Parsing {total} frame(s) with {workers} persistent worker(s) ...",
        flush=True,
    )

    results_by_frame: dict[str, FrameResult] = {}
    warning_totals: Counter[str] = Counter()
    progress_every = args.progress_every or max(25, (total + 9) // 10)

    temp_root = os.environ.get("TMPDIR")
    with tempfile.TemporaryDirectory(
        prefix="backmapnet_pdb_", dir=temp_root
    ) as temp_dir:
        temp_path = Path(temp_dir)
        tasks = [
            build_task(
                frame,
                temp_path / f"frame_{frame}.npz",
                cg_pdb_dir=args.cg_pdb_dir,
                aa_pdb_dir=args.aa_pdb_dir,
                aa_sc_pdb_dir=args.aa_sc_pdb_dir,
                run_sidechain=args.run_sidechain,
            )
            for frame in frames
        ]

        completed = 0
        if total > 1 and workers > 1:
            try:
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=workers
                ) as executor:
                    future_to_task = {
                        executor.submit(process_frame, task, index == 0): task
                        for index, task in enumerate(tasks)
                    }
                    for future in concurrent.futures.as_completed(future_to_task):
                        task = future_to_task[future]
                        try:
                            result = future.result()
                        except Exception as exc:
                            for pending in future_to_task:
                                pending.cancel()
                            raise RuntimeError(
                                f"PDB preprocessing failed for frame {task.frame}: {exc}"
                            ) from exc
                        results_by_frame[result.frame] = result
                        warning_totals.update(result.warning_counts)
                        completed += 1
                        if completed == total or completed % progress_every == 0:
                            print(
                                f"[pdb] Parsed {completed}/{total} frames",
                                flush=True,
                            )
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.ENOSYS, errno.EPERM}:
                    raise
                print(
                    "[pdb] Worker processes are unavailable; continuing "
                    "serially.",
                    file=sys.stderr,
                    flush=True,
                )
                results_by_frame.clear()
                warning_totals.clear()
                completed = 0

        if completed == 0:
            for index, task in enumerate(tasks):
                result = process_frame(task, collect_sequences=index == 0)
                results_by_frame[result.frame] = result
                warning_totals.update(result.warning_counts)
                completed += 1
                if total > 1 and (
                    completed == total or completed % progress_every == 0
                ):
                    print(f"[pdb] Parsed {completed}/{total} frames", flush=True)

        # Only the first requested frame collects sequences, regardless of
        # which parallel task finishes first.
        first_result = results_by_frame[frames[0]]
        sequences = first_result.sequences or {}
        _write_sequence_if_missing(
            output_dir / f"sequence_{args.pdb_name}_new.txt",
            sequences.get("backbone", []),
        )
        if args.run_sidechain:
            _write_sequence_if_missing(
                output_dir / f"sequence_{args.pdb_name}_FULL.txt",
                sequences.get("full", []),
            )
            _write_sequence_if_missing(
                output_dir / f"sequence_{args.pdb_name}.txt",
                sequences.get("sidechain", []),
            )

        ordered_results = [results_by_frame[frame] for frame in frames]
        output_specs: list[tuple[str, Path]] = [
            (ARRAY_CG, output_dir / "cluster_ALL_CG.npy")
        ]
        if args.aa_pdb_dir is not None:
            output_specs.append((ARRAY_AA, output_dir / "cluster_ALL.npy"))
        if args.run_sidechain:
            output_specs.append(
                (
                    ARRAY_SC_CG,
                    output_dir / f"cluster_{cluster_id}_CG_SC.npy",
                )
            )
        if args.aa_sc_pdb_dir is not None:
            output_specs.append(
                (
                    ARRAY_SC_AA,
                    output_dir / f"cluster_{cluster_id}_SC.npy",
                )
            )

        final_shapes: dict[str, tuple[int, int]] = {}
        validate_frame_alignment(
            [key for key, _ in output_specs],
            ordered_results,
        )
        for key, output_path in output_specs:
            validate_aggregation(
                key,
                ordered_results,
                output_path,
                fresh_start=args.fresh_start,
            )
        for key, output_path in output_specs:
            shape, dtype = aggregate_array(
                key,
                ordered_results,
                output_path,
                fresh_start=args.fresh_start,
            )
            final_shapes[output_path.name] = shape
            print(f"[pdb] {output_path.name}: {shape} {dtype}", flush=True)

        if args.run_sidechain:
            cg_copy = output_dir / f"cluster_{cluster_id}_CG_BB.npy"
            _copy_backbone_cg(output_dir / "cluster_ALL_CG.npy", cg_copy)
            final_shapes[cg_copy.name] = final_shapes["cluster_ALL_CG.npy"]
            print(
                f"[pdb] {cg_copy.name}: {final_shapes[cg_copy.name]} copy",
                flush=True,
            )

    if warning_totals:
        warning_text = ", ".join(
            f"{name}={count}" for name, count in sorted(warning_totals.items())
        )
        print(f"[pdb] Skipped malformed records: {warning_text}", file=sys.stderr)
    elapsed = time.perf_counter() - started
    print(
        f"[pdb] Completed {total} frame(s) in {elapsed:.2f}s "
        f"({total / max(elapsed, 1.0e-9):.2f} frames/s)",
        flush=True,
    )
    return final_shapes


def main() -> None:
    args = build_arg_parser().parse_args()
    run_batch(args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"[pdb] Error: {exc}") from exc
