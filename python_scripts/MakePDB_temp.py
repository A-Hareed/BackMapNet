#!/usr/bin/env python3
"""
Write multi-chain all-atom PDB frames from a flattened coordinate array.

This writer expects coordinate columns in residue order:
  backbone (N,CA,C,O) + sidechain atoms
where sidechain atom order matches reorder_sidechain_pdbs2.py training order.
"""

import argparse
import concurrent.futures
import errno
import multiprocessing
import os
import sys
import time
from concurrent.futures.process import BrokenProcessPool
from typing import List, Tuple

import numpy as np


BACKBONE_ATOMS = ("N", "CA", "C", "O")

# Must stay aligned with reorder_sidechain_pdbs2.py ATOM_ORDER flattening.
SIDECHAIN_ATOMS = {
    "LYS": ["CB", "CG", "CD", "CE", "NZ"],
    "ALA": ["CB"],
    "CYS": ["CB", "SG"],
    "GLN": ["CB", "CG", "CD", "OE1", "NE2"],
    "VAL": ["CB", "CG1", "CG2"],
    "ASN": ["CB", "CG", "OD1", "ND2"],
    "LEU": ["CB", "CG", "CD1", "CD2"],
    "THR": ["CB", "CG2", "OG1"],
    "PHE": ["CB", "CG", "CD1", "CE1", "CZ", "CE2", "CD2"],
    "SER": ["CB", "OG"],
    "PRO": ["CD", "CG", "CB"],
    "TYR": ["CB", "CG", "CD1", "CE1", "CZ", "OH", "CE2", "CD2"],
    "HIS": ["CB", "CG", "ND1", "CE1", "NE2", "CD2"],
    "ARG": ["CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "TRP": ["CB", "CG", "CD1", "NE1", "CE2", "CZ2", "CH2", "CZ3", "CE3", "CD2"],
    "ILE": ["CB", "CG2", "CG1", "CD"],
    "GLU": ["CB", "CG", "CD", "OE1", "OE2"],
    "ASP": ["CB", "CG", "OD1", "OD2"],
    "MET": ["CB", "CG", "SD", "CE"],
    "GLY": [],
}

RES_ALIASES = {
    "HSD": "HIS",
    "HSE": "HIS",
    "HSP": "HIS",
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "MSE": "MET",
}

CHAIN_ID_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

PDB_ATOM_TMPL = (
    "{record:<6s}{serial:>5d} {name:^4s}{altLoc:1s}{resName:>3s} {chainID:1s}"
    "{resSeq:>4d}{iCode:1s}   {x:8.3f}{y:8.3f}{z:8.3f}"
    "{occupancy:6.2f}{tempFactor:6.2f}          {element:>2s}{charge:2s}"
)
PDB_TER_TMPL = "TER   {serial:>5d}      {resName:>3s} {chainID:1s}{resSeq:>4d}\n"


_WORKER_COORDS = None
_WORKER_FRAME_TEMPLATE = b""
_WORKER_EXPECTED_VALUES = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write all-atom PDB frames from flattened coordinate arrays."
    )
    parser.add_argument(
        "--coords-file",
        required=True,
        help="Input npy coordinates with shape (n_frames, 3*total_atoms).",
    )
    parser.add_argument(
        "--sequence-file",
        required=True,
        help="Sequence text; residues comma-separated, chains separated by '|'.",
    )
    parser.add_argument(
        "--output-dir",
        default="pdb_frames",
        help="Directory for generated PDB files.",
    )
    parser.add_argument(
        "--frame-spec",
        default="all",
        help="Frame selection: all, single index (5), range (0-99), or list (0,5,10).",
    )
    parser.add_argument(
        "--frame-index-file",
        default="",
        help="Optional newline-separated frame indices; intersect with --frame-spec. "
             "Used to exclude deferred stereochemistry repairs from PDB export.",
    )
    parser.add_argument(
        "--filename-template",
        default="frame_BackMapNet_V3_{frame}.pdb",
        help="Output filename template. Available fields: {frame}, {i}.",
    )
    parser.add_argument(
        "--chain-lengths",
        default="",
        help=(
            "Optional CSV chain lengths to enforce chain boundaries when the sequence "
            "file is a single flat list (no '|'). Example: 546,215,546,215,121"
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Parallel frame writers (default: 1).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=0,
        help="Progress interval in frames; 0 selects a concise automatic interval.",
    )
    return parser.parse_args()


def normalize_residue_name(res_name: str) -> str:
    name = res_name.strip().upper()
    return RES_ALIASES.get(name, name)


def parse_sequence(seq_path: str) -> List[List[str]]:
    with open(seq_path, "r", encoding="utf-8") as handle:
        raw = handle.read().strip()
    if not raw:
        raise ValueError(f"Sequence file is empty: {seq_path}")

    chain_blocks = [blk.strip() for blk in raw.split("|") if blk.strip()]
    if not chain_blocks:
        raise ValueError(f"No residues found in sequence file: {seq_path}")

    chains: List[List[str]] = []
    for block in chain_blocks:
        residues = []
        for tok in block.split(","):
            tok = tok.strip()
            if not tok:
                continue
            res = normalize_residue_name(tok)
            if res not in SIDECHAIN_ATOMS:
                raise KeyError(f"Unknown residue '{tok}' (normalized '{res}') in {seq_path}")
            residues.append(res)
        if residues:
            chains.append(residues)

    if not chains:
        raise ValueError(f"No valid residues parsed from sequence file: {seq_path}")
    if len(chains) > len(CHAIN_ID_ALPHABET):
        raise ValueError(
            f"Too many chains ({len(chains)}) for one-character chain IDs."
        )
    return chains


def parse_chain_lengths(chain_lengths_csv: str) -> List[int]:
    text = (chain_lengths_csv or "").strip()
    if not text:
        return []
    lengths = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        value = int(tok)
        if value <= 0:
            raise ValueError(f"Invalid chain length '{tok}' in --chain-lengths.")
        lengths.append(value)
    return lengths


def apply_chain_lengths(chains: List[List[str]], chain_lengths: List[int]) -> List[List[str]]:
    if not chain_lengths:
        return chains

    flat = [res for chain in chains for res in chain]
    if sum(chain_lengths) != len(flat):
        raise ValueError(
            "Chain-length sum does not match sequence residue count: "
            f"sum(chain_lengths)={sum(chain_lengths)} residues={len(flat)}."
        )

    out: List[List[str]] = []
    start = 0
    for n in chain_lengths:
        out.append(flat[start:start + n])
        start += n
    return out


def build_atom_metadata(chains: List[List[str]]) -> Tuple[List[str], List[int], List[str], List[str], List[int]]:
    atom_names: List[str] = []
    residue_indices: List[int] = []
    residue_names: List[str] = []
    chain_ids: List[str] = []
    chain_end_idxs: List[int] = []

    for c_idx, residues in enumerate(chains):
        chain_id = CHAIN_ID_ALPHABET[c_idx]
        for res_seq, res in enumerate(residues, start=1):
            for atom in BACKBONE_ATOMS:
                atom_names.append(atom)
                residue_indices.append(res_seq)
                residue_names.append(res)
                chain_ids.append(chain_id)
            for atom in SIDECHAIN_ATOMS[res]:
                atom_names.append(atom)
                residue_indices.append(res_seq)
                residue_names.append(res)
                chain_ids.append(chain_id)
        chain_end_idxs.append(len(atom_names) - 1)

    return atom_names, residue_indices, residue_names, chain_ids, chain_end_idxs


def parse_frame_spec(spec: str, n_frames: int) -> List[int]:
    spec = spec.strip().lower()
    if spec == "all":
        return list(range(n_frames))
    if "-" in spec:
        start_s, end_s = spec.split("-", 1)
        start = int(start_s)
        end = int(end_s)
        if end < start:
            raise ValueError(f"Invalid range '{spec}': end < start.")
        frames = list(range(start, end + 1))
    elif "," in spec:
        frames = [int(x.strip()) for x in spec.split(",") if x.strip()]
    else:
        frames = [int(spec)]

    for idx in frames:
        if idx < 0 or idx >= n_frames:
            raise IndexError(f"Requested frame {idx} outside valid range [0, {n_frames - 1}]")
    return frames


def filter_frame_indices(frame_indices, index_file, n_frames):
    """Keep an explicitly accepted subset, preserving the requested order."""
    if not index_file:
        return frame_indices
    with open(index_file, "r", encoding="utf-8") as handle:
        indices = [int(line.strip()) for line in handle if line.strip()]
    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate frame index in --frame-index-file")
    if any(index < 0 or index >= n_frames for index in indices):
        raise ValueError("Frame index outside coordinate array in --frame-index-file")
    accepted = set(indices)
    return [index for index in frame_indices if index in accepted]


def atom_element(atom_name: str) -> str:
    if not atom_name:
        return ""
    # PDB atom names may include digits; keep only letters for element parsing.
    letters = "".join(ch for ch in atom_name.strip().upper() if ch.isalpha())
    if not letters:
        return ""
    # Preserve two-letter ions/elements when present; keep CA reserved for alpha carbon.
    if len(letters) >= 2 and letters[:2] in {"CL", "BR", "FE", "MG", "ZN", "NA", "SE"}:
        return letters[:2]
    return letters[0]


_COORD_MARKER = "{x:8.3f}{y:8.3f}{z:8.3f}"
if PDB_ATOM_TMPL.count(_COORD_MARKER) != 1:
    raise RuntimeError("PDB atom template must contain exactly one xyz marker.")
PDB_ATOM_PREFIX_TMPL, PDB_ATOM_SUFFIX_TMPL = PDB_ATOM_TMPL.split(
    _COORD_MARKER, 1
)


def build_static_line_parts(
    atom_names: List[str],
    residue_indices: List[int],
    residue_names: List[str],
    chain_ids: List[str],
    chain_end_idxs: List[int],
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Pre-render every invariant part of an ATOM/TER record."""
    prefixes: List[str] = []
    suffixes: List[str] = []
    chain_ends = set(chain_end_idxs)
    atom_serial = 1

    for i, atom_name in enumerate(atom_names):
        prefix = PDB_ATOM_PREFIX_TMPL.format(
            record="ATOM",
            serial=atom_serial,
            name=atom_name,
            altLoc=" ",
            resName=residue_names[i],
            chainID=chain_ids[i],
            resSeq=residue_indices[i],
            iCode=" ",
        )
        suffix = PDB_ATOM_SUFFIX_TMPL.format(
            occupancy=1.00,
            tempFactor=0.00,
            element=atom_element(atom_name),
            charge="",
        ) + "\n"
        atom_serial += 1

        if i in chain_ends:
            suffix += PDB_TER_TMPL.format(
                serial=atom_serial,
                resName=residue_names[i],
                chainID=chain_ids[i],
                resSeq=residue_indices[i],
            )
            atom_serial += 1

        prefixes.append(prefix)
        suffixes.append(suffix)

    return tuple(prefixes), tuple(suffixes)


def build_frame_template(
    prefixes: Tuple[str, ...],
    suffixes: Tuple[str, ...],
) -> bytes:
    """Build one ASCII frame template with placeholders only for xyz values."""
    return (
        "".join(
            prefix + "%8.3f%8.3f%8.3f" + suffix
            for prefix, suffix in zip(prefixes, suffixes)
        )
        + "END\n"
    ).encode("ascii")


def _write_cached_frame_pdb(
    coords: np.ndarray,
    out_path: str,
    frame_template: bytes,
    expected_values: int,
) -> int:
    """Fill all xyz fields at once, then atomically write one PDB frame."""
    flat_coords = np.asarray(coords).reshape(-1)
    if flat_coords.size != expected_values:
        raise ValueError(
            f"Coordinate width mismatch for frame: got {flat_coords.size}, "
            f"expected {expected_values}."
        )

    # ndarray.tolist() performs the NumPy-scalar to Python-float conversion in C.
    # A single bytes-format operation is substantially faster than formatting
    # three coordinates in Python for every atom, while preserving legacy output.
    body = frame_template % tuple(flat_coords.tolist())

    parent = os.path.dirname(out_path) or "."
    temp_path = os.path.join(
        parent,
        f".{os.path.basename(out_path)}.tmp-{os.getpid()}-{time.time_ns()}",
    )
    try:
        with open(temp_path, "xb") as handle:
            handle.write(body)
        os.replace(temp_path, out_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    return len(body)


def write_frame_pdb(
    coords: np.ndarray,
    out_path: str,
    atom_names: List[str],
    residue_indices: List[int],
    residue_names: List[str],
    chain_ids: List[str],
    chain_end_idxs: List[int],
) -> None:
    prefixes, suffixes = build_static_line_parts(
        atom_names,
        residue_indices,
        residue_names,
        chain_ids,
        chain_end_idxs,
    )
    frame_template = build_frame_template(prefixes, suffixes)
    _write_cached_frame_pdb(coords, out_path, frame_template, len(prefixes) * 3)


def _load_coords_2d(coords_file: str) -> np.ndarray:
    coords = np.load(coords_file, mmap_mode="r", allow_pickle=False)
    if coords.ndim == 1:
        coords = coords.reshape(1, -1)
    if coords.ndim != 2:
        raise ValueError(f"coords array must be 2D, got shape {coords.shape}")
    return coords


def _init_writer_worker(
    coords_file: str,
    frame_template: bytes,
    expected_values: int,
) -> None:
    global _WORKER_COORDS, _WORKER_FRAME_TEMPLATE, _WORKER_EXPECTED_VALUES
    _WORKER_COORDS = _load_coords_2d(coords_file)
    _WORKER_FRAME_TEMPLATE = frame_template
    _WORKER_EXPECTED_VALUES = expected_values
    if _WORKER_COORDS.shape[1] != _WORKER_EXPECTED_VALUES:
        raise ValueError(
            f"Coordinate width mismatch in worker: got {_WORKER_COORDS.shape[1]}, "
            f"expected {_WORKER_EXPECTED_VALUES}."
        )


def _write_worker_task(task: Tuple[int, str]) -> Tuple[int, str, int]:
    frame_idx, out_path = task
    if _WORKER_COORDS is None:
        raise RuntimeError("PDB writer worker was not initialized.")
    byte_count = _write_cached_frame_pdb(
        _WORKER_COORDS[frame_idx],
        out_path,
        _WORKER_FRAME_TEMPLATE,
        _WORKER_EXPECTED_VALUES,
    )
    return frame_idx, out_path, byte_count


def _preflight_output_tasks(
    output_dir: str,
    filename_template: str,
    frame_indices: List[int],
    coords_file: str,
    sequence_file: str,
) -> List[Tuple[int, str]]:
    output_root = os.path.realpath(os.path.abspath(output_dir))
    os.makedirs(output_root, exist_ok=True)
    protected = {
        os.path.normcase(os.path.realpath(os.path.abspath(coords_file))),
        os.path.normcase(os.path.realpath(os.path.abspath(sequence_file))),
    }
    seen = set()
    tasks: List[Tuple[int, str]] = []

    for out_i, frame_idx in enumerate(frame_indices):
        try:
            file_name = filename_template.format(frame=frame_idx, i=out_i)
        except Exception as exc:
            raise ValueError(
                f"Invalid --filename-template for frame {frame_idx}: {exc}"
            ) from exc
        if not file_name or file_name.endswith((os.sep, "/")):
            raise ValueError(
                f"Filename template produced an invalid path for frame {frame_idx!r}."
            )

        target = os.path.realpath(os.path.abspath(os.path.join(output_root, file_name)))
        try:
            inside_output = os.path.commonpath([output_root, target]) == output_root
        except ValueError:
            inside_output = False
        if not inside_output or target == output_root:
            raise ValueError(
                f"Output path escapes --output-dir for frame {frame_idx}: {file_name}"
            )

        key = os.path.normcase(target)
        if key in seen:
            raise ValueError(
                f"Filename collision for selected frames at: {target}"
            )
        if key in protected:
            raise ValueError(f"Refusing to overwrite an input file: {target}")
        seen.add(key)
        tasks.append((frame_idx, target))

    for _, target in tasks:
        os.makedirs(os.path.dirname(target), exist_ok=True)
    return tasks


def _pool_unavailable(exc: OSError) -> bool:
    return exc.errno in {errno.EACCES, errno.ENOSYS, errno.EPERM}


class _ProcessPoolUnavailable(RuntimeError):
    pass


def _write_tasks_parallel(
    tasks: List[Tuple[int, str]],
    *,
    coords_file: str,
    coords_all: np.ndarray,
    frame_template: bytes,
    expected_values: int,
    workers: int,
    on_complete,
) -> None:
    global _WORKER_COORDS, _WORKER_FRAME_TEMPLATE, _WORKER_EXPECTED_VALUES
    executor = None
    futures = {}
    task_iter = iter(tasks)
    max_in_flight = max(workers, workers * 2)

    # This command is a fresh, single-threaded CLI process. On Unix, fork lets
    # workers share the read-only mmap and static frame template copy-on-write,
    # avoiding repeated NumPy loads and template construction. Spawn-only
    # platforms receive the same prebuilt template through the initializer.
    try:
        worker_context = multiprocessing.get_context("fork")
    except ValueError:
        worker_context = multiprocessing.get_context()
        worker_initializer = _init_writer_worker
        worker_initargs = (coords_file, frame_template, expected_values)
    else:
        _WORKER_COORDS = coords_all
        _WORKER_FRAME_TEMPLATE = frame_template
        _WORKER_EXPECTED_VALUES = expected_values
        worker_initializer = None
        worker_initargs = ()

    def submit_one() -> bool:
        try:
            task = next(task_iter)
        except StopIteration:
            return False
        try:
            future = executor.submit(_write_worker_task, task)
        except OSError as exc:
            if _pool_unavailable(exc):
                raise _ProcessPoolUnavailable(str(exc)) from exc
            raise
        futures[future] = task
        return True

    try:
        try:
            executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=workers,
                mp_context=worker_context,
                initializer=worker_initializer,
                initargs=worker_initargs,
            )
        except OSError as exc:
            if _pool_unavailable(exc):
                raise _ProcessPoolUnavailable(str(exc)) from exc
            raise

        for _ in range(min(max_in_flight, len(tasks))):
            submit_one()

        while futures:
            done, _ = concurrent.futures.wait(
                futures,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                task = futures.pop(future)
                try:
                    _, out_path, byte_count = future.result()
                except BrokenProcessPool as exc:
                    raise _ProcessPoolUnavailable(str(exc)) from exc
                except Exception as exc:
                    frame_idx, out_path = task
                    for pending in futures:
                        pending.cancel()
                    raise RuntimeError(
                        f"PDB export failed for frame {frame_idx} at {out_path}: {exc}"
                    ) from exc
                on_complete(out_path, byte_count)
                submit_one()
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def _write_tasks_serial(
    tasks: List[Tuple[int, str]],
    coords_all: np.ndarray,
    frame_template: bytes,
    expected_values: int,
    on_complete,
) -> None:
    for frame_idx, out_path in tasks:
        byte_count = _write_cached_frame_pdb(
            coords_all[frame_idx], out_path, frame_template, expected_values
        )
        on_complete(out_path, byte_count)


def main() -> None:
    args = parse_args()
    if args.jobs <= 0:
        raise ValueError("--jobs must be a positive integer.")
    if args.progress_every < 0:
        raise ValueError("--progress-every cannot be negative.")

    chains = parse_sequence(args.sequence_file)
    chain_lengths = parse_chain_lengths(args.chain_lengths)
    chains = apply_chain_lengths(chains, chain_lengths)
    metadata = build_atom_metadata(chains)
    atom_names, residue_indices, residue_names, chain_ids, chain_end_idxs = metadata
    prefixes, suffixes = build_static_line_parts(*metadata)
    frame_template = build_frame_template(prefixes, suffixes)
    total_atoms = len(atom_names)

    coords_all = _load_coords_2d(args.coords_file)
    n_frames, n_cols = coords_all.shape
    expected_cols = total_atoms * 3
    if n_cols != expected_cols:
        raise ValueError(
            f"Coordinate width mismatch for {args.coords_file}: got {n_cols}, expected {expected_cols} "
            f"(total_atoms={total_atoms})."
        )

    frame_indices = filter_frame_indices(
        parse_frame_spec(args.frame_spec, n_frames), args.frame_index_file, n_frames)
    if args.frame_index_file:
        for frame_index in frame_indices:
            if not np.isfinite(coords_all[frame_index]).all():
                raise ValueError("Cannot export nonfinite coordinates; exclude deferred repair rows.")
    tasks = _preflight_output_tasks(
        args.output_dir,
        args.filename_template,
        frame_indices,
        args.coords_file,
        args.sequence_file,
    )
    selected_count = len(tasks)
    workers = min(args.jobs, selected_count) if selected_count else 0
    progress_every = args.progress_every or max(
        25, (selected_count + 9) // 10
    )
    started = time.perf_counter()
    completed_paths = set()
    byte_counts = {}

    print(
        f"[pdb-export] Writing {selected_count} frame(s), "
        f"{total_atoms} atoms/frame, workers={workers or 1} ...",
        flush=True,
    )

    def on_complete(out_path: str, byte_count: int) -> None:
        if out_path in completed_paths:
            return
        completed_paths.add(out_path)
        byte_counts[out_path] = byte_count
        completed = len(completed_paths)
        if completed == selected_count or completed % progress_every == 0:
            elapsed = time.perf_counter() - started
            rate = completed / max(elapsed, 1.0e-9)
            print(
                f"[pdb-export] Wrote {completed}/{selected_count} frames "
                f"({rate:.2f} frames/s)",
                flush=True,
            )

    if workers <= 1:
        _write_tasks_serial(
            tasks,
            coords_all,
            frame_template,
            expected_cols,
            on_complete,
        )
    else:
        try:
            _write_tasks_parallel(
                tasks,
                coords_file=args.coords_file,
                coords_all=coords_all,
                frame_template=frame_template,
                expected_values=expected_cols,
                workers=workers,
                on_complete=on_complete,
            )
        except _ProcessPoolUnavailable as exc:
            print(
                "[pdb-export] Worker processes are unavailable; restarting "
                f"serially ({exc}).",
                file=sys.stderr,
                flush=True,
            )
            _write_tasks_serial(
                tasks,
                coords_all,
                frame_template,
                expected_cols,
                on_complete,
            )

    elapsed = time.perf_counter() - started
    total_bytes = sum(byte_counts.values())
    rate = selected_count / max(elapsed, 1.0e-9)
    print(
        f"[pdb-export] Completed {selected_count} frame(s) in {elapsed:.2f}s "
        f"({rate:.2f} frames/s, {total_bytes / 1_000_000:.1f} MB) -> "
        f"{os.path.realpath(os.path.abspath(args.output_dir))}",
        flush=True,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
