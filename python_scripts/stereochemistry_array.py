#*************************************************************************
#
#   Program:    BackMapNet
#   File:       stereochemistry_array.py
#   Function:   Corrects coordinates from the backbone and sidechain models
#
#*************************************************************************
"""Array interface for the deployment's global-CG correction."""
from pathlib import Path
import argparse
import json
import numpy as np
from MakePDB_temp import build_atom_metadata


def load_coordinate_array(path, label):
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] % 3:
        raise ValueError(f'{label} must have shape (frames, 3*atoms/beads), got {array.shape}')
    return array


def build_labels(chains, atom_name):
    names, residues, resnames, chain_ids, _ = build_atom_metadata(chains)
    return tuple((chain, index, '', resname, atom_name(resname, name))
                 for name, index, resname, chain in zip(names, residues, resnames, chain_ids))


def select_retry_tasks(tasks, retry_list):
    if retry_list is None:
        return tasks, None
    path = Path(retry_list).resolve()
    names = path.read_text().splitlines()
    if len(names) != len(set(names)) or set(names) - {name for _, name in tasks}:
        raise ValueError('Retry names must be unique members of the selected frames')
    return [task for task in tasks if task[1] in set(names)], dict(path=str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['coords-file', 'cg-backbone', 'cg-sidechain', 'sequence-file', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--backend', choices=['global-cg'], default='global-cg')
    parser.add_argument('--chain-lengths', default='')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--frame-spec', default='all')
    parser.add_argument('--max-local-sweeps', type=int, default=48)
    parser.add_argument('--global-cg-sweeps', type=int, default=24)
    parser.add_argument('--global-geometry-sweeps', type=int, default=4)
    parser.add_argument('--global-packing-passes', type=int, default=1)
    parser.add_argument('--global-bond-sweeps', type=int, default=16)
    parser.add_argument('--chunk-size', type=int, default=128)
    parser.add_argument('--filename-template', default='frame_BackMapNet_V3_{frame}.pdb')
    parser.add_argument('--include-unresolved-candidates', action='store_true', default=True)
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()
    from stereochemistry_python import run_python_array_correction
    result = run_python_array_correction(args.coords_file, args.cg_sidechain, args.sequence_file, args.output,
        chain_lengths=args.chain_lengths, jobs=args.jobs, frame_spec=args.frame_spec,
        repair_root=Path(__file__).resolve().parents[1] / 'python_repair_runtime',
        filename_template=args.filename_template, max_sweeps=args.max_local_sweeps,
        chunk_size=args.chunk_size, progress=not args.quiet, include_unresolved_candidates=True,
        profile='global-cg', cg_backbone=args.cg_backbone, cg_sweeps=args.global_cg_sweeps,
        geometry_sweeps=args.global_geometry_sweeps, packing_passes=args.global_packing_passes,
        bond_sweeps=args.global_bond_sweeps)
    print(json.dumps(result, indent=2))


# ------------------------------------------------------------------------
# Main program
# ------------------------------------------------------------------------
if __name__ == '__main__':
    main()
