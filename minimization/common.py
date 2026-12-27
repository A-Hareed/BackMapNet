"""Shared paths, atom identity and atomic JSON output for the deployment."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python_repair_runtime/geometric_stereochemical_correction'))
import stereo_fix as f


def key(atom):
    residue = atom.residue
    return (residue.chain.id, int(residue.id), residue.insertionCode.strip(),
            residue.name, f.atom_name(residue.name, atom.name))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
