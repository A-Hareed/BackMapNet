"""Relocatable CCTBX imports and atom mappings for contact preparation."""
from pathlib import Path
import importlib.metadata
import os

ROOT = Path(__file__).resolve().parents[1]
os.environ['MMTBX_CCP4_MONOMER_LIB'] = str(ROOT / 'validation_data/mon_lib')
import libtbx.load_env
libtbx.env.add_repository(str(ROOT / 'validation_data/molprobity_reference'))
from libtbx.utils import null_out
from iotbx import pdb
from mmtbx.model import manager
from mmtbx.validation.ramalyze import ramalyze
from mmtbx.validation.rotalyze import rotalyze
from mmtbx.validation.cbetadev import cbetadev
from mmtbx.validation.omegalyze import omegalyze
from mmtbx.validation.restraints import chiralities
from mmtbx.validation.mp_validate_bonds import mp_validate_bonds
from mmtbx.validation.utils import molprobity_score


def heavy_atoms(source):
    lines, identities = [], []
    for line in Path(source).read_text().splitlines(keepends=True):
        if line.startswith(('ATOM  ', 'HETATM')):
            element, name = line[76:78].strip().upper(), line[12:16].strip()
            if element in {'H', 'D'} or not element and name.lstrip('0123456789').startswith(('H', 'D')):
                continue
            name = 'CD1' if line[17:20].strip() == 'ILE' and name == 'CD' else {'OC1': 'O', 'OC2': 'OXT'}.get(name, name)
            line = line[:12] + (f' {name:<3}' if len(name) <= 3 else name) + line[16:]
            identities.append((line[21:22], int(line[22:26]), line[26:27], line[17:20].strip(), name))
        lines.append(line)
    return lines, identities


def summary(obj):
    import json
    return next(iter(json.loads(obj.as_JSON())['summary_results'].values()))


def geometry_summary(obj):
    return dict(num_outliers=sum(obj.n_outliers_by_model.values()),
                num_total=sum(obj.n_total_by_model.values()),
                num_outliers_too_small=sum(obj.n_outliers_small_by_model.values()),
                num_outliers_too_large=sum(obj.n_outliers_large_by_model.values()))


def atom_key(atom):
    group, atom_group = atom.parent().parent(), atom.parent()
    return (group.parent().id, group.resseq_as_int(), group.icode,
            atom_group.resname, atom.name, atom_group.altloc)


def raw_label(atom):
    chain, resid, icode, resname, name, alt = atom_key(atom)
    return '{:>2s}{:>4s}{}{} {}{:1s}'.format(chain, str(resid), icode or ' ', resname.strip(), name, alt)


def physical_key(atom):
    return atom_key(atom)[:4] + (tuple(round(x, 3) for x in atom.xyz),)
