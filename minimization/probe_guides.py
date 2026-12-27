"""Native Probe2 overlap guards using hydrogen frames on physical heavy atoms.

No particles, masses, positions, or restraints are changed by this module. Each
contact is one six-particle CustomCompoundBondForce bond. Original heavy indices
refer to heavy ATOM/HETATM *line order*, as recorded by capture_contacts.py after
correcting Reduce2's symmetric atom renaming.
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import argparse
import json
import math

import numpy as np
import openmm as mm
from openmm import unit


def _load_json(value):
    if isinstance(value, (str, Path)):
        return json.loads(Path(value).read_text())
    return value


def _positions_nm(value):
    if hasattr(value, 'value_in_unit'):
        value = value.value_in_unit(unit.nanometer)
    result = np.asarray(value, dtype=float)
    if result.ndim != 2 or result.shape[1] != 3 or not np.isfinite(result).all():
        raise ValueError('heavy_positions_nm must be a finite (N, 3) array.')
    return result


def _expression():
    expressions = ['0.5*probeGuideK*max(0,target-d)^2',
                   'd=sqrt((ax-bx)^2+(ay-by)^2+(az-bz)^2)']
    for prefix, p, q, r in [('a', 1, 2, 3), ('b', 4, 5, 6)]:
        for axis, j, k in [('x', 'y', 'z'), ('y', 'z', 'x'), ('z', 'x', 'y')]:
            expressions.append(
                f'{prefix}{axis}={axis}{p}+{prefix}1*({axis}{q}-{axis}{p})'
                f'+{prefix}2*({axis}{r}-{axis}{p})'
                f'+{prefix}3*(({j}{q}-{j}{p})*({k}{r}-{k}{p})'
                f'-({k}{q}-{k}{p})*({j}{r}-{j}{p}))')
    return ';'.join(expressions)


def _new_force(k):
    force = mm.CustomCompoundBondForce(6, _expression())
    force.setName('Probe2 riding hydrogen overlap guide')
    force.addGlobalParameter('probeGuideK', float(k))
    for name in ('a1', 'a2', 'a3', 'b1', 'b2', 'b3', 'target'):
        force.addPerBondParameter(name)
    return force


def build_probe_guide_force(atoms_path, contacts_path, heavy_positions_nm,
                            heavy_indices, k=2e6, margin_angstrom=0.25,
                            heavy_adjacency=None):
    """Return ``(OpenMM force, JSON-serializable metadata)``.

    ``atoms_path`` and ``contacts_path`` accept paths or their decoded JSON lists.
    ``heavy_indices[i]`` is the physical force-field particle corresponding to
    original heavy PDB line ``i``. ``heavy_positions_nm`` has that same original
    heavy ordering. A quantity in nm is also accepted. Native captured positions
    define the static frame coefficients; the supplied positions are checked and
    reported, and may describe a different starting pose. Optional adjacency is
    a mapping/list from original heavy indices to original heavy neighbors.

    An H coordinate is reconstructed as P+a*(Q-P)+b*(R-P)+c*cross(Q-P,R-P).
    The third coefficient consequently has units nm^-1. For a heavy endpoint,
    a=b=c=0 and P=Q=R is its physical particle. Contact targets are native Probe
    radius sums minus ``margin_angstrom``. ``k`` is in kJ mol^-1 nm^-2.
    """
    atoms = _load_json(atoms_path)
    contacts = _load_json(contacts_path)
    positions = _positions_nm(heavy_positions_nm)
    indices_raw = np.asarray(heavy_indices)
    if indices_raw.shape != (len(positions),):
        raise ValueError('heavy_indices must contain one physical particle per original heavy atom.')
    indices = indices_raw.astype(np.int64)
    if not np.array_equal(indices_raw, indices) or np.any(indices < 0) or len(set(indices)) != len(indices):
        raise ValueError('heavy_indices must contain distinct, nonnegative integer particle indices.')
    if not math.isfinite(float(k)) or k <= 0:
        raise ValueError('k must be finite and positive.')
    if not math.isfinite(float(margin_angstrom)) or margin_angstrom < 0:
        raise ValueError('margin_angstrom must be finite and nonnegative.')
    native = {int(a['index']): a for a in atoms}
    if len(native) != len(atoms):
        raise ValueError('Native atom indices are not unique.')
    source_to_native = {}
    native_heavy_positions = np.full_like(positions, np.nan)
    for atom in atoms:
        if atom['element'].strip().upper() in ('H', 'D'):
            continue
        source = atom.get('source_index')
        if source is None or not 0 <= int(source) < len(positions):
            raise ValueError(f"Native heavy atom {atom['label']} has no valid original source index.")
        source = int(source)
        if source in source_to_native:
            raise ValueError(f'Duplicate original source index {source}.')
        source_to_native[source] = int(atom['index'])
        native_heavy_positions[source] = np.asarray(atom['xyz'], dtype=float) / 10.
    if len(source_to_native) != len(positions) or not np.isfinite(native_heavy_positions).all():
        raise ValueError('Native capture must map every original heavy atom exactly once.')
    adjacency = {i: set() for i in range(len(positions))}
    if heavy_adjacency is None:
        for source, native_index in source_to_native.items():
            for bonded in native[native_index]['bonded']:
                neighbor = native[int(bonded)]
                if neighbor['element'].strip().upper() not in ('H', 'D'):
                    target = int(neighbor['source_index'])
                    adjacency[source].add(target)
                    adjacency[target].add(source)
    else:
        items = heavy_adjacency.items() if hasattr(heavy_adjacency, 'items') else enumerate(heavy_adjacency)
        for source, neighbors in items:
            source = int(source)
            if source not in adjacency:
                raise ValueError(f'Invalid adjacency index {source}.')
            for target in neighbors:
                target = int(target)
                if target not in adjacency or source == target:
                    raise ValueError(f'Invalid adjacency edge {(source, target)}.')
                adjacency[source].add(target)
                adjacency[target].add(source)

    frames = {}
    def frame(native_index):
        native_index = int(native_index)
        if native_index in frames:
            return frames[native_index]
        atom = native[native_index]
        is_hydrogen = atom['element'].strip().upper() in ('H', 'D')
        parent = int(atom['parent_source_index'] if is_hydrogen else atom['source_index'])
        if not is_hydrogen:
            anchor_sources = [parent, parent, parent]
            coefficients = np.zeros(3)
            sine = None
        else:
            parent_atom = native[int(atom['parent_index'])]
            if parent_atom['element'].strip().upper() in ('H', 'D') or int(parent_atom['source_index']) != parent:
                raise ValueError(f"Inconsistent heavy parent mapping for {atom['label']}.")
            # Prefer two immediate heavy neighbors. A terminal heavy atom gets
            # its second frame direction from a neighbor of its heavy neighbor.
            direct = sorted(adjacency[parent])
            candidates = list(combinations(direct, 2))
            second_shell = set().union(*(adjacency[q] for q in direct)) if direct else set()
            secondary = [(q, r) for q in direct for r in sorted(second_shell)
                         if r != parent and r != q]
            chosen = None
            for choices in (candidates, secondary):
                best = None
                for q, r in choices:
                    u = native_heavy_positions[q] - native_heavy_positions[parent]
                    v = native_heavy_positions[r] - native_heavy_positions[parent]
                    lengths = np.linalg.norm(u) * np.linalg.norm(v)
                    current_sine = float(np.linalg.norm(np.cross(u, v)) / lengths) if lengths else 0.
                    candidate = (current_sine, -q, -r, q, r)
                    if best is None or candidate > best:
                        best = candidate
                if best is not None and best[0] > 1e-5:
                    sine, _, _, q, r = best
                    chosen = (q, r)
                    break
            if chosen is None:
                raise ValueError(f"No noncollinear local heavy frame for {atom['label']} (parent {parent}).")
            q, r = chosen
            u = native_heavy_positions[q] - native_heavy_positions[parent]
            v = native_heavy_positions[r] - native_heavy_positions[parent]
            coefficients = np.linalg.solve(np.column_stack((u, v, np.cross(u, v))),
                np.asarray(atom['xyz'], dtype=float) / 10. - native_heavy_positions[parent])
            anchor_sources = [parent, q, r]
        p, q, r = native_heavy_positions[anchor_sources]
        reconstructed = p + coefficients[0]*(q-p) + coefficients[1]*(r-p) + coefficients[2]*np.cross(q-p, r-p)
        error = float(np.linalg.norm(reconstructed - np.asarray(atom['xyz'], dtype=float) / 10.))
        result = dict(native_index=native_index, label=atom['label'], hydrogen=is_hydrogen,
            original_heavy_anchor_indices=anchor_sources,
            physical_particle_indices=[int(indices[i]) for i in anchor_sources],
            coefficients=coefficients.tolist(), native_reconstruction_error_nm=error,
            frame_sine=sine)
        frames[native_index] = result
        return result

    force = _new_force(k)
    pair_metadata = []
    pair_types = Counter()
    seen = set()
    for contact in contacts:
        # contacts.json has already removed every pair recognized as a Probe H
        # bond. Reject an explicit H-bond entry if other callers provide one.
        if contact.get('type') == 'hb':
            continue
        ia, ib = int(contact['a']), int(contact['b'])
        key = tuple(sorted((ia, ib)))
        if ia == ib or key in seen:
            raise ValueError(f'Duplicate or identical native contact endpoints {key}.')
        seen.add(key)
        fa, fb = frame(ia), frame(ib)
        target = (float(contact['radius_sum']) - float(margin_angstrom)) / 10.
        if not math.isfinite(target) or target <= 0:
            raise ValueError(f'Invalid contact target for {key}.')
        particles = fa['physical_particle_indices'] + fb['physical_particle_indices']
        parameters = fa['coefficients'] + fb['coefficients'] + [target]
        bond = force.addBond(particles, parameters)
        contact_type = ''.join(sorted('H' if f['hydrogen'] else 'X' for f in (fa, fb)))
        pair_types[contact_type] += 1
        pair_metadata.append(dict(bond_index=int(bond), native_atom_indices=[ia, ib],
            original_heavy_anchor_indices=fa['original_heavy_anchor_indices']+fb['original_heavy_anchor_indices'],
            physical_particle_indices=particles, target_nm=target, type=contact_type,
            native_distance_nm=float(contact['distance'])/10. if 'distance' in contact else None,
            native_probe_gap_angstrom=contact.get('probe_overlap')))
    frame_list = [frames[i] for i in sorted(frames)]
    h_frames = [f for f in frame_list if f['hydrogen']]
    metadata = dict(native_atom_count=len(atoms), original_heavy_count=len(positions),
        native_hydrogen_count=sum(a['element'].strip().upper() in ('H', 'D') for a in atoms),
        mapped_contacts=len(pair_metadata), pair_types=dict(pair_types),
        hydrogen_frames=len(h_frames), heavy_direct_endpoints=len(frame_list)-len(h_frames),
        maximum_native_frame_reconstruction_error_nm=max((f['native_reconstruction_error_nm'] for f in frame_list), default=0.),
        minimum_hydrogen_frame_sine=min((f['frame_sine'] for f in h_frames), default=None),
        maximum_supplied_heavy_deviation_from_capture_nm=float(np.linalg.norm(positions-native_heavy_positions, axis=1).max()),
        k_kJ_mol_nm2=float(k), margin_angstrom=float(margin_angstrom),
        original_index_order='heavy ATOM/HETATM source PDB line order',
        reference_used=False, positions_or_masses_changed=False, frames=frame_list, pairs=pair_metadata)
    return force, metadata


def finite_difference_check(force, metadata, heavy_positions_nm, heavy_indices,
                            step_nm=1e-6):
    """Check one H-heavy and one H-H bond in independent tiny Reference contexts.

    Returns energy/force error metrics; raises if an available contact fails.
    This does not create or change any context belonging to the caller.
    """
    positions = _positions_nm(heavy_positions_nm)
    particle_positions = {int(p): xyz for p, xyz in zip(heavy_indices, positions)}
    results = []
    for wanted in ('HX', 'HH'):
        matching = [p for p in metadata['pairs'] if p['type'] == wanted]
        if not matching:
            continue
        # Choose an active overlap when one is available, maximizing test signal.
        pair = min(matching, key=lambda p: p['native_probe_gap_angstrom']
                   if p['native_probe_gap_angstrom'] is not None else 0.)
        particles, parameters = force.getBondParameters(pair['bond_index'])
        particles = list(map(int, particles))
        unique = sorted(set(particles))
        remap = {old: new for new, old in enumerate(unique)}
        xyz = np.array([particle_positions[p] for p in unique])
        xyz -= xyz.mean(axis=0)
        tiny_force = _new_force(force.getGlobalParameterDefaultValue(0))
        tiny_force.addBond([remap[p] for p in particles], list(parameters))
        system = mm.System()
        for _ in unique:
            system.addParticle(12.)
        system.addForce(tiny_force)
        integrator = mm.VerletIntegrator(.001)
        context = mm.Context(system, integrator, mm.Platform.getPlatformByName('Reference'))
        try:
            context.setPositions(xyz)
            state = context.getState(getEnergy=True, getForces=True)
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            analytic = np.asarray(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer))
            numerical = np.zeros_like(xyz)
            for i in range(len(unique)):
                for axis in range(3):
                    displaced = xyz.copy()
                    displaced[i, axis] += step_nm
                    context.setPositions(displaced)
                    ep = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                    displaced[i, axis] -= 2*step_nm
                    context.setPositions(displaced)
                    em = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                    numerical[i, axis] = -(ep-em)/(2*step_nm)
            error = float(np.max(np.abs(analytic-numerical)))
            scale = max(1., float(np.max(np.abs(analytic))))
            if not np.isfinite(analytic).all() or error > 1e-3 + 1e-6*scale:
                raise AssertionError(f'{wanted} guide finite-difference error {error}, force scale {scale}.')
            results.append(dict(type=wanted, bond_index=pair['bond_index'],
                unique_particles=len(unique), energy_kJ_mol=float(energy),
                maximum_force_error_kJ_mol_nm=error, maximum_relative_force_error=error/scale,
                net_force_norm_kJ_mol_nm=float(np.linalg.norm(analytic.sum(axis=0)))))
        finally:
            del context, integrator
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    args = parser.parse_args()
    xyz = []
    for line in (args.capture/'normalised.heavy.pdb').read_text().splitlines():
        if line.startswith(('ATOM  ', 'HETATM')):
            xyz.append([float(line[30:38])/10., float(line[38:46])/10., float(line[46:54])/10.])
    indices = np.arange(len(xyz))
    guard, report = build_probe_guide_force(args.capture/'atoms.json', args.capture/'contacts.json', xyz, indices)
    report.pop('pairs')
    report.pop('frames')
    print(json.dumps(report, indent=2))
    # Regenerate metadata only to keep the printed summary compact.
    _, full = build_probe_guide_force(args.capture/'atoms.json', args.capture/'contacts.json', xyz, indices)
    print(json.dumps(finite_difference_check(guard, full, xyz, indices), indent=2))
