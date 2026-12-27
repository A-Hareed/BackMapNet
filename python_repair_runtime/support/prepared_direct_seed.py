"""Prepared, vectorized execution of the existing CG-ring and ALA seed rules.

This module changes execution only. It uses the current mapping in
cg_ring_repair, the same monomer coordinates and ALA construction, and the
same optional three-decimal rounding as the existing pipeline. No reference,
previous-frame coordinates, energy model, or solver is used here. Geometry
acceptance remains the responsibility of the joint correction and its screen.
"""
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from cg_ring_repair import GROUPS, COUNTS, MASS
from pattern_repair import template, angle, length, f


class PreparedDirectSeed:
    """Read-only topology/template preparation; independent coordinates per call.

    Create one instance per label order and mapping configuration. The prepared
    object does not keep input or result coordinates, and can be used by
    independent frame streams. Reports are optional; disabling their detailed
    per-residue entries has no effect on coordinates.
    """
    def __init__(self, labels, mapping='cog', include_trp=False,
                 anchor_weight=0., physical_swap=True):
        if mapping not in {'cog', 'com'}:
            raise ValueError('mapping must be cog or com')
        self.labels = tuple(labels)
        self.mapping = mapping
        self.include_trp = bool(include_trp)
        self.anchor_weight = float(anchor_weight)
        self.physical_swap = bool(physical_swap)
        self.n_atoms = len(labels)
        residues = OrderedDict()
        for i, label in enumerate(labels):
            residues.setdefault(label[:3], (label[3], {}))[1][label[4]] = i
        rings = OrderedDict()
        self._ala = []
        self._ala_labels = []
        self._ring_order = []
        ptr = 0
        for key, (name, atoms) in residues.items():
            count = COUNTS.get(name, 1)
            if name == 'ALA':
                self._ala.append([atoms[n] for n in ('N', 'CA', 'C', 'CB')])
                self._ala_labels.append(f.residue_label(key))
            if name in GROUPS and (name != 'TRP' or include_trp):
                groups = [list(group) for group in GROUPS[name]]
                if physical_swap and name in {'PHE', 'TYR', 'HIS'}:
                    groups = [groups[0], groups[2], groups[1]]
                names = sum(groups, [])
                family = rings.get(name)
                if family is None:
                    t = template(name)
                    centers = []
                    for group in groups:
                        weights = (np.ones(len(group)) if mapping == 'cog'
                                   else np.array([MASS[n[0]] for n in group]))
                        centers.append(np.average(np.array([t[n] for n in group]), axis=0,
                                                  weights=weights))
                    centers = np.array(centers)
                    source = centers.copy()
                    weights = np.ones(len(centers))
                    if anchor_weight > 0:
                        source = np.vstack([source, t['CB']])
                        weights = np.r_[weights, anchor_weight]
                    weights = np.asarray(weights)/np.sum(weights)
                    a = np.sum(source*weights[:, None], axis=0)
                    family = dict(name=name, names=names, centers=centers,
                                  weights=weights, a=a, source_centered=source-a,
                                  atom_template=np.array([t[n] for n in names]),
                                  atoms=[], cb=[], beads=[], labels=[], order=[])
                    rings[name] = family
                family['atoms'].append([atoms[n] for n in names])
                family['cb'].append(atoms['CB'])
                family['beads'].append(np.arange(ptr, ptr+count))
                family['labels'].append(f.residue_label(key))
                family['order'].append(len(self._ring_order))
                self._ring_order.append((name, len(family['labels'])-1))
            ptr += count
        self.expected_sc = ptr
        self._rings = []
        for family in rings.values():
            for key in ('atoms', 'cb', 'beads', 'order'):
                family[key] = np.asarray(family[key], dtype=int)
            self._rings.append(family)
        self._ala = np.asarray(self._ala, dtype=int).reshape(-1, 4)
        self._ala_cos = np.cos([angle('ALA', 'N', 'CA', 'CB'),
                               angle('ALA', 'C', 'CA', 'CB')])
        t = template('ALA')
        self._ala_sign = np.sign(np.dot(t['CB']-t['CA'],
                                       np.cross(t['N']-t['CA'], t['C']-t['CA'])))
        self._ala_length = length('ALA', 'CA', 'CB')

    def _coordinates(self, xyz):
        xyz = np.asarray(xyz)
        if xyz.shape != (self.n_atoms, 3) or not np.isfinite(xyz).all():
            raise ValueError('Expected finite coordinates in the prepared atom order')
        if not np.issubdtype(xyz.dtype, np.floating):
            raise ValueError('Floating point coordinates are required')
        return xyz.copy()

    def repair_cg_rings(self, xyz, cg_sc, full_report=True):
        out = self._coordinates(xyz)
        cg = np.asarray(cg_sc).reshape(-1, 3)
        if cg.shape != (self.expected_sc, 3) or not np.isfinite(cg).all():
            raise ValueError('CG side-chain shape or coordinates do not match prepared labels')
        rows = [None]*len(self._ring_order) if full_report else []
        for family in self._rings:
            beads = cg[family['beads']]
            target = beads.copy()
            if self.anchor_weight > 0:
                target = np.concatenate([target, out[family['cb'], None, :]], axis=1)
            b = np.sum(target*family['weights'][None, :, None], axis=1)
            centered = (target-b[:, None, :])*family['weights'][None, :, None]
            covariance = family['source_centered'].T[None, :, :] @ centered
            u, _, vt = np.linalg.svd(covariance)
            determinant = np.linalg.det(u @ vt)
            diag = np.broadcast_to(np.eye(3), u.shape).copy()
            diag[:, -1, -1] = determinant
            rotation = u @ diag @ vt
            rebuilt = ((family['atom_template']-family['a'])[None, :, :] @ rotation
                       + b[:, None, :])
            if full_report:
                old = out[family['atoms']]
                fitted = ((family['centers']-family['a'])[None, :, :] @ rotation
                          + b[:, None, :])
                cg_rmsd = np.sqrt(np.mean(np.sum((fitted-beads)**2, axis=2), axis=1))
                movement = np.sqrt(np.mean(np.sum((rebuilt-old)**2, axis=2), axis=1))
                for i, order in enumerate(family['order']):
                    rows[order] = dict(residue=family['labels'][i], name=family['name'],
                                       cg_rmsd_A=float(cg_rmsd[i]), movement_A=float(movement[i]))
            out[family['atoms']] = rebuilt
        report = dict(reference_used=False, mapping=self.mapping,
                      anchor_weight=self.anchor_weight, physical_swap=self.physical_swap,
                      CG_atoms=len(cg),
                      mapping_is_framework_target_group_approximation=not self.physical_swap,
                      residues=rows)
        return out, report

    def repair_predicted_rings(self, xyz):
        """Closest proper rigid template fit to predicted atom positions only.

        No CG bead is accepted or read. Atom naming and the predicted ring pose
        determine the fit; only ideal internal ring geometry comes from CCP4.
        """
        out=self._coordinates(xyz)
        for family in self._rings:
            source=family['atom_template']
            source_center=source.mean(axis=0)
            target=out[family['atoms']]
            center=target.mean(axis=1)
            covariance=(source-source_center).T[None,:,:]@(target-center[:,None,:])
            u,_,vt=np.linalg.svd(covariance)
            signs=np.ones((len(u),3));signs[:,-1]=np.linalg.det(u@vt)
            rotation=(u*signs[:,None,:])@vt
            out[family['atoms']]=(source-source_center)[None,:,:]@rotation+center[:,None,:]
        return out

    def repair_ala(self, xyz, full_report=True):
        out = self._coordinates(xyz)
        indices = self._ala
        if len(indices):
            points = out[indices]
            u = points[:, 0]-points[:, 1]
            v = points[:, 2]-points[:, 1]
            u /= np.maximum(np.linalg.norm(u, axis=1), 1e-12)[:, None]
            v /= np.maximum(np.linalg.norm(v, axis=1), 1e-12)[:, None]
            g = np.einsum('ij,ij->i', u, v)
            denominator = 1.-g*g
            if np.any(denominator == 0):
                raise np.linalg.LinAlgError('Singular ALA heavy-neighbour basis')
            coefficients = np.column_stack(((self._ala_cos[0]-g*self._ala_cos[1])/denominator,
                                             (self._ala_cos[1]-g*self._ala_cos[0])/denominator))
            inplane = coefficients[:, :1]*u+coefficients[:, 1:]*v
            normal = np.cross(u, v)
            normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
            z = np.sqrt(np.maximum(0., 1.-np.einsum('ij,ij->i', inplane, inplane)))
            direction = inplane+self._ala_sign*z[:, None]*normal
            direction /= np.maximum(np.linalg.norm(direction, axis=1), 1e-12)[:, None]
            rebuilt = points[:, 1]+self._ala_length*direction
            movement = np.linalg.norm(rebuilt-points[:, 3], axis=1) if full_report else None
            out[indices[:, 3]] = rebuilt
            rows = ([dict(residue=label, type='ALA_CB', displacement_A=float(movement[i]))
                     for i, label in enumerate(self._ala_labels)] if full_report else [])
        else:
            rows = []
        return out, dict(variant='ala', reference_used=False, operations=rows)

    def correct(self, xyz, cg_sc, full_report=True, round_output=True):
        ring, ring_report = self.repair_cg_rings(xyz, cg_sc, full_report)
        seed, ala_report = self.repair_ala(ring, full_report)
        if round_output:
            seed = np.round(seed, 3)
        return seed, dict(ring_reconstruction=ring_report, alanine_reconstruction=ala_report,
                          reference_used=False, prepared_direct_seed=True)

    def correct_batch(self, xyz, cg_sc):
        """The same unrounded seed rules, with NumPy batching across frames.

        Inputs are read-only. The caller bounds memory by selecting a chunk.
        No frame uses another frame's coordinates or fitted rotation.
        """
        xyz = np.asarray(xyz)
        cg = np.asarray(cg_sc)
        if (xyz.ndim != 3 or xyz.shape[1:] != (self.n_atoms, 3)
                or cg.shape != (len(xyz), self.expected_sc, 3)
                or not np.issubdtype(xyz.dtype, np.floating)
                or not np.isfinite(xyz).all() or not np.isfinite(cg).all()):
            raise ValueError('Batch coordinates do not match the prepared atom/CG order')
        out = xyz.copy()
        for family in self._rings:
            target = cg[:, family['beads']].copy()
            if self.anchor_weight > 0:
                target = np.concatenate([target, out[:, family['cb'], None, :]], axis=2)
            b = np.sum(target*family['weights'][None, None, :, None], axis=2)
            centered = (target-b[:, :, None, :])*family['weights'][None, None, :, None]
            covariance = family['source_centered'].T @ centered
            u, _, vt = np.linalg.svd(covariance)
            diag = np.broadcast_to(np.eye(3), u.shape).copy()
            diag[..., -1, -1] = np.linalg.det(u @ vt)
            rotation = u @ diag @ vt
            out[:, family['atoms']] = ((family['atom_template']-family['a']) @ rotation
                                       + b[:, :, None, :])
        if len(self._ala):
            points = out[:, self._ala]
            u = points[..., 0, :]-points[..., 1, :]
            v = points[..., 2, :]-points[..., 1, :]
            u /= np.maximum(np.linalg.norm(u, axis=-1), 1e-12)[..., None]
            v /= np.maximum(np.linalg.norm(v, axis=-1), 1e-12)[..., None]
            g = np.sum(u*v, axis=-1)
            denominator = 1.-g*g
            if np.any(denominator == 0):
                raise np.linalg.LinAlgError('Singular ALA heavy-neighbour basis')
            a = (self._ala_cos[0]-g*self._ala_cos[1])/denominator
            b = (self._ala_cos[1]-g*self._ala_cos[0])/denominator
            inplane = a[..., None]*u+b[..., None]*v
            normal = np.cross(u, v)
            normal /= np.maximum(np.linalg.norm(normal, axis=-1), 1e-12)[..., None]
            z = np.sqrt(np.maximum(0., 1.-np.sum(inplane*inplane, axis=-1)))
            direction = inplane+self._ala_sign*z[..., None]*normal
            direction /= np.maximum(np.linalg.norm(direction, axis=-1), 1e-12)[..., None]
            out[:, self._ala[:, 3]] = points[..., 1, :]+self._ala_length*direction
        return out


@lru_cache(maxsize=4)
def get_prepared_seed(labels, mapping='cog', include_trp=False,
                      anchor_weight=0., physical_swap=True):
    """Small explicit cache keyed by exact atom labels and mapping options."""
    return PreparedDirectSeed(labels, mapping, include_trp, anchor_weight, physical_swap)
