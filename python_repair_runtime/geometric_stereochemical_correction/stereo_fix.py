#!/usr/bin/env python3
"""Local distance-geometry stereochemistry correction. No molecular energy model.

Runtime dependencies: NumPy and SciPy only. Standard residue connectivity and
chiral identities are bundled in residue_geometry.json. Coordinates are fitted
to geometric constraints, not a molecular potential; there is no OpenMM call.
Output contains heavy atoms only: regenerate hydrogens before later refinement.
"""
from __future__ import annotations

import os
# Each frame worker uses one numerical thread to avoid process oversubscription.
for _variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_variable]='1'

import argparse
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import time

import numpy as np
def _lazy_scientific(module, name):
    """Load solver dependencies only when a solver/packing routine uses them.

    Native local inference needs NumPy and the topology definitions alone.
    Resolve and cache the original SciPy callable on its first actual use.
    """
    def call(*args, **kwargs):
        from importlib import import_module
        function=getattr(import_module(module),name)
        globals()[name]=function
        return function(*args, **kwargs)
    return call

solveh_banded=_lazy_scientific('scipy.linalg','solveh_banded')
least_squares=_lazy_scientific('scipy.optimize','least_squares')
csr_array=_lazy_scientific('scipy.sparse','csr_array')
diags_array=_lazy_scientific('scipy.sparse','diags_array')
vstack=_lazy_scientific('scipy.sparse','vstack')
spsolve=_lazy_scientific('scipy.sparse.linalg','spsolve')
cKDTree=_lazy_scientific('scipy.spatial','cKDTree')

HERE=Path(__file__).resolve().parent
BACKBONE={'N','CA','C','O','OXT'}


@lru_cache(maxsize=1)
def residue_dictionary():
    return json.loads((HERE/'residue_geometry.json').read_text())['residues']

@lru_cache(maxsize=1)
def link_dictionary():
    return json.loads((HERE/'residue_geometry.json').read_text())['peptide_link_angles']


def atom_name(residue,name):
    return 'CD1' if residue=='ILE' and name=='CD' else {'OC1':'O','OC2':'OXT'}.get(name,name)


def residue_label(key):
    return f'{key[0]}:{key[1]}{key[2]}'


@dataclass
class Model:
    labels: tuple
    xyz: np.ndarray
    lines: list
    atom_lines: list
    input_hydrogens: int
    input_sha256: str
    explicit_disulfides: tuple


def read_pdb(path):
    dictionary=residue_dictionary()
    labels=[];xyz=[];lines=[];atom_lines=[];seen=set();models=0;hydrogens=0;ssbonds=[]
    content=Path(path).read_bytes()
    for line in content.decode('utf-8').splitlines(keepends=True):
        record=line[:6].strip()
        if record=='SSBOND':ssbonds.append(((line[15],int(line[17:21]),line[21].strip()),(line[29],int(line[31:35]),line[35].strip())))
        if record=='MODEL':
            models+=1
            if models>1:raise ValueError('Supply one MODEL per PDB; split trajectory frames first.')
        if record in {'HETATM','ANISOU','CONECT'}:
            raise ValueError(f'Unsupported {record}; supply a complete standard protein-only PDB.')
        if record!='ATOM':
            lines.append(line)
            continue
        name=line[12:16].strip();element=line[76:78].strip().upper()
        if element in ('H','D') or not element and name.lstrip('0123456789').startswith(('H','D')):
            hydrogens+=1
            continue
        residue=line[17:20].strip()
        if residue not in dictionary:raise ValueError(f'Unsupported residue {residue}.')
        if line[16:17].strip():raise ValueError('Resolve alternate conformers before correction.')
        name=atom_name(residue,name)
        label=(line[21:22],int(line[22:26]),line[26:27].strip(),residue,name)
        identity=(label[:3],name)
        if identity in seen:raise ValueError(f'Duplicate heavy atom {identity}.')
        seen.add(identity)
        position=[float(line[start:start+8]) for start in (30,38,46)]
        if not np.isfinite(position).all():raise ValueError('Coordinates must be finite.')
        field=f' {name:<3}' if len(name)<=3 else name
        line=line[:12]+field+line[16:]
        atom_lines.append(len(lines));lines.append(line)
        labels.append(label);xyz.append(position)
    if not xyz:raise ValueError('No protein heavy atoms found.')
    return Model(tuple(labels),np.asarray(xyz,dtype=float),lines,atom_lines,hydrogens,hashlib.sha256(content).hexdigest(),tuple(ssbonds))


@dataclass
class Topology:
    bonds: np.ndarray
    angle_pairs: np.ndarray
    angle_triples: np.ndarray
    ideal_angles: np.ndarray
    centres: np.ndarray
    signs: np.ndarray
    pseudo: np.ndarray
    centre_labels: tuple
    peptides: np.ndarray
    peptide_labels: tuple
    peptide_pro: np.ndarray
    adjacency: tuple
    local_groups: tuple
    group_edges: tuple
    exclusion_codes: np.ndarray


@lru_cache(maxsize=8)
def make_topology(labels,disulfides=()):
    dictionary=residue_dictionary()
    residues=OrderedDict();chains=OrderedDict()
    for index,label in enumerate(labels):
        key=label[:3];name=label[3]
        if key not in residues:
            residues[key]=(name,{})
            chains.setdefault(key[0],[]).append(key)
        if residues[key][0]!=name:raise ValueError('Conflicting residue names at one residue ID.')
        residues[key][1][label[4]]=index
    bonds=set();centres=[];signs=[];pseudo=[];centre_labels=[];angle_lookup={}
    for key,(name,atoms) in residues.items():
        definition=dictionary[name]
        required=set(definition['atoms'])-{'OXT'}
        if required-atoms.keys():raise ValueError(f'{residue_label(key)} missing heavy atoms: {sorted(required-atoms.keys())}')
        if atoms.keys()-set(definition['atoms']):raise ValueError(f'{residue_label(key)} unknown heavy atom names.')
        for a,b in definition['bonds']:
            if a in atoms and b in atoms:bonds.add(tuple(sorted((atoms[a],atoms[b]))))
        for row in definition['angles']:
            if all(n in atoms for n in row['atoms']):
                a,b,c=[atoms[n] for n in row['atoms']]
                angle_lookup[(min(a,c),b,max(a,c))]=row['degrees']
        for centre in definition['centres']:
            centres.append([atoms[n] for n in centre['atoms']])
            signs.append(-1. if centre['sign']=='negative' else 1.)
            pseudo.append(centre['sign']=='both')
            centre_labels.append((residue_label(key),name,centre['atoms'][0]))
    peptides=[];peptide_labels=[];peptide_pro=[];group_edges=[]
    group_ids={key:index for index,key in enumerate(residues)}
    for seq in chains.values():
        for key0,key1 in zip(seq,seq[1:]):
            group_edges.append((group_ids[key0],group_ids[key1]))
            a,b=residues[key0][1],residues[key1][1]
            bonds.add(tuple(sorted((a['C'],b['N']))))
            peptides.append([a['CA'],a['C'],b['N'],b['CA']])
            peptide_labels.append((residue_label(key0),residue_label(key1)))
            peptide_pro.append(residues[key1][0]=='PRO')
            link='PTRANS' if residues[key1][0]=='PRO' else 'TRANS'
            maps={1:a,2:b}
            for row in link_dictionary()[link]:
                if all(n in maps[component] for component,n in row['atoms']):
                    ia,ib,ic=[maps[component][n] for component,n in row['atoms']]
                    angle_lookup[(min(ia,ic),ib,max(ia,ic))]=row['degrees']
    adjacency=[set() for _ in labels]
    bonds.update(disulfides)
    for a,b in bonds:adjacency[a].add(b);adjacency[b].add(a)
    angle_triples=np.array([(a,b,c) for b,neighbours in enumerate(adjacency) for a,c in combinations(sorted(neighbours),2)],int).reshape(-1,3)
    ideal_angles=np.array([angle_lookup.get((a,b,c),np.nan) for a,b,c in angle_triples])
    return Topology(np.array(sorted(bonds),int).reshape(-1,2),angle_triples[:,[0,2]],angle_triples,ideal_angles,
                    np.array(centres,int).reshape(-1,4),np.array(signs),np.array(pseudo,bool),tuple(centre_labels),
                    np.array(peptides,int).reshape(-1,4),tuple(peptide_labels),np.array(peptide_pro,bool),
                    tuple(tuple(sorted(n)) for n in adjacency),
                    tuple(tuple(index for atom,index in atoms.items() if atom in BACKBONE|{'CB'} or name=='PRO' and atom in {'CG','CD'}) for name,atoms in residues.values()),
                    tuple(group_edges),
                    np.unique(np.sort(np.vstack((np.array(sorted(bonds),int).reshape(-1,2),angle_triples[:,[0,2]])),axis=1)@np.array([len(labels),1])))

def disulfide_pairs(model):
    sulfur={label[:3]:index for index,label in enumerate(model.labels) if label[3]=='CYS' and label[4]=='SG'}
    pairs=set()
    for key0,key1 in model.explicit_disulfides:
        if key0 not in sulfur or key1 not in sulfur:raise ValueError('SSBOND refers to missing CYS SG atoms.')
        a,b=sulfur[key0],sulfur[key1]
        if not 1.6<=np.linalg.norm(model.xyz[a]-model.xyz[b])<=2.5:raise ValueError('SSBOND coordinates are broken or improperly imaged.')
        pairs.add(tuple(sorted((a,b))))
    for a,b in combinations(sulfur.values(),2):
        if 1.6<=np.linalg.norm(model.xyz[a]-model.xyz[b])<=2.3:pairs.add(tuple(sorted((a,b))))
    partners={}
    for a,b in pairs:
        if a in partners or b in partners:raise ValueError('Ambiguous disulfide partners.')
        partners[a]=b;partners[b]=a
    return tuple(sorted(pairs))


def signed_volumes(xyz,centres):
    p=xyz[centres]
    a,b,c=p[:,1]-p[:,0],p[:,2]-p[:,0],p[:,3]-p[:,0]
    return np.einsum('ij,ij->i',a,np.cross(b,c))


def peptide_omegas(xyz,peptides):
    p=xyz[peptides]
    axis=p[:,2]-p[:,1]
    lengths=np.linalg.norm(axis,axis=1)
    if np.any(lengths<1e-8):raise ValueError('Degenerate C-N peptide geometry.')
    axis/=lengths[:,None]
    left=p[:,0]-p[:,1];right=p[:,3]-p[:,2]
    left-=np.einsum('ij,ij->i',left,axis)[:,None]*axis
    right-=np.einsum('ij,ij->i',right,axis)[:,None]*axis
    if np.any(np.linalg.norm(left,axis=1)<1e-8) or np.any(np.linalg.norm(right,axis=1)<1e-8):
        raise ValueError('Collinear peptide atoms cannot define omega.')
    return np.degrees(np.arctan2(np.einsum('ij,ij->i',np.cross(axis,left),right),np.einsum('ij,ij->i',left,right)))


def inspect(xyz,topology,plane_threshold=.25):
    volumes=signed_volumes(xyz,topology.centres)
    wrong=(topology.signs*volumes<=plane_threshold)&~topology.pseudo
    omegas=peptide_omegas(xyz,topology.peptides)
    twists=(np.abs(omegas)>30)&(np.abs(omegas)<150)
    return volumes,wrong,omegas,twists


def peptide_end_distances(xyz,peptides,target_degrees,angles_C=None,angles_N=None):
    p=xyz[peptides];axis=p[:,2]-p[:,1]
    length=np.linalg.norm(axis,axis=1);axis/=length[:,None]
    left=p[:,0]-p[:,1];right=p[:,3]-p[:,2]
    u=np.einsum('ij,ij->i',left,axis);v=np.einsum('ij,ij->i',right,axis)
    if angles_C is not None:
        u=np.linalg.norm(left,axis=1)*np.cos(np.radians(angles_C))
        v=-np.linalg.norm(right,axis=1)*np.cos(np.radians(angles_N))
    a2=np.sum(left**2,axis=1)-u*u;b2=np.sum(right**2,axis=1)-v*v
    return np.sqrt(np.maximum(0.,(length+v-u)**2+a2+b2-2*np.sqrt(np.maximum(0.,a2*b2))*np.cos(np.radians(target_degrees))))


@dataclass
class Settings:
    solver: str='fast'
    fast_evaluations: int=12
    radius_A: float=5.
    position_sigma_A: float=.25
    bond_sigma_A: float=.003
    angle_pair_sigma_A: float=.005
    volume_sigma_A3: float=.1
    peptide_sigma_A: float=.02
    plane_sigma_A3: float=.08
    orientation_sigma: float=.02
    max_evaluations: int=80
    max_ca_rmsd_A: float=.50
    max_heavy_rmsd_A: float=.50
    max_sidechain_rmsd_A: float=.50
    max_ca_displacement_A: float=1.50
    max_bond_change_A: float=.03
    max_angle_change_deg: float=3.
    angle_reference: str='ideal'
    ideal_fraction: float=.5
    ca_weight: float=2.

    def __post_init__(self):
        if self.solver not in {'fast','reference'}:raise ValueError('solver must be fast or reference.')
        if not isinstance(self.fast_evaluations,int) or self.fast_evaluations<1:raise ValueError('fast_evaluations must be a positive integer.')
        for name in ('position_sigma_A','bond_sigma_A','angle_pair_sigma_A','volume_sigma_A3','peptide_sigma_A','plane_sigma_A3','orientation_sigma','ca_weight'):
            value=getattr(self,name)
            if not np.isfinite(value) or value<=0:raise ValueError(f'{name} must be finite and positive.')
        for name in ('radius_A','max_ca_rmsd_A','max_heavy_rmsd_A','max_sidechain_rmsd_A','max_ca_displacement_A','max_bond_change_A','max_angle_change_deg'):
            value=getattr(self,name)
            if not np.isfinite(value) or value<0:raise ValueError(f'{name} must be finite and nonnegative.')
        if self.angle_reference not in {'input','ideal'}:raise ValueError('Unknown angle reference.')
        if not np.isfinite(self.ideal_fraction) or not 0<=self.ideal_fraction<=1:raise ValueError('ideal_fraction must be between 0 and 1.')
        if self.max_evaluations<1:raise ValueError('max_evaluations must be positive.')


class GeometryProjection:
    """Sparse geometric residuals/Jacobian in angstroms. No potential energy."""
    def __init__(self,original,topology,settings,volumes,wrong,omegas,twists,mobile_atoms=None):
        self.original=original;self.topology=topology;self.settings=settings
        if mobile_atoms is None:
            seeds=set(topology.centres[wrong].ravel())|set(topology.peptides[twists].ravel())
            distances=cKDTree(original).query_ball_point(original[sorted(seeds)],settings.radius_A)
            mobile=set(i for neighbours in distances for i in neighbours)
            connected=set(seeds)
            for _ in range(2):connected.update(i for atom in list(connected) for i in topology.adjacency[atom])
            mobile|=connected
            # Complete boundary backbone groups and one neighbouring residue.
            groups={i for i,group in enumerate(topology.local_groups) if mobile.intersection(group)}
            padding=set(groups)
            for a,b in topology.group_edges:
                if a in groups:padding.add(b)
                if b in groups:padding.add(a)
            for group in padding:mobile.update(topology.local_groups[group])
        else:
            mobile=set(int(i) for i in mobile_atoms)
            if not mobile or min(mobile)<0 or max(mobile)>=len(original):raise ValueError('Invalid mobile atom indices.')
        self.mobile=np.array(sorted(mobile),int)
        self.variable=np.full(len(original),-1,int);self.variable[self.mobile]=np.arange(len(self.mobile))
        pairs=np.vstack((topology.bonds,topology.angle_pairs,topology.peptides[:,[0,3]]))
        targets=np.linalg.norm(original[pairs[:,0]]-original[pairs[:,1]],axis=1)
        angles_C=angles_N=None
        if settings.angle_reference=='ideal':
            triples=topology.angle_triples
            before_angles=angle_values(original,topology)
            angles=before_angles+settings.ideal_fraction*(np.where(np.isfinite(topology.ideal_angles),topology.ideal_angles,before_angles)-before_angles)
            left=np.linalg.norm(original[triples[:,0]]-original[triples[:,1]],axis=1)
            right=np.linalg.norm(original[triples[:,2]]-original[triples[:,1]],axis=1)
            targets[len(topology.bonds):len(topology.bonds)+len(triples)]=np.sqrt(np.maximum(0,left**2+right**2-2*left*right*np.cos(np.radians(angles))))
            angle_map={(min(a,c),b,max(a,c)):value for (a,b,c),value in zip(triples,angles)}
            angles_C=np.array([angle_map[(min(a,c),b,max(a,c))] for a,b,c,_ in topology.peptides])
            angles_N=np.array([angle_map[(min(b,d),c,max(b,d))] for _,b,c,d in topology.peptides])
        desired=np.where(np.abs(omegas)<=30,np.minimum(np.abs(omegas),20),np.maximum(np.abs(omegas),160))
        desired[twists]=np.where(topology.peptide_pro[twists]&(np.abs(omegas[twists])<90),0.,180.)
        if len(omegas):targets[-len(omegas):]=peptide_end_distances(original,topology.peptides,desired,angles_C,angles_N)
        sigmas=np.r_[np.full(len(topology.bonds),settings.bond_sigma_A),np.full(len(topology.angle_pairs),settings.angle_pair_sigma_A),np.full(len(omegas),settings.peptide_sigma_A)]
        active=np.any(self.variable[pairs]>=0,axis=1)
        self.pairs=pairs[active];self.targets=targets[active];self.pair_sigmas=sigmas[active]
        active=np.any(self.variable[topology.centres]>=0,axis=1)
        self.centres=topology.centres[active]
        targets=np.where(topology.pseudo,volumes,topology.signs*np.maximum(np.abs(volumes),2.0))
        if settings.angle_reference=='ideal':targets=np.where(topology.pseudo,volumes,topology.signs*((1-settings.ideal_fraction)*np.maximum(np.abs(volumes),2.0)+settings.ideal_fraction*2.5))
        self.volume_targets=targets[active]
        plane_active=np.any(self.variable[topology.peptides]>=0,axis=1)
        planes=topology.peptides[plane_active]
        self.volume_sigmas=np.r_[np.full(len(self.centres),settings.volume_sigma_A3),np.full(len(planes),settings.plane_sigma_A3)]
        self.centres=np.vstack((self.centres,planes))
        self.volume_targets=np.r_[self.volume_targets,np.zeros(len(planes))]
        self.orientations=planes
        self.orientation_targets=np.where(desired[plane_active]<=30,1.,-1.)
        self.n_position=3*len(self.mobile);self.n_pair=len(self.pairs)
        ca_atoms=set(topology.peptides[:,[0,3]].ravel())|set(topology.centres[np.array([label[2]=='CA' for label in topology.centre_labels],dtype=bool)][:,0])
        self.position_scales=np.repeat([settings.ca_weight if atom in ca_atoms else 1. for atom in self.mobile],3)/settings.position_sigma_A
        self.n_residual=self.n_position+self.n_pair+len(self.centres)+len(self.orientations)
        self.rows=np.r_[np.arange(self.n_position),np.repeat(np.arange(self.n_pair)+self.n_position,6),np.repeat(np.arange(len(self.centres))+self.n_position+self.n_pair,12),np.repeat(np.arange(len(self.orientations))+self.n_position+self.n_pair+len(self.centres),12)]
        self.cols=np.r_[np.arange(self.n_position),(3*self.variable[self.pairs][:,:,None]+np.arange(3)).ravel(),(3*self.variable[self.centres][:,:,None]+np.arange(3)).ravel(),(3*self.variable[self.orientations][:,:,None]+np.arange(3)).ravel()]
        self.present=self.cols>=0
        self.rows=self.rows[self.present];self.cols=self.cols[self.present]
        self.cached_x=None
        self.contacts=np.empty((0,2),int)
        self.contact_floors=np.empty(0)
        if settings.solver=='fast':
            pairs=cKDTree(original).query_pairs(4.,output_type='ndarray')
            keep=np.any(self.variable[pairs]>=0,axis=1)&~np.isin(pairs[:,0]*len(original)+pairs[:,1],topology.exclusion_codes,kind='sort')
            pairs=pairs[keep]
            self.contacts=pairs[np.lexsort((pairs[:,1],pairs[:,0]))]
            distances=np.linalg.norm(original[self.contacts[:,0]]-original[self.contacts[:,1]],axis=1)
            self.contact_floors=np.minimum(1.9,np.maximum(.1,distances-.08))

    def evaluate(self,x):
        if self.cached_x is not None and np.array_equal(self.cached_x,x):return
        xyz=self.original.copy();xyz[self.mobile]=x.reshape(-1,3)
        delta=xyz[self.pairs[:,0]]-xyz[self.pairs[:,1]]
        lengths=np.maximum(np.linalg.norm(delta,axis=1),1e-12)
        pair_residual=(lengths-self.targets)/self.pair_sigmas
        pair_derivative=delta/(lengths*self.pair_sigmas)[:,None]
        p=xyz[self.centres];a,b,c=p[:,1]-p[:,0],p[:,2]-p[:,0],p[:,3]-p[:,0]
        ga,gb,gc=np.cross(b,c),np.cross(c,a),np.cross(a,b)
        volumes=np.einsum('ij,ij->i',a,ga)
        volume_derivative=np.stack((-(ga+gb+gc),ga,gb,gc),axis=1)/self.volume_sigmas[:,None,None]
        q=xyz[self.orientations];axis=q[:,2]-q[:,1];length=np.maximum(np.linalg.norm(axis,axis=1),1e-12);axis/=length[:,None]
        left=q[:,0]-q[:,1];right=q[:,3]-q[:,2]
        lp=np.einsum('ij,ij->i',left,axis);rp=np.einsum('ij,ij->i',right,axis)
        left=left-lp[:,None]*axis;right=right-rp[:,None]*axis
        lnorm=np.maximum(np.linalg.norm(left,axis=1),1e-12);rnorm=np.maximum(np.linalg.norm(right,axis=1),1e-12)
        cosine=np.einsum('ij,ij->i',left,right)/(lnorm*rnorm)
        gleft=right/(lnorm*rnorm)[:,None]-cosine[:,None]*left/(lnorm**2)[:,None]
        gright=left/(lnorm*rnorm)[:,None]-cosine[:,None]*right/(rnorm**2)[:,None]
        gaxis=-lp[:,None]*gleft-rp[:,None]*gright
        gaxis=(gaxis-np.einsum('ij,ij->i',gaxis,axis)[:,None]*axis)/length[:,None]
        orientation_derivative=np.stack((gleft,-gleft-gaxis,-gright+gaxis,gright),axis=1)/self.settings.orientation_sigma
        self.residual=np.r_[(x-self.original[self.mobile].ravel())*self.position_scales,pair_residual,(volumes-self.volume_targets)/self.volume_sigmas,(cosine-self.orientation_targets)/self.settings.orientation_sigma]
        values=np.r_[self.position_scales,np.stack((pair_derivative,-pair_derivative),axis=1).ravel(),volume_derivative.ravel(),orientation_derivative.ravel()]
        self.jacobian=csr_array((values[self.present],(self.rows,self.cols)),shape=(self.n_residual,self.n_position))
        if len(self.contacts):
            contact_delta=xyz[self.contacts[:,0]]-xyz[self.contacts[:,1]]
            contact_distances=np.maximum(np.linalg.norm(contact_delta,axis=1),1e-12)
            active=contact_distances<self.contact_floors
            if np.any(active):
                residual=(contact_distances[active]-self.contact_floors[active])/.01
                derivative=contact_delta[active]/(.01*contact_distances[active,None])
                rows=np.repeat(np.arange(len(residual)),6)
                cols=(3*self.variable[self.contacts[active]][:,:,None]+np.arange(3)).ravel()
                values=np.stack((derivative,-derivative),axis=1).ravel();present=cols>=0
                extra=csr_array((values[present],(rows[present],cols[present])),shape=(len(residual),self.n_position))
                self.residual=np.r_[self.residual,residual]
                self.jacobian=vstack((self.jacobian,extra),format='csr')
        self.cached_x=x.copy()

    def fun(self,x):
        self.evaluate(x);return self.residual

    def jac(self,x):
        self.evaluate(x);return self.jacobian

    def initial_seed(self,wrong):
        xyz=self.original.copy()
        # Reflect only the central atom across its three heavy neighbours. This
        # flips its handedness while preserving its three incident bond lengths.
        # All other coordinates remain untouched in this initial construction.
        for centre,a,b,c in self.topology.centres[wrong]:
            normal=np.cross(xyz[b]-xyz[a],xyz[c]-xyz[a]);norm=np.linalg.norm(normal)
            if norm<1e-8:raise ValueError('Cannot reflect a degenerate stereocentre.')
            normal/=norm
            xyz[centre]-=2*np.dot(xyz[centre]-xyz[a],normal)*normal
        return xyz[self.mobile].ravel()


def solve_geometry_step(hessian,gradient,damping):
    """Solve a positive-definite damped geometric normal system.

    Protein-local systems are narrow-banded in atom order. Long-range links use
    sparse LU instead, avoiding a dense/banded allocation for wide systems.
    """
    matrix=hessian.tocoo();matrix.eliminate_zeros()
    lower=matrix.row>=matrix.col
    row=matrix.row[lower];col=matrix.col[lower];values=matrix.data[lower]
    bandwidth=int(np.max(row-col,initial=0));n=len(gradient)
    diagonal=np.maximum(hessian.diagonal(),1.)
    if bandwidth<=96 and (bandwidth+1)*n<=4_000_000:
        bands=np.zeros((bandwidth+1,n))
        bands[row-col,col]=values;bands[0]+=damping*diagonal
        step=solveh_banded(bands,-gradient,lower=True,overwrite_ab=True,overwrite_b=True,check_finite=False)
        return step,'banded'
    step=spsolve(hessian.tocsc()+diags_array(damping*diagonal),-gradient,permc_spec='MMD_AT_PLUS_A')
    return step,'sparse'


class FastGeometryFit:
    """Gain-controlled local coordinate fitting; no molecular energy model.

    Keeps the accepted state across validation checkpoints. Inequality distance
    floors are geometric constraints, with no atom types or force-field energy.
    """
    def __init__(self,problem,wrong):
        self.problem=problem
        if getattr(problem,'seed_inverted_only',False):
            wrong=(signed_volumes(problem.original,problem.topology.centres)*problem.topology.signs<0)&~problem.topology.pseudo
        self.x=problem.initial_seed(wrong)
        self.residual=problem.fun(self.x);self.cost=.5*float(self.residual@self.residual)
        self.evaluations=1;self.accepted=0;self.damping=1e-3;self.nu=2.
        self.backends={};self.converged=False;self.stopped=False

    def advance(self,budget):
        while self.evaluations<budget and not self.stopped:
            jacobian=self.problem.jac(self.x)
            normal=None
            if getattr(self.problem,'use_direct_normal',False):
                if not getattr(self.problem,'normal_assembler_prepared',False):
                    from global_normal import prepare_normal_assembler
                    self.problem.normal_assembler=prepare_normal_assembler(self.problem)
                    self.problem.normal_assembler_prepared=True
                assembler=self.problem.normal_assembler
                if assembler is not None:normal=assembler.assemble(jacobian,self.residual)
            if normal is None:
                gradient=jacobian.T@self.residual;hessian=jacobian.T@jacobian
            else:gradient=normal.gradient
            found=False
            while self.evaluations<budget:
                try:
                    step,backend=(normal.solve(self.damping) if normal is not None
                                  else solve_geometry_step(hessian,gradient,self.damping))
                except np.linalg.LinAlgError:
                    self.damping*=self.nu;self.nu*=2
                    if self.damping>1e12:self.stopped=True;break
                    continue
                self.backends[backend]=self.backends.get(backend,0)+1
                if not np.isfinite(step).all():self.stopped=True;break
                largest=float(np.max(np.linalg.norm(step.reshape(-1,3),axis=1)))
                cap=getattr(self.problem,'maximum_step_A',.4)
                if cap is not None and largest>cap:step*=cap/largest
                trial=self.x+step;new_residual=self.problem.fun(trial);self.evaluations+=1
                new_cost=.5*float(new_residual@new_residual)
                quadratic=normal.quadratic(step) if normal is not None else float(step@(hessian@step))
                predicted=-float(gradient@step)-.5*quadratic
                rho=(self.cost-new_cost)/max(predicted,1e-20)
                if np.isfinite(new_cost) and new_cost<self.cost:
                    improvement=self.cost-new_cost
                    self.x=trial;self.residual=new_residual;self.cost=new_cost
                    self.damping=max(1e-12,self.damping*max(1/3,1-(2*rho-1)**3));self.nu=2.
                    self.accepted+=1;found=True
                    if improvement<1e-6*max(self.cost,1.):self.converged=True;self.stopped=True
                    break
                self.damping*=self.nu;self.nu*=2
                if self.damping>1e12:self.stopped=True;break
            if not found:break
        return {'solver':'direct_damped_geometric_fit','evaluations':self.evaluations,
                'accepted_steps':self.accepted,'converged':self.converged,
                'termination':'Geometric acceptance checkpoint' if not self.stopped else 'Geometric objective tolerance or numerical stop',
                'linear_backends':dict(self.backends),'geometric_residual_cost':self.cost}


@lru_cache(maxsize=8)
def metric_indices(labels):
    return tuple((name,np.array([i for i,label in enumerate(labels) if select(label[4])],int))
                 for name,select in [('CA',lambda n:n=='CA'),('backbone',lambda n:n in {'N','CA','C','O'}),('all_heavy',lambda n:True),('sidechain',lambda n:n not in BACKBONE)])


def aligned_metrics(original,final,labels):
    result={}
    for name,indices in metric_indices(labels):
        if not len(indices):continue
        x,y=original[indices],final[indices];x0,y0=x-x.mean(0),y-y.mean(0)
        u,_,v=np.linalg.svd(y0.T@x0);sign=np.eye(3);sign[-1,-1]=np.linalg.det(u@v)
        distances=np.linalg.norm(y0@(u@sign@v)-x0,axis=1)
        result[name]={'atoms':len(indices),'rmsd_A':float(np.sqrt(np.mean(distances**2))),'max_displacement_A':float(distances.max())}
    return result


def angle_values(xyz,topology):
    triples=topology.angle_triples
    u=xyz[triples[:,0]]-xyz[triples[:,1]];v=xyz[triples[:,2]]-xyz[triples[:,1]]
    return np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',u,v)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)),-1,1)))


def correct_model(model,settings=None):
    started=time.perf_counter();settings=settings or Settings()
    disulfides=disulfide_pairs(model)
    topology=make_topology(model.labels,disulfides)
    xyz=model.xyz
    cn=np.linalg.norm(xyz[topology.peptides[:,1]]-xyz[topology.peptides[:,2]],axis=1)
    if np.any(cn>1.9) or np.any(cn<1.):raise ValueError('A peptide chain is broken or improperly imaged.')
    volumes,wrong,omegas,twists=inspect(xyz,topology)
    report={'method':'local_distance_geometry_projection','energy_minimization':False,'openmm_used':False,
            'settings':asdict(settings),'input_hydrogens_removed':model.input_hydrogens,
            'input_chirality_errors':[dict(residue=topology.centre_labels[i][0],name=topology.centre_labels[i][1],centre=topology.centre_labels[i][2],volume_A3=float(volumes[i])) for i in np.flatnonzero(wrong)],
            'input_twisted_peptides':[dict(source=topology.peptide_labels[i][0],target=topology.peptide_labels[i][1],omega_deg=float(omegas[i])) for i in np.flatnonzero(twists)]}
    final=xyz.copy();mobile=np.array([],int)
    if np.any(wrong) or np.any(twists):
        problem=GeometryProjection(xyz,topology,settings,volumes,wrong,omegas,twists)
        mobile=problem.mobile
        if settings.solver=='fast':
            fit=FastGeometryFit(problem,wrong);checkpoints=[]
            budgets=sorted({min(settings.fast_evaluations,settings.max_evaluations),
                            min(2*settings.fast_evaluations,settings.max_evaluations),settings.max_evaluations})
            for budget in budgets:
                projection=fit.advance(budget)
                final=xyz.copy();final[mobile]=fit.x.reshape(-1,3)
                assessment=assess_geometry(model,topology,final,mobile,volumes,omegas,twists,settings)
                checkpoints.append({'evaluations':fit.evaluations,'failures':assessment['failures']})
                if not assessment['failures'] or fit.stopped:break
            projection['checkpoints']=checkpoints
            projection['fast_exit']=not assessment['failures'] and fit.evaluations<=settings.fast_evaluations
            report['projection']=projection
        else:
            solved=least_squares(problem.fun,problem.initial_seed(wrong),jac=problem.jac,method='trf',
                                 tr_solver='lsmr',tr_options={'maxiter':100,'atol':1e-5,'btol':1e-5},
                                 x_scale='jac',max_nfev=settings.max_evaluations,ftol=1e-6,xtol=1e-6,gtol=1e-6)
            final[mobile]=solved.x.reshape(-1,3)
            report['projection']={'solver':'reference_trf_lsmr','evaluations':solved.nfev,'converged':bool(solved.success),'termination':solved.message}
            assessment=assess_geometry(model,topology,final,mobile,volumes,omegas,twists,settings)
    else:assessment=assess_geometry(model,topology,final,mobile,volumes,omegas,twists,settings)
    report.update(assessment,disulfide_bonds=len(disulfides),seconds=time.perf_counter()-started)
    return final,report


def assess_geometry(model,topology,final,mobile,volumes,omegas,twists,settings):
    """In-process geometric acceptance only. Never invokes MolProbity."""
    xyz=model.xyz
    # Validate exactly the coordinates that will be written to three decimals.
    final[mobile]=np.round(final[mobile],3)
    after_volumes,after_wrong,after_omegas,after_twists=inspect(final,topology)
    metrics=aligned_metrics(xyz,final,model.labels)
    before_lengths=np.linalg.norm(xyz[topology.bonds[:,0]]-xyz[topology.bonds[:,1]],axis=1)
    after_lengths=np.linalg.norm(final[topology.bonds[:,0]]-final[topology.bonds[:,1]],axis=1)
    max_bond=float(np.max(np.abs(after_lengths-before_lengths)))
    before_angles=angle_values(xyz,topology);after_angles=angle_values(final,topology)
    max_angle=float(np.max(np.abs(after_angles-before_angles)))
    ideal=np.where(np.isfinite(topology.ideal_angles),topology.ideal_angles,before_angles)
    worsening=float(np.max(np.maximum(0.,np.abs(after_angles-ideal)-np.abs(before_angles-ideal))))
    failures=[]
    if np.any(after_wrong):failures.append('Chiral inversion or near-planar true stereocentre remains')
    if np.any(after_twists):failures.append('Twisted peptide remains or was introduced')
    if np.any((np.abs(omegas[~twists])<=30)!=(np.abs(after_omegas[~twists])<=30)):failures.append('An initially planar peptide changed cis/trans class')
    if np.any(np.sign(after_volumes[topology.pseudo])!=np.sign(volumes[topology.pseudo])):failures.append('Pseudochiral naming orientation changed')
    overlaps=[]
    pairs=cKDTree(final).query_pairs(1.8,output_type='ndarray')
    pairs=pairs[~np.isin(pairs[:,0]*len(xyz)+pairs[:,1],topology.exclusion_codes,kind='sort')]
    distances=np.linalg.norm(final[pairs[:,0]]-final[pairs[:,1]],axis=1)
    before=np.linalg.norm(xyz[pairs[:,0]]-xyz[pairs[:,1]],axis=1)
    for index in np.flatnonzero(distances<before-.10):
        overlaps.append({'atoms':pairs[index].tolist(),'before_A':float(before[index]),'after_A':float(distances[index])})
    if overlaps:failures.append('A new or worsened severe nonbonded overlap was introduced')
    if metrics['CA']['rmsd_A']>settings.max_ca_rmsd_A or metrics['CA']['max_displacement_A']>settings.max_ca_displacement_A:failures.append('CA movement exceeds limit')
    if metrics['all_heavy']['rmsd_A']>settings.max_heavy_rmsd_A:failures.append('All-heavy RMSD exceeds limit')
    if metrics.get('sidechain',{}).get('rmsd_A',0.)>settings.max_sidechain_rmsd_A:failures.append('Sidechain RMSD exceeds limit')
    if max_bond>settings.max_bond_change_A:failures.append('A bond length changed beyond the geometry limit')
    if (worsening if settings.angle_reference=='ideal' else max_angle)>settings.max_angle_change_deg:failures.append('A bond angle changed beyond the geometry limit')
    fixed=np.ones(len(xyz),bool);fixed[mobile]=False
    if np.any(final[fixed]!=xyz[fixed]):failures.append('An atom outside the local correction zone moved')
    return dict(status='REJECTED' if failures else ('CORRECTED' if len(mobile) else 'UNCHANGED'),
                  remaining_chirality_errors=int(np.count_nonzero(after_wrong)),remaining_twisted_peptides=int(np.count_nonzero(after_twists)),
                  displacement_metrics=metrics,mobile_heavy_atoms=len(mobile),fixed_heavy_atoms=int(fixed.sum()),
                  max_bond_length_change_A=max_bond,max_bond_angle_change_deg=max_angle,max_bond_angle_worsening_deg=worsening,
                  new_severe_overlaps=overlaps,
                  final_targeted_omegas=[dict(source=topology.peptide_labels[i][0],target=topology.peptide_labels[i][1],omega_deg=float(after_omegas[i])) for i in np.flatnonzero(twists)],
                  failures=failures)


class CoordinateCorrector:
    """Reuse one topology while correcting heavy-coordinate arrays in memory.

    Construct once per inference worker. Atom order must match ``labels`` from
    the template; no PDB read/write or subprocess is performed by ``correct``.
    """
    def __init__(self,template_pdb,settings=None):
        self.template=read_pdb(template_pdb)
        self.settings=settings or Settings()
        self.labels=self.template.labels

    def correct(self,coordinates):
        xyz=np.asarray(coordinates,dtype=float)
        if xyz.shape!=self.template.xyz.shape or not np.isfinite(xyz).all():
            raise ValueError(f'Expected finite heavy coordinates with shape {self.template.xyz.shape}.')
        model=replace(self.template,xyz=xyz,input_hydrogens=0,input_sha256='')
        return correct_model(model,self.settings)


def write_pdb(model,xyz,path):
    lines=model.lines.copy()
    for atom,line_index in enumerate(model.atom_lines):
        line=lines[line_index]
        coordinates=''.join(f'{value:8.3f}' for value in xyz[atom])
        if len(coordinates)!=24:raise ValueError('Coordinates exceed PDB column width.')
        lines[line_index]=line[:30]+coordinates+line[54:]
    text=''.join(lines);path=Path(path)
    temporary=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        temporary.write_text(text)
        os.replace(temporary,path)
    finally:temporary.unlink(missing_ok=True)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def run_one(source,output,settings=None,overwrite=False,write_report=True):
    started=time.perf_counter();source=Path(source);output=Path(output)
    report_path=output.with_suffix('.geometry.json');candidate=output.with_suffix('.candidate.pdb')
    destinations=(output,report_path,candidate)
    if source.resolve() in {p.resolve() for p in destinations}:raise ValueError('Never overwrite the original input.')
    if not overwrite and any(p.exists() for p in destinations):raise ValueError('Result exists; choose a new output or use --overwrite.')
    output.parent.mkdir(parents=True,exist_ok=True)
    if overwrite:output.unlink(missing_ok=True)
    model=read_pdb(source)
    xyz,report=correct_model(model,settings)
    report.update(input=str(source.resolve()),input_sha256=model.input_sha256,output=str(output.resolve()) if not report['failures'] else None,
                  total_seconds=time.perf_counter()-started)
    if report['failures']:
        write_pdb(model,xyz,candidate);report['candidate']=str(candidate.resolve())
    else:
        report['output_sha256']=write_pdb(model,xyz,output)
        if overwrite:candidate.unlink(missing_ok=True)
        if overwrite and not write_report:report_path.unlink(missing_ok=True)
    report['total_seconds']=time.perf_counter()-started
    if write_report or report['failures']:report_path.write_text(json.dumps(report,indent=2)+'\n')
    return report




