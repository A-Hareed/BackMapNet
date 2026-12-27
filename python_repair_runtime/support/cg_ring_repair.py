"""Ring reconstruction from inference CG beads, never target coordinates.

The base atom groups follow framework local_frames_AA.py / denorm.py target
groups. physical_swap=True changes PHE/TYR/HIS groups 2/3 to official Martini
SC2/SC3 order, verified in official Vermouth charmm36 mappings. Both COG and
heavy-atom COM are declared alternatives, not chosen using target RMSD.
"""
from pathlib import Path
import json,sys
from collections import OrderedDict
import numpy as np
from pattern_repair import template,ROOT,f
GROUPS={
'PHE':[['CB','CG','CD1'],['CE1','CZ'],['CE2','CD2']],
'TYR':[['CB','CG','CD1'],['CE1','CZ','OH'],['CE2','CD2']],
'HIS':[['CB','CG'],['ND1','CE1'],['NE2','CD2']],
'TRP':[['CB','CG','CD2'],['CD1','NE1','CE2'],['CE3','CZ3'],['CZ2','CH2']],
}
COUNTS={'GLY':0,'ARG':2,'LYS':2,'PHE':3,'TYR':3,'HIS':3,'TRP':4}
MASS={'C':12.011,'N':14.007,'O':15.999,'S':32.06}

def fit(x,y,w=None):
    if w is None:w=np.ones(len(x))
    w=np.asarray(w)/np.sum(w);a=np.sum(x*w[:,None],axis=0);b=np.sum(y*w[:,None],axis=0)
    u,s,vt=np.linalg.svd((x-a).T@((y-b)*w[:,None]));d=np.eye(3);d[-1,-1]=np.linalg.det(u@vt)
    return u@d@vt,a,b

def repair_cg_rings(model,xyz,cg_xyz,mapping='cog',include_trp=False,anchor_weight=0.,physical_swap=False):
    residues=OrderedDict()
    for i,l in enumerate(model.labels):residues.setdefault(l[:3],(l[3],{}))[1][l[4]]=i
    cg_xyz=np.asarray(cg_xyz).reshape(-1,3)
    expected=sum(COUNTS.get(r,1) for r,a in residues.values())
    if len(cg_xyz)!=expected:raise ValueError((len(cg_xyz),expected))
    out=np.asarray(xyz).copy();ptr=0;rows=[]
    for key,(rn,atoms) in residues.items():
        count=COUNTS.get(rn,1);beads=cg_xyz[ptr:ptr+count];ptr+=count
        if rn not in GROUPS or rn=='TRP' and not include_trp:continue
        groups=GROUPS[rn]
        if physical_swap and rn in {'PHE','TYR','HIS'}:groups=[groups[0],groups[2],groups[1]]
        t=template(rn)
        centers=[]
        for group in groups:
            w=np.ones(len(group)) if mapping=='cog' else np.array([MASS[n[0]] for n in group])
            centers.append(np.average(np.array([t[a] for a in group]),axis=0,weights=w))
        target=beads.copy();source=np.array(centers);weights=np.ones(len(centers))
        if anchor_weight>0:
            source=np.vstack([source,t['CB']]);target=np.vstack([target,out[atoms['CB']]]);weights=np.r_[weights,anchor_weight]
        rotation,a,b=fit(source,target,weights)
        names=sum(groups,[]);old=np.array([out[atoms[n]] for n in names]);rebuilt=np.array([t[n] for n in names])
        rebuilt=(rebuilt-a)@rotation+b
        fitted_centers=(np.array(centers)-a)@rotation+b
        for name,p in zip(names,rebuilt):out[atoms[name]]=p
        rows.append(dict(residue=f.residue_label(key),name=rn,cg_rmsd_A=float(np.sqrt(np.mean(np.sum((fitted_centers-beads)**2,axis=1)))),movement_A=float(np.sqrt(np.mean(np.sum((rebuilt-old)**2,axis=1))))))
    return out,dict(reference_used=False,mapping=mapping,anchor_weight=anchor_weight,physical_swap=physical_swap,CG_atoms=len(cg_xyz),mapping_is_framework_target_group_approximation=not physical_swap,residues=rows)
