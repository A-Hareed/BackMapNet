"""Alanine and ring attachment templates for the current correction.

The repair function accepts only model atom labels and predicted coordinates.
It does not receive a target structure, learn an error transform from it, or
select variants using reference RMSD. Ideal geometry comes from CCP4 monomers.
"""
from pathlib import Path
from collections import OrderedDict
from functools import lru_cache
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'geometric_stereochemical_correction'))
import stereo_fix as f
GEOMETRY=json.loads((ROOT/'geometric_stereochemical_correction/ideal_bond_geometry.json').read_text())['residues']
RINGS={'PHE':['CG','CD1','CD2','CE1','CE2','CZ'],
       'TYR':['CG','CD1','CD2','CE1','CE2','CZ','OH'],
       'HIS':['CG','ND1','CD2','CE1','NE2']}

@lru_cache(None)
def template(name):
    lines=(ROOT/'monomers'/name[0].lower()/(name+'.cif')).read_text().splitlines()
    out={};active=False
    for line in lines:
        if line=='_chem_comp_atom.z':active=True;continue
        if not active:continue
        if not line.strip():break
        row=line.split()
        if len(row)==8 and row[2]!='H':out[row[1]]=np.array(list(map(float,row[-3:])))
    return out

def unit(v):
    return v/max(np.linalg.norm(v),1e-12)

def angle(name,a,b,c):
    for r in GEOMETRY[name]['angles']:
        if r['atoms']==[a,b,c] or r['atoms']==[c,b,a]:return np.deg2rad(r['degrees'])
    raise KeyError((name,a,b,c))

def length(name,a,b):
    for r in GEOMETRY[name]['bonds']:
        if set(r['atoms'])=={a,b}:return r['length_A']
    raise KeyError((name,a,b))

def ideal_cb(n,ca,c,name='ALA'):
    """Solve two ideal bond angles and choose dictionary L stereoisomer."""
    u=unit(n-ca);v=unit(c-ca);g=float(u@v)
    coef=np.linalg.solve(np.array([[1.,g],[g,1.]]),np.cos([angle(name,'N','CA','CB'),angle(name,'C','CA','CB')]))
    inplane=coef[0]*u+coef[1]*v
    normal=unit(np.cross(u,v))
    t=template(name)
    sign=np.sign(np.dot(t['CB']-t['CA'],np.cross(t['N']-t['CA'],t['C']-t['CA'])))
    z=np.sqrt(max(0.,1.-np.dot(inplane,inplane)))
    direction=unit(inplane+sign*z*normal)
    return ca+length(name,'CA','CB')*direction

def basis(axis,tangent):
    e1=unit(axis);e2=unit(tangent-e1*(tangent@e1));e3=unit(np.cross(e1,e2))
    return np.array([e1,e2,e3])

def repair(model,xyz,variant='ala_ring_attach'):
    """Return coordinates and operation report. Variants are declared geometry rules."""
    out=np.asarray(xyz).copy();residues=OrderedDict()
    for i,label in enumerate(model.labels):residues.setdefault(label[:3],(label[3],{}))[1][label[4]]=i
    rows=[]
    for key,(name,atoms) in residues.items():
        before=out.copy() if False else None
        if name=='ALA' and 'ala' in variant:
            i=atoms['CB'];old=out[i].copy()
            out[i]=ideal_cb(out[atoms['N']],out[atoms['CA']],out[atoms['C']])
            rows.append(dict(residue=f.residue_label(key),type='ALA_CB',displacement_A=float(np.linalg.norm(out[i]-old))))
        if name not in RINGS or 'ring' not in variant:continue
        if not all(a in atoms for a in ['CA','CB']+RINGS[name]):continue
        old=np.array([out[atoms[a]] for a in RINGS[name]])
        t=template(name);ex=t['CG']-t['CB'];first='ND1' if name=='HIS' else 'CD1';second='CD2'
        if variant.endswith('centroid'):
            # Least-motion rigid fit leaves the orientation estimated from all ring atoms.
            # Then enforce the bond by translating the whole fitted ring to predicted CG.
            arr=np.array([t[a] for a in RINGS[name]])
            u,s,vt=np.linalg.svd((arr-arr.mean(0)).T@(old-old.mean(0)))
            diag=np.eye(3);diag[-1,-1]=np.linalg.det(u@vt)
            rebuilt=(arr-arr.mean(0))@(u@diag@vt)+old.mean(0)
            cg=out[atoms['CB']]+length(name,'CB','CG')*unit(out[atoms['CG']]-out[atoms['CB']])
            rebuilt+=cg-rebuilt[RINGS[name].index('CG')]
        else:
            # Attachment direction fixes the ring radial axis. Its orthogonal direction
            # is recovered from the predicted ring, preserving the inferred ring plane.
            e1=out[atoms['CG']]-out[atoms['CB']]
            if variant.endswith('cone'):
                proximal=unit(out[atoms['CA']]-out[atoms['CB']])
                perpendicular=unit(e1-proximal*(e1@proximal))
                theta=angle(name,'CA','CB','CG')
                e1=proximal*np.cos(theta)+perpendicular*np.sin(theta)
            tang=out[atoms[first]]-out[atoms[second]]
            source=basis(ex,t[first]-t[second]);target=basis(e1,tang)
            cg=out[atoms['CB']]+length(name,'CB','CG')*unit(e1)
            rebuilt=np.array([(t[a]-t['CG'])@source.T@target+cg for a in RINGS[name]])
        for a,p in zip(RINGS[name],rebuilt):out[atoms[a]]=p
        rows.append(dict(residue=f.residue_label(key),type=name+'_ring',displacement_A=float(np.sqrt(np.mean(np.sum((rebuilt-old)**2,axis=1))))))
    return out,dict(variant=variant,reference_used=False,operations=rows)
