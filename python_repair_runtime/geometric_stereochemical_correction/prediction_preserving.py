"""Shared amino-acid templates and prediction-anchored sidechain geometry.

Fits ideal residue geometry to the predicted pose using local torsion rotations.
No reference coordinates, trained weights, force field, or energy model are read.
The backbone and disulfide SG coordinates are not refined by this module.
"""
from pathlib import Path
from collections import OrderedDict
import sys,json,hashlib,re,time
from functools import lru_cache
from itertools import product
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'support'))
from pattern_repair import f

@lru_cache(None)
def template(name):
    path=ROOT/'monomers'/name[0].lower()/(name+'.cif')
    headers=[];out={};active=False
    for line in path.read_text().splitlines():
        if line.startswith('_chem_comp_atom.'):
            headers.append(line.strip().split('.',1)[1]);active=True;continue
        if not active:continue
        if not line.strip():
            if out:break
            continue
        fields=line.split()
        if len(fields)!=len(headers):break
        row=dict(zip(headers,fields))
        if row['type_symbol']not in {'H','D'}:out[row['atom_id']]=np.array([float(row[n])for n in ('x','y','z')])
    if not out:raise ValueError('No monomer coordinates: '+name)
    return out

def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)

def torsion(q):
    axis=unit(q[...,2,:]-q[...,1,:]);a=q[...,0,:]-q[...,1,:];b=q[...,3,:]-q[...,2,:]
    left=a-np.sum(a*axis,axis=-1,keepdims=True)*axis
    right=b-np.sum(b*axis,axis=-1,keepdims=True)*axis
    return np.arctan2(np.sum(np.cross(axis,left)*right,axis=-1),np.sum(left*right,axis=-1))

def rotate(v,axis,angle):
    c=np.cos(angle)[...,None,None];s=np.sin(angle)[...,None,None];u=axis[...,None,:]
    return v*c+np.cross(u,v)*s+u*np.sum(u*v,axis=-1,keepdims=True)*(1-c)

def ideal_cbeta(n,ca,c,name):
    # Lovell et al. (2003) parameters, same two constructions and averaging as
    # CCTBX cbetadev. Standard L amino acids only; no current CB is required.
    if name=='ALA':dist,a1,d1,a2,d2=1.536,110.1,122.9,110.6,-122.6
    elif name=='PRO':dist,a1,d1,a2,d2=1.530,112.2,115.1,103.0,-120.7
    elif name in {'VAL','THR','ILE'}:dist,a1,d1,a2,d2=1.540,109.1,123.4,111.5,-122.0
    else:dist,a1,d1,a2,d2=1.530,110.1,122.8,110.5,-122.6
    def direction(a,b,angle,dihedral):
        e=unit(ca-b);normal=unit(np.cross(e,a-b));theta=np.deg2rad(dihedral-90.)
        q=normal*np.cos(theta)+np.cross(e,normal)*np.sin(theta)
        angle=np.deg2rad(angle)
        return q*np.sin(angle)-e*np.cos(angle)
    return ca+dist*unit(direction(n,c,a1,d1)+direction(c,n,a2,d2))

def prepare_rotamer_definitions(source,destination=HERE/'sidechain_torsion_definitions.json'):
    text=Path(source).read_text();properties={}
    for line in text.splitlines():
        line=line.split('#',1)[0].strip()
        if '='not in line:continue
        key,value=line.split('=',1);properties[key.strip()]=value.strip().strip('"')
    definitions={}
    for aa in f.residue_dictionary():
        name=aa.lower();chis=int(properties.get(name+'.chis','0'));angles=[]
        for i in range(chis):
            field=properties[name+f'.chi{i+1}'];atoms=[p.strip().split(';')[0].strip()for p in field.split(',')]
            if len(atoms)!=4:raise ValueError((aa,field))
            angles.append(atoms)
        centres=[]
        for rot in properties.get(name+'.rotamers','').split(','):
            if rot:centres.append([float(x)for x in properties[name+'.'+rot].split()])
        definitions[aa]=dict(chis=angles,rotamer_centres_degrees=centres)
    result=dict(source='CCTBX mmtbx/rotamer/sidechain_angles.props',source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        residue_definitions=definitions)
    Path(destination).write_text(json.dumps(result,indent=2)+'\n')

def prepare_rotamer_tables(source,destination=HERE/'rotamer_projection_tables.npz'):
    arrays={};meta={};hashes={}
    for name in f.residue_dictionary():
        if name in {'ALA','GLY'}:continue
        stem='phetyr'if name in {'PHE','TYR'}else name.lower()
        path=Path(source)/('rota8000-'+stem+'.data');header=path.read_text().splitlines()[:10]
        axes=[]
        for line in header:
            match=re.match(r'#\s+x\d+:\s+([-\d.]+)\s+([-\d.]+)\s+(\d+)',line)
            if match:axes.append((float(match[1]),float(match[2]),int(match[3])))
        rows=np.loadtxt(path);lower=np.array([a[0]for a in axes]);upper=np.array([a[1]for a in axes]);bins=np.array([a[2]for a in axes]);step=(upper-lower)/bins
        grid=np.zeros(tuple(bins));indices=np.rint((rows[:,:len(axes)]-lower)/step-.5).astype(int)%bins
        grid[tuple(indices.T)]=rows[:,-1];arrays[name]=grid
        meta[name]=dict(lower=lower.tolist(),upper=upper.tolist(),bins=bins.tolist());hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    arrays['metadata']=json.dumps(meta);arrays['source_hashes']=json.dumps(hashes);np.savez_compressed(destination,**arrays)

class RotamerTables:
    def __init__(self,path=HERE/'rotamer_projection_tables.npz'):
        archive=np.load(path);self.meta=json.loads(str(archive['metadata']));self.grids={name:archive[name]for name in self.meta}
    def score(self,name,angles):
        meta=self.meta[name];n=len(meta['bins']);angles=np.rad2deg(angles)[...,:n]
        lower=np.array(meta['lower']);period=np.array(meta['upper'])-lower;bins=np.array(meta['bins']);step=period/bins
        p=(angles-lower)%period/step-.5;index=np.floor(p).astype(int);fraction=p-index;score=np.zeros(p.shape[:-1]);grid=self.grids[name]
        for bits in product((0,1),repeat=n):
            bits=np.array(bits);where=(index+bits)%bins;weight=np.prod(np.where(bits,fraction,1-fraction),axis=-1)
            score+=weight*grid[tuple(np.moveaxis(where,-1,0))]
        return score

class PreparedSidechainGeometry:
    def __init__(self,labels):
        self.labels=tuple(labels);self.natoms=len(labels)
        self.rotamers=RotamerTables()if(HERE/'rotamer_projection_tables.npz').exists()else None
        definitions=json.loads((HERE/'sidechain_torsion_definitions.json').read_text())['residue_definitions']
        residues=OrderedDict()
        for i,label in enumerate(labels):residues.setdefault(label[:3],(label[3],{}))[1][label[4]]=i
        counts={'GLY':0,'ARG':2,'LYS':2,'PHE':3,'TYR':3,'HIS':3,'TRP':4};beads={};ptr=0
        for key,(name,atoms)in residues.items():beads[key]=ptr;ptr+=counts.get(name,1)
        physical={'ARG':[['CB','CG','CD'],['NE','CZ','NH1','NH2']], 'LYS':[['CB','CG','CD'],['CE','NZ']],
          'PHE':[['CB','CG','CD1'],['CE2','CD2'],['CE1','CZ']], 'TYR':[['CB','CG','CD1'],['CE2','CD2'],['CE1','CZ','OH']],
          'HIS':[['CB','CG'],['CD2','NE2'],['ND1','CE1']], 'TRP':[['CB','CG','CD2'],['CD1','NE1','CE2'],['CE3','CZ3'],['CZ2','CH2']]}
        atomic_mass={'C':12.011,'N':14.007,'O':15.999,'S':32.06}
        self.families=[]
        for name in f.residue_dictionary():
            if name=='GLY':continue
            instances=[atoms for n,atoms in residues.values()if n==name]
            beadrows=np.array([beads[key]+np.arange(counts.get(name,1))for key,(n,_)in residues.items()if n==name])
            if not instances:continue
            names=[n for n in template(name)if n not in {'OXT'}]
            names=[n for n in names if n in instances[0]]
            ids=np.array([[a[n]for n in names]for a in instances],int)
            local={n:i for i,n in enumerate(names)};source=np.array([template(name)[n]for n in names])
            side=np.array([local[n]for n in names if n not in f.BACKBONE],int)
            adjacency={n:set()for n in names}
            for a,b in f.residue_dictionary()[name]['bonds']:
                if a in adjacency and b in adjacency:adjacency[a].add(b);adjacency[b].add(a)
            chis=[]
            # Proline ring closure and CYS disulfides require separate handling.
            for chi in definitions[name]['chis']if name not in {'PRO','CYS'}else[]:
                a,b,c,d=chi;visited={b};queue=[c];moving=set()
                while queue:
                    node=queue.pop()
                    if node in visited:continue
                    visited.add(node);moving.add(node);queue.extend(adjacency[node]-visited)
                moving-=f.BACKBONE
                chis.append(dict(ids=np.array([local[n]for n in chi]),moving=np.array([local[n]for n in moving if n!=c]),axis=(local[b],local[c])))
            n,ca,c,cb=[local[n]for n in ('N','CA','C','CB')]
            e1=unit(source[n]-source[ca]);v=source[c]-source[ca];e2=unit(v-v@e1*e1);e3=np.cross(e1,e2)
            basis=np.array([e1,e2,e3]);centred=(source-source[ca])@basis.T
            pseudo=next((ch for ch in f.residue_dictionary()[name]['centres']if ch['sign']=='both'),None)
            groups=[]
            for group in physical.get(name,[[n for n in names if n not in f.BACKBONE]])if name!='ALA'else[]:
                index=np.array([local[n]for n in group]);w=np.array([atomic_mass[n[0]]for n in group]);w/=w.sum();groups.append((index,w))
            self.families.append(dict(name=name,ids=ids,n=n,ca=ca,c=c,cb=cb,side=side,source=centred,
                chis=chis,centres=np.deg2rad(definitions[name]['rotamer_centres_degrees']),
                pseudo=np.array([local[n]for n in pseudo['atoms']])if pseudo else None,groups=groups,beads=beadrows))

    def correct_batch(self,coordinates,ccd_passes=2,nearest_rotamers=False,preserve_special=False,anchor_coordinates=None,cg_sidechain=None,cg_weight=50.,fix_rotamers=False):
        raw=np.asarray(coordinates,dtype=np.float64).reshape(-1,self.natoms,3)
        if not np.isfinite(raw).all():raise ValueError('Finite coordinates required')
        output=raw.copy()
        anchors=raw if anchor_coordinates is None else np.asarray(anchor_coordinates).reshape(raw.shape)
        cg=np.asarray(cg_sidechain,dtype=np.float64).reshape(len(raw),-1,3)if cg_sidechain is not None else None
        for family in self.families:
            name=family['name'];ids=family['ids'];n,ca,c,cb=[family[k]for k in ('n','ca','c','cb')]
            if preserve_special and name in {'PRO','CYS'}:continue
            pose_target=anchors[:,ids]
            target=raw[:,ids];e1=unit(target[:,:,n]-target[:,:,ca]);v=target[:,:,c]-target[:,:,ca]
            e2=unit(v-np.sum(v*e1,axis=-1,keepdims=True)*e1);e3=np.cross(e1,e2)
            basis=np.stack([e1,e2,e3],axis=-2)
            placed=family['source'][None,None,:,:]@basis+target[:,:,ca,None,:]
            # Preserve equivalent-branch naming, independently for each frame.
            if family['pseudo']is not None:
                ch=family['pseudo'];q=target[:,:,ch];old=np.sum((q[:,:,1]-q[:,:,0])*np.cross(q[:,:,2]-q[:,:,0],q[:,:,3]-q[:,:,0]),axis=-1)
                q=placed[:,:,ch];new=np.sum((q[:,:,1]-q[:,:,0])*np.cross(q[:,:,2]-q[:,:,0],q[:,:,3]-q[:,:,0]),axis=-1)
                swap=old*new<0;a,b=ch[-2:];tmp=placed[:,:,a].copy()
                placed[:,:,a]=np.where(swap[...,None],placed[:,:,b],placed[:,:,a]);placed[:,:,b]=np.where(swap[...,None],tmp,placed[:,:,b])
            # All atom origins used for chi measurements remain the prediction's
            # actual backbone. Only sidechain coordinates are returned.
            for index in (n,ca,c):placed[:,:,index]=target[:,:,index]
            ideal=ideal_cbeta(target[:,:,n],target[:,:,ca],target[:,:,c],name)
            old_axis=unit(placed[:,:,cb]-target[:,:,ca]);new_axis=unit(ideal-target[:,:,ca])
            cross=np.cross(old_axis,new_axis);dot=np.sum(old_axis*new_axis,axis=-1)
            side=family['side'];vec=placed[:,:,side]-placed[:,:,cb,None,:]
            v1=np.cross(cross[:,:,None,:],vec);v2=np.cross(cross[:,:,None,:],v1)
            placed[:,:,side]=ideal[:,:,None,:]+vec+v1+v2/np.maximum(1+dot[:,:,None,None],1e-8)
            # Initialise torsions from this frame's prediction before local pose
            # fitting, rather than from the arbitrary monomer conformer.
            for chi in family['chis']:
                desired=torsion(pose_target[:,:,chi['ids']]);current=torsion(placed[:,:,chi['ids']])
                b,c=chi['axis'];origin=placed[:,:,c,None,:];axis=unit(placed[:,:,c]-placed[:,:,b])
                placed[:,:,chi['moving']]=origin+rotate(placed[:,:,chi['moving']]-origin,axis,desired-current)
            # Fit each rotatable bond to the predicted sidechain pose with an
            # analytic 1D rigid rotation (cyclic coordinate descent).
            for sweep in range(ccd_passes):
                for chi in (family['chis']if sweep%2==0 else reversed(family['chis'])):
                    b,c=chi['axis'];moving=chi['moving']
                    if not len(moving):continue
                    axis=unit(placed[:,:,c]-placed[:,:,b]);origin=placed[:,:,c,None,:]
                    a=placed[:,:,moving]-origin;bvec=pose_target[:,:,moving]-origin
                    u=axis[:,:,None,:]
                    a-=np.sum(a*u,axis=-1,keepdims=True)*u;bvec-=np.sum(bvec*u,axis=-1,keepdims=True)*u
                    x=np.sum(a*bvec,axis=(-2,-1));y=np.sum(np.cross(u,a)*bvec,axis=(-2,-1))
                    if cg is not None:
                        moving_set=set(moving.tolist())
                        for group,(group_ids,weights)in enumerate(family['groups']):
                            selected=np.array([i in moving_set for i in group_ids])
                            if not selected.any():continue
                            active=group_ids[selected];w=weights[selected]
                            current=np.sum((placed[:,:,active]-origin)*w[None,None,:,None],axis=-2)
                            fixed=np.sum(placed[:,:,group_ids[~selected]]*weights[~selected][None,None,:,None],axis=-2)if(~selected).any()else 0.
                            wanted=cg[:,family['beads'][:,group]]-fixed-origin[:,:,0,:]*w.sum()
                            current-=np.sum(current*axis,axis=-1,keepdims=True)*axis
                            wanted-=np.sum(wanted*axis,axis=-1,keepdims=True)*axis
                            x+=cg_weight*np.sum(current*wanted,axis=-1);y+=cg_weight*np.sum(np.cross(axis,current)*wanted,axis=-1)
                    angle=np.arctan2(y,x)
                    placed[:,:,moving]=origin+rotate(placed[:,:,moving]-origin,axis,angle)
            if nearest_rotamers and family['chis']:
                angles=np.stack([torsion(placed[:,:,chi['ids']])for chi in family['chis']],axis=-1)
                centres=family['centres'];delta=np.arctan2(np.sin(angles[...,None,:]-centres),np.cos(angles[...,None,:]-centres))
                selected=centres[np.argmin(np.sum(delta*delta,axis=-1),axis=-1)]
                for k,chi in enumerate(family['chis']):
                    angle=selected[...,k]-torsion(placed[:,:,chi['ids']]);b,c=chi['axis'];origin=placed[:,:,c,None,:]
                    placed[:,:,chi['moving']]=origin+rotate(placed[:,:,chi['moving']]-origin,unit(placed[:,:,c]-placed[:,:,b]),angle)
            if fix_rotamers and family['chis']:
                if self.rotamers is None:raise RuntimeError('Prepare official rotamer tables first')
                angles=np.stack([torsion(placed[:,:,chi['ids']])for chi in family['chis']],axis=-1)
                bad=self.rotamers.score(name,angles)<.003
                if bad.any():
                    centres=family['centres'];centres=centres[self.rotamers.score(name,centres)>=.006]
                    period=np.deg2rad(np.array(self.rotamers.meta[name]['upper'])-np.array(self.rotamers.meta[name]['lower']))
                    start=angles[bad];delta=(centres[None,:,:]-start[:,None,:]+period/2)%period-period/2
                    selected=delta[np.arange(len(start)),np.argmin(np.sum(delta*delta,axis=-1),axis=-1)]
                    lo=np.zeros(len(start));hi=np.ones(len(start))
                    for iteration in range(9):
                        t=(lo+hi)/2;allowed=self.rotamers.score(name,start+selected*t[:,None])>=.006
                        hi=np.where(allowed,t,hi);lo=np.where(allowed,lo,t)
                    desired=angles.copy();desired[bad]=start+selected*hi[:,None]
                    for k,chi in enumerate(family['chis']):
                        change=np.where(bad,desired[...,k]-torsion(placed[:,:,chi['ids']]),0.)
                        b,c=chi['axis'];origin=placed[:,:,c,None,:]
                        placed[:,:,chi['moving']]=origin+rotate(placed[:,:,chi['moving']]-origin,unit(placed[:,:,c]-placed[:,:,b]),change)
            output[:,ids[:,side]]=placed[:,:,side]
            if name=='CYS':
                sg=[i for i,l in enumerate(self.labels)if l[3]=='CYS'and l[4]=='SG'];output[:,sg]=raw[:,sg]
        return output
