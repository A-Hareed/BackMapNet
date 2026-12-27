"""Shared topology/template preparation for the inference correction.

No custom native library, ctypes kernel, compiler, molecular energy model or
reference coordinates are used. NumPy/SciPy are ordinary installed dependencies.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import sys,time,json,argparse
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
import numpy as np
from prediction_preserving import PreparedSidechainGeometry,template,unit,torsion,f
from restoration_projection import LinkedRawProjection
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'support'))
sys.path.insert(0,str(ROOT/'support'))
from shape_templates import build_shape_groups,_pair_lookup,_triangle,_center
from prepared_direct_seed import PreparedDirectSeed

def torsion_gradient(q):
    axis=q[...,2,:]-q[...,1,:];length=np.maximum(np.linalg.norm(axis,axis=-1,keepdims=True),1e-12);axis=axis/length
    a=q[...,0,:]-q[...,1,:];b=q[...,3,:]-q[...,2,:]
    lp=np.sum(a*axis,axis=-1,keepdims=True);rp=np.sum(b*axis,axis=-1,keepdims=True)
    left=a-lp*axis;right=b-rp*axis
    xx=np.sum(left*right,axis=-1,keepdims=True);ab=np.cross(a,b);yy=np.sum(axis*ab,axis=-1,keepdims=True)
    den=np.maximum(xx*xx+yy*yy,1e-20)
    ga=(xx*np.cross(b,axis)-yy*right)/den;gb=(xx*np.cross(axis,a)-yy*left)/den
    gu=(xx*ab+yy*(lp*b+rp*a))/den;gc=(gu-np.sum(gu*axis,axis=-1,keepdims=True)*axis)/length
    return np.arctan2(yy[...,0],xx[...,0]),np.stack([ga,-ga-gc,gc-gb,gb],axis=-2)

def rama_score(tables,kind,phi,psi):
    p=phi*90/np.pi+89.5;q=psi*90/np.pi+89.5;i=np.floor(p).astype(int);j=np.floor(q).astype(int);p-=i;q-=j;i%=180;j%=180
    return ((1-p)*((1-q)*tables[kind,i,j,0]+q*tables[kind,i,(j+1)%180,0])+
        p*((1-q)*tables[kind,(i+1)%180,j,0]+q*tables[kind,(i+1)%180,(j+1)%180,0]))

def wrap(a):return(a+np.pi)%(2*np.pi)-np.pi

class PythonPredictionRepair:
    def __init__(self,model):
        self.labels=model.labels;self.topology=t=f.make_topology(model.labels,())
        v,b,o,tw=f.inspect(model.xyz,t)
        problem=LinkedRawProjection(model,t,f.Settings(solver='reference',ideal_fraction=1.),v,b,o,tw)
        self.geometry_problem=problem
        shapes=build_shape_groups(model,problem,t,include_angles=False);lookup=_pair_lookup(problem)
        self.seed=PreparedDirectSeed(model.labels);self.sidechains=PreparedSidechainGeometry(model.labels)
        self.tables=np.load(HERE/'rama_projection_tables.npz')['tables'];self.cutoffs=np.array([.0005,.001,.002,.001,.001,.001])
        residues=OrderedDict()
        for i,label in enumerate(model.labels):residues.setdefault(label[:3],(label[3],{}))[1][label[4]]=i
        self.confidence=np.array([4. if l[3]in {'PHE','TYR','HIS'}and l[4]=='CB'else 10000. if l[4]=='SG'else 1. for l in model.labels])
        self.sg=np.array([l[4]=='SG'for l in model.labels]);self.groups=[]
        ca_ids=[];ca_points=[]
        for i,ids in enumerate(t.centres):
            if t.centre_labels[i][2]!='CA':continue
            start,stop=shapes['rowptr'][i:i+2];ca_ids.append(ids);ca_points.append(shapes['templates'][start:stop].reshape(-1,3))
        self.add_group(ca_ids,ca_points)
        gly_ids=[];gly_points=[]
        for name,a in residues.values():
            if name=='GLY':
                ids=[a[n]for n in ('N','CA','C')];dist=lambda i,j:lookup[tuple(sorted((ids[i],ids[j])))]
                gly_ids.append(ids);gly_points.append(_triangle(dist(0,1),dist(0,2),dist(1,2)))
        self.add_group(gly_ids,gly_points)
        for parity in (0,1):
            ids=[];a=[];b=[];pro=[]
            for i,body in enumerate(shapes['peptide_body_indices']):
                if i%2!=parity:continue
                start,stop=shapes['rowptr'][body:body+2];ids.append(shapes['cols'][start:stop].reshape(-1,3)[:,0]//3)
                a.append(shapes['peptide_cis_templates'][i].reshape(-1,3));b.append(shapes['peptide_trans_templates'][i].reshape(-1,3));pro.append(t.peptide_pro[i])
            self.add_group(ids,a,b,kind='peptide',pro=np.array(pro))
        pro_ids=[];pro_first=[];pro_second=[];cys_ids=[];cys_points=[];term_ids=[];term_points=[]
        linked={model.labels[c][:3]for _,c,_,_ in t.peptides}
        for key,(name,a)in residues.items():
            if name=='PRO':
                names=['N','CA','CB','CG','CD'];p=np.array([template(name)[n]for n in names]);q=p.copy()
                normal=unit(np.cross(p[1]-p[0],p[2]-p[0]));q[3:]-=2*np.sum((q[3:]-p[0])*normal,axis=1)[:,None]*normal
                pro_ids.append([a[n]for n in names]);pro_first.append(p);pro_second.append(q)
            if name=='CYS':
                ids=[a[n]for n in ('CA','CB','SG')];dist=lambda i,j:lookup[tuple(sorted((ids[i],ids[j])))]
                cys_ids.append(ids);cys_points.append(_triangle(dist(0,1),dist(0,2),dist(1,2)))
            if key not in linked:
                ids=[a[n]for n in ('CA','C','O')];dist=lambda i,j:lookup[tuple(sorted((ids[i],ids[j])))]
                term_ids.append(ids);term_points.append(_triangle(dist(0,1),dist(0,2),dist(1,2)))
        self.add_group(pro_ids,pro_first,pro_second,kind='proline');self.add_group(cys_ids,cys_points);self.add_group(term_ids,term_points)
        chains=OrderedDict()
        for key,(name,a)in residues.items():chains.setdefault(key[0],[]).append((name,a))
        rama=[]
        for chain in chains.values():
            for (pn,pa),(name,a),(nn,na)in zip(chain,chain[1:],chain[2:]):
                kind=1 if name=='GLY'else 3 if name=='PRO'else 4 if nn=='PRO'else 5 if name in {'ILE','VAL'}else 0
                rama.append([pa['C'],a['N'],a['CA'],a['C'],na['N'],pa['CA'],kind])
        self.rama=np.array(rama,int)
        counts={'GLY':0,'ARG':2,'LYS':2,'PHE':3,'TYR':3,'HIS':3,'TRP':4}
        explicit={'ARG':[['CB','CG','CD'],['NE','CZ','NH1','NH2']], 'LYS':[['CB','CG','CD'],['CE','NZ']],
          'PHE':[['CB','CG','CD1'],['CE2','CD2'],['CE1','CZ']], 'TYR':[['CB','CG','CD1'],['CE2','CD2'],['CE1','CZ','OH']],
          'HIS':[['CB','CG'],['CD2','NE2'],['ND1','CE1']], 'TRP':[['CB','CG','CD2'],['CD1','NE1','CE2'],['CE3','CZ3'],['CZ2','CH2']]}
        cg_groups=[];selection=[];mass={'C':12.011,'N':14.007,'O':15.999,'S':32.06};ptr=0;nr=len(residues)
        for i,(name,a)in enumerate(residues.values()):cg_groups.append([a[n]for n in ('N','CA','C','O')]+([a['CB']]if name=='ALA'else[]));selection.append(i)
        for name,a in residues.values():
            if name not in {'ALA','GLY'}:
                for j,names in enumerate(explicit.get(name,[[n for n in a if n not in f.BACKBONE]])):
                    cg_groups.append([a[n]for n in names]);selection.append(nr+ptr+j)
            ptr+=counts.get(name,1)
        self.cg_ptr=np.r_[0,np.cumsum([len(a)for a in cg_groups])];self.cg_ids=np.concatenate(cg_groups)
        weights=[]
        for group in cg_groups:
            w=np.array([mass[model.labels[i][4][0]]for i in group]);weights.extend(w/w.sum())
        self.cg_weights=np.array(weights);self.cg_selection=np.array(selection,int);self.cg_owner=np.repeat(np.arange(len(cg_groups)),np.diff(self.cg_ptr))
        self.cg_mobile=(~self.sg[self.cg_ids]).astype(float);self.cg_den=np.add.reduceat(self.cg_weights**2*self.cg_mobile,self.cg_ptr[:-1])

    def add_group(self,ids,first,second=None,kind='fixed',pro=None):
        if not len(ids):return
        ids=np.array(ids,int);first=np.array(first,float);second=first.copy()if second is None else np.array(second,float)
        weight=self.confidence[ids];weight/=weight.sum(axis=1,keepdims=True)
        def centred(p):return p-np.sum(p*weight[:,:,None],axis=1,keepdims=True)
        self.groups.append(dict(ids=ids,first=centred(first),second=centred(second),weights=weight,kind=kind,pro=pro))

    def fit_group(self,x,group,source,quaternion=None,power_steps=4):
        ids=group['ids'];w=group['weights'];target=x[:,ids];centre=np.sum(target*w[None,:,:,None],axis=-2,keepdims=True)
        cov=np.einsum('fria,frib->frab',source*w[None,:,:,None],target-centre)
        s=cov;shape=cov.shape[:-2];k=np.empty((*shape,4,4))
        k[...,0,0]=s[...,0,0]+s[...,1,1]+s[...,2,2];k[...,0,1]=k[...,1,0]=s[...,1,2]-s[...,2,1]
        k[...,0,2]=k[...,2,0]=s[...,2,0]-s[...,0,2];k[...,0,3]=k[...,3,0]=s[...,0,1]-s[...,1,0]
        k[...,1,1]=s[...,0,0]-s[...,1,1]-s[...,2,2];k[...,1,2]=k[...,2,1]=s[...,0,1]+s[...,1,0];k[...,1,3]=k[...,3,1]=s[...,0,2]+s[...,2,0]
        k[...,2,2]=-s[...,0,0]+s[...,1,1]-s[...,2,2];k[...,2,3]=k[...,3,2]=s[...,1,2]+s[...,2,1];k[...,3,3]=-s[...,0,0]-s[...,1,1]+s[...,2,2]
        if quaternion is None:quaternion=np.linalg.eigh(k)[1][...,-1]
        else:
            shift=np.sqrt(np.sum(k*k,axis=(-2,-1)))
            for _ in range(power_steps):
                quaternion=np.einsum('...ij,...j->...i',k,quaternion)+shift[...,None]*quaternion
                quaternion/=np.maximum(np.linalg.norm(quaternion,axis=-1,keepdims=True),1e-12)
        wq,a,b,c=np.moveaxis(quaternion,-1,0);r=np.empty((*shape,3,3))
        r[...,0,0]=1-2*(b*b+c*c);r[...,0,1]=2*(a*b-wq*c);r[...,0,2]=2*(a*c+wq*b)
        r[...,1,0]=2*(a*b+wq*c);r[...,1,1]=1-2*(a*a+c*c);r[...,1,2]=2*(b*c-wq*a)
        r[...,2,0]=2*(a*c-wq*b);r[...,2,1]=2*(b*c+wq*a);r[...,2,2]=1-2*(a*a+b*b)
        placed=np.einsum('frab,frib->fria',r,source)+centre
        x[:,ids]=np.where(self.sg[ids][None,:,:,None],target,placed)
        return quaternion

    def rama_state(self,x):
        rows=self.rama;p=torsion(x[:,rows[:,:4]]);s=torsion(x[:,rows[:,1:5]]);kind=np.broadcast_to(rows[:,6],p.shape).copy()
        incoming=torsion(x[:,rows[:,[5,0,1,2]]]);kind[(kind==3)&(abs(incoming)<np.pi/2)]=2
        return p,s,kind,rama_score(self.tables,kind,p,s)

    def project_rama(self,x,fraction=.03,step=.08):
        p,s,kind,score=self.rama_state(x);bad=score<self.cutoffs[kind];count=bad.sum(axis=1);needed=np.maximum(0,count-int(fraction*len(self.rama)))
        i=((p*90/np.pi+90).astype(int)+180)%180;j=((s*90/np.pi+90).astype(int)+180)%180
        target=self.tables[kind,i,j];rp=wrap(p-target[...,1]);rs=wrap(s-target[...,2]);cost=np.where(bad,rp*rp+rs*rs,np.inf)
        order=np.argsort(cost,axis=1);ranks=np.argsort(order,axis=1);chosen=bad&(ranks<needed[:,None])
        for colour in (0,1):
            idx=np.flatnonzero(np.arange(len(self.rama))%2==colour);rows=self.rama[idx,:5];q=x[:,rows]
            phi,gp=torsion_gradient(q[:,:,:4]);psi,gs=torsion_gradient(q[:,:,1:5]);a=np.zeros((*gp.shape[:-2],5,3));b=a.copy();a[:,:,:4]=gp;b[:,:,1:]=gs
            aa=np.sum(a*a,axis=(-2,-1));bb=np.sum(b*b,axis=(-2,-1));ab=np.sum(a*b,axis=(-2,-1));den=np.maximum(aa*bb-ab*ab,1e-20)
            rp_=wrap(phi-target[:,idx,1]);rs_=wrap(psi-target[:,idx,2]);ap=(-bb*rp_+ab*rs_)/den;as_=(ab*rp_-aa*rs_)/den
            delta=ap[...,None,None]*a+as_[...,None,None]*b
            maximum=np.linalg.norm(delta,axis=-1).max(axis=-1);scale=np.minimum(1.,step/np.maximum(maximum,1e-12))*chosen[:,idx]
            x[:,rows]+=delta*scale[...,None,None]

    def correct_batch(self,raw,bb,sc,sweeps=12,power_steps=4,ccd_passes=4,rama_fraction=.03):
        start=time.perf_counter();raw=np.asarray(raw,dtype=float).reshape(-1,len(self.labels),3);sc=np.asarray(sc).reshape(len(raw),-1,3);bb=np.asarray(bb).reshape(len(raw),-1,3)
        if not np.isfinite(raw).all()or not np.isfinite(sc).all()or not np.isfinite(bb).all():raise ValueError('Finite coordinate inputs required')
        seed=raw.copy()
        for i in range(len(raw)):seed[i],_=self.seed.correct(raw[i],sc[i],full_report=False,round_output=False)
        output=seed.copy();cg=np.concatenate([bb,sc],axis=1)[:,self.cg_selection];source=[]
        for group in self.groups:
            ids=group['ids'];first=group['first'];second=group['second'];kind=group['kind']
            if kind=='peptide':
                omega=torsion(seed[:,ids[:,:4]]);cis=(abs(omega)<np.pi/6)|(group['pro'][None,:]&(abs(omega)<np.pi/2));choice=cis
            elif kind=='proline':choice=torsion(seed[:,ids[:,:4]])*torsion(first[:,:4])[None,:]>=0
            else:choice=np.ones((len(seed),len(ids)),bool)
            source.append(np.where(choice[:,:,None,None],first[None],second[None]))
        quaternions=[None]*len(self.groups);body_start=time.perf_counter()
        for sweep in range(sweeps):
            for i in (range(len(self.groups))if sweep%2==0 else reversed(range(len(self.groups)))):
                q=None if sweep%6==0 else quaternions[i]
                quaternions[i]=self.fit_group(output,self.groups[i],source[i],q,power_steps)
            if sweep<sweeps-4:
                current=np.add.reduceat(output[:,self.cg_ids]*self.cg_weights[None,:,None],self.cg_ptr[:-1],axis=1)
                delta=.3*(cg-current)/np.maximum(self.cg_den[None,:,None],1e-12)
                output[:,self.cg_ids]+=delta[:,self.cg_owner]*self.cg_weights[None,:,None]*self.cg_mobile[None,:,None]
                output+=.005*(seed-output);output[:,self.sg]=seed[:,self.sg]
            if(sweep+1)%4==0:self.project_rama(output,rama_fraction)
        body_seconds=time.perf_counter()-body_start;side_start=time.perf_counter()
        output=self.sidechains.correct_batch(output,ccd_passes=ccd_passes,preserve_special=True,anchor_coordinates=seed,cg_sidechain=sc,fix_rotamers=True)
        return np.round(output,3),dict(body_seconds=body_seconds,sidechain_seconds=time.perf_counter()-side_start,total_seconds=time.perf_counter()-start,
            custom_native_kernels=False,reference_used=False,energy_minimization=False)

