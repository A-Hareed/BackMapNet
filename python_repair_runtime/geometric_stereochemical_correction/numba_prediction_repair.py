"""Python/Numba geometric correction; no custom C++ code or compiler.

Local preserves the earlier prediction-anchored method. Extended geometry is
experimental. Full structural quality remains subject to independent validation;
no all-atom reference is a repair input.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
os.environ.setdefault('NUMBA_THREADING_LAYER','workqueue')
import sys,time,json,argparse
import numpy as np
from python_prediction_repair import PythonPredictionRepair,f,HERE,ROOT
from sidechain_metadata import SidechainMetadata
import python_jit_geometry as jit
from python_jit_fast_body import fast_fragment_batch
from python_jit_fast_sidechain import fast_sidechain_batch
from python_jit_fast_polish import fast_polish_batch,finish_omega_batch
from python_jit_packing import packing_batch
from python_jit_special import special_batch
from python_jit_cysteine import cysteine_closure_batch
from python_jit_validation import screen_batch
from python_jit_seed import seed_batch,prepare_seed_data
from prediction_preserving import template,unit

class NumbaPredictionRepair(PythonPredictionRepair):
    def __init__(self,model,jobs=8):
        super().__init__(model);self.jobs=jobs;jit.set_num_threads(jobs)
        self.seed_data=prepare_seed_data(self.seed)
        ids=[];ptr=[0];first=[];second=[];kinds=[];pro=[]
        for group in self.groups:
            for i,row in enumerate(group['ids']):
                ids.extend(row);ptr.append(len(ids));first.extend(group['first'][i]);second.extend(group['second'][i])
                kinds.append(1 if group['kind']=='peptide'else 2 if group['kind']=='proline'else 0)
                pro.append(bool(group['pro'][i])if group['kind']=='peptide'else False)
        def ints(a):return np.ascontiguousarray(a,dtype=np.int64)
        def floats(a):return np.ascontiguousarray(a,dtype=np.float64)
        mobile=(~self.sg).astype(np.float64)
        self.body_data=(ints(ptr),ints(ids),floats(first),floats(second),ints(kinds),np.array(pro),self.confidence.copy(),mobile)
        self.group_data=(ints(self.cg_ptr),ints(self.cg_ids),self.cg_weights.copy(),ints(self.cg_owner))
        self.rama_data=(ints(self.rama),floats(self.tables),self.cutoffs.copy())
        t=self.topology;p=self.geometry_problem;bb=np.array([l[4]in {'N','CA','C','O','OXT'}for l in model.labels])
        selected=np.all(bb[t.bonds],axis=1);bonds=ints(t.bonds[selected]);lengths=floats(p.ideal_bonds[selected])
        selected=np.all(bb[t.angle_triples],axis=1)&~p.reference_angle_from_input
        self.bone_data=(bonds,lengths,ints(t.angle_triples[selected]),floats(np.cos(np.deg2rad(p.reference_angles[selected]))))
        self.peptides=ints(t.peptides);self.peptide_pro=np.array(t.peptide_pro)
        self.side=SidechainMetadata(model.labels,self.sidechains);s=self.side
        self.side_data=(s.rp,s.ri,s.source.reshape(-1,3),s.bone,s.classes,s.pseudo,s.cp,s.ci,s.mp,s.mi,s.vp,s.centres,s.periods,s.family,
            s.table_meta,s.table_periods,s.grids,s.gp,s.gi,s.gw,s.gb,s.rg)
        self.packing_owner=(s.owner+1)*np.array([-1 if l[4]in f.BACKBONE else 1 for l in model.labels],dtype=np.int64)
        residues={}
        for i,label in enumerate(model.labels):residues.setdefault(label[:3],(label[3],{}))[1][label[4]]=i
        pro_ids=[];cys_ids=[];cys_lengths=[];length_map={tuple(row):target for row,target in zip(t.bonds,p.ideal_bonds)}
        for name,atoms in residues.values():
            if name=='PRO':pro_ids.append([atoms[n]for n in ('N','CA','CB','CG','CD','C')])
            if name=='CYS':
                cys_ids.append([atoms[n]for n in ('N','CA','C','CB','SG')])
                cys_lengths.append([length_map[tuple(sorted((atoms[a],atoms[b])))]for a,b in [('CA','CB'),('CB','SG')]])
        source=np.array([template('PRO')[n]for n in ('N','CA','CB','CG','CD')]);second=source.copy();normal=unit(np.cross(source[1]-source[0],source[2]-source[0]));second[3:]-=2*np.sum((second[3:]-source[0])*normal,axis=1)[:,None]*normal
        self.special_data=(ints(pro_ids).reshape(-1,6),floats([source,second]),ints(cys_ids).reshape(-1,5),floats(cys_lengths).reshape(-1,2))
        # Small independent closure blocks retain SG and neighbouring C-alpha
        # anchors while reconciling CA/CB geometry with both peptide links.
        records=list(residues.items());cases=[0];local_ptr=[0];local_ids=[];local_first=[];local_second=[];local_kinds=[];local_pro=[];all_conf=[];all_mobile=[]
        body_ptr,body_ids,body_first,body_second,body_kind,body_pro,_,_=self.body_data
        pair_lookup={tuple(sorted(row)):value for row,value in zip(p.pairs,p.targets)}
        from shape_templates import _triangle
        components=[];cys_lookup={};cys_counter=0
        for r,(key,(name,atoms))in enumerate(records):
            if name!='CYS':continue
            cys_lookup[r]=cys_counter;cys_counter+=1
            if components and records[components[-1][-1]][0][0]==key[0]and r-components[-1][-1]<=2:components[-1].append(r)
            else:components.append([r])
        member_ptr=[0];members=[]
        for component in components:
            moving=set();central=set();triangles=set();wanted_ca=[];wanted_sg=[]
            for r in component:
                key,(name,atoms)=records[r];central.update((atoms['N'],atoms['C']));wanted_ca.append({atoms[n]for n in ('CA','N','C','CB')});wanted_sg.append({atoms[n]for n in ('CA','CB','SG')})
                moving.update(atoms[n]for n in ('N','CA','C','O','CB'))
                if r>0 and records[r-1][0][0]==key[0]:moving.update(records[r-1][1][1][n]for n in ('C','O'));triangles.add(r-1)
                if r+1<len(records)and records[r+1][0][0]==key[0]:moving.add(records[r+1][1][1]['N']);triangles.add(r+1)
                members.append(cys_lookup[r])
            member_ptr.append(len(members));triangles-=set(component)
            confidence=np.full(len(model.labels),10000.);mobile=np.zeros(len(model.labels))
            for atom in moving:confidence[atom]=self.confidence[atom];mobile[atom]=1.
            all_conf.append(confidence);all_mobile.append(mobile)
            def add_local(ids,a,b=None,kind=0,pro=False):
                ids=np.asarray(ids,int);a=np.asarray(a,float);b=a if b is None else np.asarray(b,float)
                w=confidence[ids];w/=w.sum();a=a-np.sum(a*w[:,None],axis=0);b=b-np.sum(b*w[:,None],axis=0)
                local_ids.extend(ids);local_ptr.append(len(local_ids));local_first.extend(a);local_second.extend(b);local_kinds.append(kind);local_pro.append(pro)
            for k,kind in enumerate(body_kind):
                ids=body_ids[body_ptr[k]:body_ptr[k+1]]
                wanted=kind==0 and(any(set(ids)==a for a in wanted_ca)or any(set(ids)==a for a in wanted_sg))
                wanted|=kind==1 and any(atom in central for atom in ids)
                if wanted:add_local(ids,body_first[body_ptr[k]:body_ptr[k+1]],body_second[body_ptr[k]:body_ptr[k+1]],int(kind),bool(body_pro[k]))
            for neighbour in sorted(triangles):
                a=records[neighbour][1][1];ids=[a[n]for n in ('N','CA','C')];d=lambda i,j:pair_lookup[tuple(sorted((ids[i],ids[j])))]
                add_local(ids,_triangle(d(0,1),d(0,2),d(1,2)))
            cases.append(len(local_kinds))
        self.cysteine_data=(ints(cases),ints(local_ptr),ints(local_ids),floats(local_first),floats(local_second),ints(local_kinds),np.array(local_pro),floats(all_conf),floats(all_mobile),ints(member_ptr),ints(members))
        magnitudes=[]
        for label in t.centre_labels:
            definition=next(c for c in f.residue_dictionary()[label[1]]['centres']if c['atoms'][0]==label[2]);magnitudes.append(definition['template_abs_volume_A3'])
        cb_ids=[];cb_classes=[];rot_ids=np.full((len(records),4,4),-1,np.int64);rot_ndim=np.zeros(len(records),np.int64)
        definitions=json.loads((HERE/'sidechain_torsion_definitions.json').read_text())['residue_definitions']
        for r,(_, (name,atoms))in enumerate(records):
            if name=='GLY':continue
            cb_ids.append([atoms[n]for n in ('N','CA','C','CB')]);cb_classes.append(3 if name=='PRO'else 1 if name=='ALA'else 2 if name in {'VAL','THR','ILE'}else 0)
            if name=='ALA':continue
            n=int(self.side.table_meta[self.side.family[r],0]);rot_ndim[r]=n
            for k in range(n):rot_ids[r,k]=[atoms[n]for n in definitions[name]['chis'][k]]
        self.validation_data=(ints(t.centres),floats(t.signs),np.array(t.pseudo),floats(magnitudes),self.peptides,self.rama_data,
            ints(cb_ids),ints(cb_classes),rot_ids,self.side.family,rot_ndim,(self.side.table_meta,self.side.table_periods,self.side.grids),ints(t.bonds),floats(p.ideal_bonds))

    def correct_batch(self,raw,bb,sc,sweeps=12,polish_passes=12,ccd_passes=2,rama_fraction=.03,packing_passes=1,output_dtype='float64'):
        if output_dtype not in ('float32','float64'):raise ValueError('Output dtype must be float32 or float64')
        if min(sweeps,polish_passes,ccd_passes,packing_passes)<0 or sweeps<1 or not 0<=rama_fraction<=1:
            raise ValueError('Invalid correction budget or Ramachandran fraction')
        start=time.perf_counter();raw=np.ascontiguousarray(raw,dtype=np.float64).reshape(-1,len(self.labels),3)
        if not len(raw):raise ValueError('At least one frame is required')
        bb=np.asarray(bb).reshape(len(raw),-1,3);sc=np.ascontiguousarray(sc,dtype=np.float64).reshape(len(raw),-1,3)
        if bb.shape[1]!=len(self.side.classes) or sc.shape[1]!=self.seed.expected_sc:raise ValueError('CG bead shape mismatch')
        if not np.isfinite(raw).all()or not np.isfinite(bb).all()or not np.isfinite(sc).all():raise ValueError('Finite coordinates required')
        seed=seed_batch(raw,sc,self.seed_data)
        seed_seconds=time.perf_counter()-start;cg=np.ascontiguousarray(np.concatenate([bb,sc],axis=1)[:,self.cg_selection],dtype=np.float64)
        body_start=time.perf_counter();out=fast_fragment_batch(seed,cg,self.body_data,self.group_data,self.rama_data,(sweeps,.3,.005,rama_fraction))
        body_seconds=time.perf_counter()-body_start;polish_start=time.perf_counter()
        out,polish=fast_polish_batch(seed,out,self.bone_data,self.peptides,self.peptide_pro,self.rama_data,polish_passes,rama_fraction)
        out,cysteine=cysteine_closure_batch(out,seed,self.special_data[2],self.special_data[3],self.cysteine_data)
        out=finish_omega_batch(seed,out,self.peptides,self.peptide_pro)
        polish_seconds=time.perf_counter()-polish_start;side_start=time.perf_counter()
        out,changes=fast_sidechain_batch(out,seed,sc,self.side_data,ccd_passes,50.)
        out,special=special_batch(out,seed,*self.special_data)
        side_seconds=time.perf_counter()-side_start;pack_start=time.perf_counter()
        packing=np.zeros((len(out),5))
        if packing_passes:out,packing=packing_batch(out,seed,self.side_data,self.packing_owner,self.side.radii,self.side.excluded,packing_passes,.8)
        pack_seconds=time.perf_counter()-pack_start;out=np.round(out,3).astype(output_dtype,copy=False);validation_start=time.perf_counter()
        quality=screen_batch(raw,out.astype(np.float64,copy=False),*self.validation_data)
        return out,dict(seed_seconds=seed_seconds,body_seconds=body_seconds,polish_seconds=polish_seconds,
            sidechain_seconds=side_seconds,packing_seconds=pack_seconds,validation_seconds=time.perf_counter()-validation_start,total_seconds=time.perf_counter()-start,
            custom_Cpp=False,source_language='Python',accelerator='Numba LLVM JIT',reference_used=False,energy_minimization=False,output_dtype=output_dtype,
            quality=quality.tolist(),polish_metrics=polish.tolist(),rotamers_projected=changes.tolist(),packing_metrics=packing.tolist(),special_metrics=special.tolist(),cysteine_metrics=cysteine.tolist())

def frame_indices(spec,count):
    if spec=='all':return list(range(count))
    if '-'in spec:
        a,b=map(int,spec.split('-',1));result=list(range(a,b+1))
    else:result=[int(s)for s in spec.split(',')]
    if not result or len(set(result))!=len(result)or min(result)<0 or max(result)>=count:raise ValueError('Invalid frame selection')
    return result

QUALITY_COLUMNS=('handedness_swaps','tetrahedral_magnitude_outliers','pseudo_naming_changes','twisted_peptides',
    'rama_outliers','rama_residues','Cbeta_outliers','max_Cbeta_deviation_A','rotamer_outliers','rotamer_residues',
    'bonds_error_above_0p1_A','max_bond_target_error_A','max_atom_displacement_A')

def quality_summary(report):
    q=np.asarray(report['quality']);rama=q[:,4]/np.maximum(q[:,5],1);rot=q[:,8]/np.maximum(q[:,9],1)
    targeted=(q[:,0]==0)&(q[:,1]==0)&(q[:,2]==0)&(q[:,3]==0)
    if 'local_passed'in report:targeted&=np.array(report['local_passed'],bool)
    extended=targeted&(q[:,6]==0)&(rama<=.04)&(rot<=.003)
    return dict(columns=list(QUALITY_COLUMNS),targeted_stereo_passed=targeted.tolist(),
        extended_screen_passed=extended.tolist(),full_structural_acceptance=False,
        extended_screen_criteria='No handedness swap, naming inversion, twisted peptide or Cbeta outlier; Rama <=4%, rotamer <=0.3%.',
        scope='Candidate geometric correction. Bond, angle, hydrogen-inclusive clashes and cis/trans assignment require broader review.',
        targeted_stereo_frames=int(targeted.sum()),extended_screen_frames=int(extended.sum()),
        handedness_and_peptide_frames=int(np.count_nonzero((q[:,0]==0)&(q[:,3]==0))),
        Rama_outlier_percent=dict(mean=float(100*rama.mean()),max=float(100*rama.max())),
        rotamer_outlier_percent=dict(mean=float(100*rot.mean()),max=float(100*rot.max())),
        Cbeta_outliers=dict(total=int(q[:,6].sum()),max_per_frame=int(q[:,6].max())),
        twisted_peptides=dict(total=int(q[:,3].sum()),max_per_frame=int(q[:,3].max())),
        handedness_swaps=dict(total=int(q[:,0].sum()),max_per_frame=int(q[:,0].max())))

