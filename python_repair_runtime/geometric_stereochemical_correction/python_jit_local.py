"""Bounded local stereochemistry correction written in Python for Numba.

Same targets, projection bands and sound-bond safeguard as the earlier local
method. Each frame has its own targets and stopping check. No custom C++ calls.
"""
import math,time
import numpy as np
from python_jit_geometry import njit,prange,torsion_value,torsion_derivative
from python_jit_fast_sidechain import volume_scalar
from python_jit_seed import seed_batch
from python_jit_validation import screen_batch

@njit(cache=True)
def local_screen(raw,x,centres,signs,pseudo,magnitudes,peptides,bonds,lengths,protected,old_errors):
    for k in range(len(centres)):
        v=volume_scalar(x,centres[k]);old=volume_scalar(raw,centres[k])
        if not pseudo[k]and signs[k]*v<=.25:return False
        if abs(abs(v)-magnitudes[k])>.6:return False
        if pseudo[k]and v*old<=0:return False
    for row in peptides:
        value=abs(torsion_value(x,row[0],row[1],row[2],row[3]));old=abs(torsion_value(raw,row[0],row[1],row[2],row[3]))
        if math.pi/6<value<5*math.pi/6:return False
        if not math.pi/6<old<5*math.pi/6 and(old<=math.pi/6)!=(value<=math.pi/6):return False
    for k in range(len(bonds)):
        if not protected[k]:continue
        a,b=bonds[k];dx=x[a,0]-x[b,0];dy=x[a,1]-x[b,1];dz=x[a,2]-x[b,2];error=abs(math.sqrt(dx*dx+dy*dy+dz*dz)-lengths[k])
        if error-old_errors[k]>.04:return False
    return True

@njit(cache=True,parallel=True)
def local_batch(raw,seed,centres,signs,pseudo,magnitudes,peptides,pro,bonds,lengths,mobile,max_sweeps=48):
    output=seed.copy();metrics=np.zeros((len(raw),3))
    for frame in prange(len(raw)):
        x=output[frame];original=raw[frame];nb=len(bonds);nc=len(centres);np_=len(peptides)
        targets=np.empty(nc+np_);old_errors=np.empty(nb);protected=np.empty(nb,np.bool_);rounded=np.empty_like(x);gradient=np.empty((4,3))
        for k in range(nc):
            v=volume_scalar(original,centres[k]);s=math.copysign(1.,v)if pseudo[k]else signs[k];targets[k]=s*magnitudes[k]
        for k in range(np_):
            row=peptides[k];v=abs(torsion_value(original,row[0],row[1],row[2],row[3]));targets[nc+k]=0. if v<=math.pi/6 or(pro[k]and math.pi/6<v<math.pi/2)else math.pi
        for k in range(nb):
            a,b=bonds[k];dx=original[a,0]-original[b,0];dy=original[a,1]-original[b,1];dz=original[a,2]-original[b,2];old_errors[k]=abs(math.sqrt(dx*dx+dy*dy+dz*dz)-lengths[k]);protected[k]=old_errors[k]<=.1
        passed=False;used=0
        for sweep in range(max_sweeps+1):
            if sweep%4==0 or sweep==max_sweeps:
                for a in range(len(x)):
                    for d in range(3):rounded[a,d]=np.round(x[a,d],3)
                passed=local_screen(original,rounded,centres,signs,pseudo,magnitudes,peptides,bonds,lengths,protected,old_errors)
                if passed or sweep==max_sweeps:break
            used=sweep+1
            for position in range(nb+nc+np_):
                k=position if sweep%2==0 else nb+nc+np_-1-position
                if k<nb:
                    if not protected[k]:continue
                    a,b=bonds[k];dx=x[a,0]-x[b,0];dy=x[a,1]-x[b,1];dz=x[a,2]-x[b,2];length=math.sqrt(dx*dx+dy*dy+dz*dz)
                    if length<1e-12:continue
                    error=length-lengths[k];band=old_errors[k]+.035
                    if abs(error)<=band:continue
                    error-=math.copysign(band,error);den=mobile[a]+mobile[b]
                    if den<=0:continue
                    alpha=-error/den;largest=abs(alpha)*max(mobile[a],mobile[b]);alpha*=min(1.,.2/max(largest,1e-12));alpha/=length
                    x[a,0]+=alpha*mobile[a]*dx;x[a,1]+=alpha*mobile[a]*dy;x[a,2]+=alpha*mobile[a]*dz
                    x[b,0]-=alpha*mobile[b]*dx;x[b,1]-=alpha*mobile[b]*dy;x[b,2]-=alpha*mobile[b]*dz
                    continue
                k-=nb
                if k<nc:
                    ids=centres[k];value=volume_scalar(x,ids);error=value-targets[k]
                    if abs(error)<=.4:continue
                    # Scalar cross products avoid six tiny heap allocations
                    # for every active centre on every projection sweep.
                    ax=x[ids[1],0]-x[ids[0],0];ay=x[ids[1],1]-x[ids[0],1];az=x[ids[1],2]-x[ids[0],2]
                    bx=x[ids[2],0]-x[ids[0],0];by=x[ids[2],1]-x[ids[0],1];bz=x[ids[2],2]-x[ids[0],2]
                    cx=x[ids[3],0]-x[ids[0],0];cy=x[ids[3],1]-x[ids[0],1];cz=x[ids[3],2]-x[ids[0],2]
                    gradient[1,0]=by*cz-bz*cy;gradient[1,1]=bz*cx-bx*cz;gradient[1,2]=bx*cy-by*cx
                    gradient[2,0]=cy*az-cz*ay;gradient[2,1]=cz*ax-cx*az;gradient[2,2]=cx*ay-cy*ax
                    gradient[3,0]=ay*bz-az*by;gradient[3,1]=az*bx-ax*bz;gradient[3,2]=ax*by-ay*bx
                    for d in range(3):gradient[0,d]=-gradient[1,d]-gradient[2,d]-gradient[3,d]
                    error-=math.copysign(.4,error)
                else:
                    ids=peptides[k-nc];value=torsion_value(x,ids[0],ids[1],ids[2],ids[3]);error=math.atan2(math.sin(value-targets[k]),math.cos(value-targets[k]))
                    if abs(error)<=math.pi/9:continue
                    _,gradient=torsion_derivative(x,ids);error-=math.copysign(math.pi/9,error)
                den=0.
                for i in range(4):
                    for d in range(3):den+=mobile[ids[i]]*gradient[i,d]*gradient[i,d]
                if den<1e-24:continue
                alpha=-error/den;largest=0.
                for i in range(4):largest=max(largest,abs(alpha)*mobile[ids[i]]*math.sqrt(gradient[i,0]**2+gradient[i,1]**2+gradient[i,2]**2))
                alpha*=min(1.,.2/max(largest,1e-12))
                for i in range(4):
                    for d in range(3):x[ids[i],d]+=alpha*mobile[ids[i]]*gradient[i,d]
        metrics[frame,0]=1. if passed else 0.;metrics[frame,1]=used
        for k in range(nb):
            if protected[k]:
                a,b=bonds[k];dx=rounded[a,0]-rounded[b,0];dy=rounded[a,1]-rounded[b,1];dz=rounded[a,2]-rounded[b,2];increase=abs(math.sqrt(dx*dx+dy*dy+dz*dz)-lengths[k])-old_errors[k]
                metrics[frame,2]=max(metrics[frame,2],increase)
    return output,metrics

class PythonLocalProjection:
    """Use prepared Python metadata while preserving the earlier local method."""
    def __init__(self,context):
        self.context=context;self.labels=context.labels

    def correct_batch(self,raw,bb,sc,output_dtype='float64',max_sweeps=48,**unused):
        start=time.perf_counter();c=self.context;n=len(c.labels)
        if max_sweeps<1:raise ValueError('Positive local sweep budget required')
        raw=np.ascontiguousarray(raw,dtype=np.float64).reshape(-1,n,3);sc=np.ascontiguousarray(sc,dtype=np.float64).reshape(len(raw),-1,3)
        if output_dtype not in ('float32','float64')or not np.isfinite(raw).all()or not np.isfinite(sc).all():raise ValueError('Invalid coordinates or output dtype')
        if sc.shape[1]!=c.seed.expected_sc:raise ValueError('CG sidechain bead shape mismatch')
        seed=seed_batch(raw,sc,c.seed_data);seed_seconds=time.perf_counter()-start;local_start=time.perf_counter()
        t=c.topology;out,metrics=local_batch(raw,seed,t.centres,t.signs,t.pseudo,c.validation_data[3],t.peptides,t.peptide_pro,t.bonds,c.geometry_problem.ideal_bonds,(~c.sg).astype(float),max_sweeps)
        local_seconds=time.perf_counter()-local_start;out=np.round(out,3).astype(output_dtype,copy=False);screen_start=time.perf_counter()
        stored=out.astype(np.float64,copy=False);quality=screen_batch(raw,stored,*c.validation_data)
        # Recheck the actual stored precision, including class/naming and bond safeguards.
        passed=[]
        for i in range(len(raw)):
            lengths=np.linalg.norm(raw[i,t.bonds[:,0]]-raw[i,t.bonds[:,1]],axis=1);errors=np.abs(lengths-c.geometry_problem.ideal_bonds)
            passed.append(bool(local_screen(raw[i],stored[i],t.centres,t.signs,t.pseudo,c.validation_data[3],t.peptides,t.bonds,c.geometry_problem.ideal_bonds,errors<=.1,errors)))
        return out,dict(seed_seconds=seed_seconds,body_seconds=local_seconds,polish_seconds=0.,sidechain_seconds=0.,packing_seconds=0.,validation_seconds=time.perf_counter()-screen_start,total_seconds=time.perf_counter()-start,
            profile='local',custom_Cpp=False,source_language='Python',accelerator='Numba LLVM JIT',reference_used=False,energy_minimization=False,output_dtype=output_dtype,
            max_local_sweeps=max_sweeps,
            CG_backbone_used=False,CG_sidechain_rings_used=True,global_CG_fitting=False,
            quality=quality.tolist(),local_passed=passed,local_metrics=metrics.tolist(),polish_metrics=[],rotamers_projected=[],packing_metrics=[],special_metrics=[],cysteine_metrics=[])
