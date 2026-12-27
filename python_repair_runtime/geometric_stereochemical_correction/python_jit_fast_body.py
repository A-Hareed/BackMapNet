"""Python warm-started quaternion fitting for repeated local projections.

Each frame has its own quaternion state. The first sweep and periodic refreshes use the full small Jacobi eigensolver;
intermediate fits use four shifted power iterations. The refresh interval is
eight for legacy profiles and sixteen for the bounded geometry profile.
"""
import math
import numpy as np
from python_jit_geometry import njit,prange,fragment_fit,torsion_value,project_rama_budget

@njit(cache=True)
def warm_fragment_fit(x,ids,source,confidence,mobile,k,s,q):
    total=0.;mx=0.;my=0.;mz=0.
    for atom in ids:
        w=confidence[atom];total+=w;mx+=w*x[atom,0];my+=w*x[atom,1];mz+=w*x[atom,2]
    mx/=total;my/=total;mz/=total;s[:]=0.
    for i in range(len(ids)):
        atom=ids[i];w=confidence[atom]
        for a in range(3):s[a,0]+=w*source[i,a]*(x[atom,0]-mx);s[a,1]+=w*source[i,a]*(x[atom,1]-my);s[a,2]+=w*source[i,a]*(x[atom,2]-mz)
    k[0,0]=s[0,0]+s[1,1]+s[2,2];k[0,1]=k[1,0]=s[1,2]-s[2,1];k[0,2]=k[2,0]=s[2,0]-s[0,2];k[0,3]=k[3,0]=s[0,1]-s[1,0]
    k[1,1]=s[0,0]-s[1,1]-s[2,2];k[1,2]=k[2,1]=s[0,1]+s[1,0];k[1,3]=k[3,1]=s[0,2]+s[2,0]
    k[2,2]=-s[0,0]+s[1,1]-s[2,2];k[2,3]=k[3,2]=s[1,2]+s[2,1];k[3,3]=-s[0,0]-s[1,1]+s[2,2]
    shift=0.
    for i in range(4):
        for j in range(4):shift+=k[i,j]*k[i,j]
    shift=math.sqrt(shift)
    for iteration in range(4):
        a=(shift+k[0,0])*q[0]+k[0,1]*q[1]+k[0,2]*q[2]+k[0,3]*q[3]
        b=k[1,0]*q[0]+(shift+k[1,1])*q[1]+k[1,2]*q[2]+k[1,3]*q[3]
        c=k[2,0]*q[0]+k[2,1]*q[1]+(shift+k[2,2])*q[2]+k[2,3]*q[3]
        d=k[3,0]*q[0]+k[3,1]*q[1]+k[3,2]*q[2]+(shift+k[3,3])*q[3]
        norm=max(math.sqrt(a*a+b*b+c*c+d*d),1e-12);q[0]=a/norm;q[1]=b/norm;q[2]=c/norm;q[3]=d/norm
    w,a,b,c=q
    r00=1-2*(b*b+c*c);r01=2*(a*b-w*c);r02=2*(a*c+w*b)
    r10=2*(a*b+w*c);r11=1-2*(a*a+c*c);r12=2*(b*c-w*a)
    r20=2*(a*c-w*b);r21=2*(b*c+w*a);r22=1-2*(a*a+b*b)
    for i in range(len(ids)):
        atom=ids[i]
        if mobile[atom]==0:continue
        a,b,c=source[i];x[atom,0]=mx+r00*a+r01*b+r02*c;x[atom,1]=my+r10*a+r11*b+r12*c;x[atom,2]=mz+r20*a+r21*b+r22*c

@njit(cache=True,parallel=True)
def fast_fragment_batch(seed,cg,body,groups,rama,options,exact_interval=8):
    ptr,ids,first,second,kinds,pro,confidence,mobile=body
    gp,gi,gw,go=groups;rows,tables,cutoffs=rama;sweeps,strength,anchor,fraction=options
    output=seed.copy()
    for frame in prange(len(seed)):
        x=output[frame];original=seed[frame];variant=np.zeros(len(kinds),np.int8);quaternions=np.zeros((len(kinds),4))
        matrix=np.empty((4,4));vectors=np.empty((4,4));cov=np.empty((3,3))
        for group in range(len(kinds)):
            at=ids[ptr[group]:ptr[group+1]]
            if kinds[group]==1:
                omega=torsion_value(original,at[0],at[1],at[2],at[3]);cis=abs(omega)<math.pi/6 or(pro[group]and abs(omega)<math.pi/2);variant[group]=0 if cis else 1
            elif kinds[group]==2:
                omega=torsion_value(original,at[0],at[1],at[2],at[3]);source=first[ptr[group]:ptr[group+1]];v=torsion_value(source,0,1,2,3);variant[group]=0 if omega*v>=0 else 1
        for sweep in range(int(sweeps)):
            for k in range(len(kinds)):
                group=k if sweep%2==0 else len(kinds)-1-k;start=ptr[group];stop=ptr[group+1];source=first[start:stop]if variant[group]==0 else second[start:stop]
                if sweep%exact_interval==0:fragment_fit(x,ids[start:stop],source,confidence,mobile,matrix,vectors,cov,quaternions[group])
                else:warm_fragment_fit(x,ids[start:stop],source,confidence,mobile,matrix,cov,quaternions[group])
            if sweep<int(sweeps)-4:
                for group in range(len(gp)-1):
                    sx=0.;sy=0.;sz=0.;den=0.
                    for i in range(gp[group],gp[group+1]):
                        atom=gi[i];w=gw[i];sx+=w*x[atom,0];sy+=w*x[atom,1];sz+=w*x[atom,2];den+=w*w*mobile[atom]
                    if den<1e-12:continue
                    dx=(cg[frame,group,0]-sx)*strength/den;dy=(cg[frame,group,1]-sy)*strength/den;dz=(cg[frame,group,2]-sz)*strength/den
                    for i in range(gp[group],gp[group+1]):
                        atom=gi[i];w=gw[i]*mobile[atom];x[atom,0]+=w*dx;x[atom,1]+=w*dy;x[atom,2]+=w*dz
                for atom in range(len(x)):
                    if mobile[atom]:
                        for d in range(3):x[atom,d]+=anchor*(original[atom,d]-x[atom,d])
            if(sweep+1)%4==0:project_rama_budget(x,rows,tables,cutoffs,fraction,.10)
    return output
