"""Existing ring/alanine seed rules in Python, JIT compiled by Numba."""
import math
import numpy as np
from python_jit_geometry import njit,prange,fragment_fit

@njit(cache=True,parallel=True)
def seed_batch(raw,cg,data):
    ptr,atoms,beads,centred,templates,ala,cosines,sign,length=data
    output=raw.copy()
    for frame in prange(len(raw)):
        x=output[frame];matrix=np.empty((4,4));vectors=np.empty((4,4));cov=np.empty((3,3));q=np.empty(4)
        ids=np.arange(3);weights=np.ones(3);mobile=np.ones(3);points=np.empty((3,3))
        for ring in range(len(beads)):
            mx=0.;my=0.;mz=0.
            for i in range(3):
                for d in range(3):points[i,d]=cg[frame,beads[ring,i],d]
                mx+=points[i,0]/3;my+=points[i,1]/3;mz+=points[i,2]/3
            fragment_fit(points,ids,centred[ring],weights,mobile,matrix,vectors,cov,q)
            w,a,b,c=q
            r00=1-2*(b*b+c*c);r01=2*(a*b-w*c);r02=2*(a*c+w*b)
            r10=2*(a*b+w*c);r11=1-2*(a*a+c*c);r12=2*(b*c-w*a)
            r20=2*(a*c-w*b);r21=2*(b*c+w*a);r22=1-2*(a*a+b*b)
            for i in range(ptr[ring],ptr[ring+1]):
                a,b,c=templates[i];atom=atoms[i]
                x[atom,0]=mx+r00*a+r01*b+r02*c;x[atom,1]=my+r10*a+r11*b+r12*c;x[atom,2]=mz+r20*a+r21*b+r22*c
        for row in ala:
            ux=x[row[0],0]-x[row[1],0];uy=x[row[0],1]-x[row[1],1];uz=x[row[0],2]-x[row[1],2]
            vx=x[row[2],0]-x[row[1],0];vy=x[row[2],1]-x[row[1],1];vz=x[row[2],2]-x[row[1],2]
            ul=max(math.sqrt(ux*ux+uy*uy+uz*uz),1e-12);vl=max(math.sqrt(vx*vx+vy*vy+vz*vz),1e-12)
            ux/=ul;uy/=ul;uz/=ul;vx/=vl;vy/=vl;vz/=vl;g=ux*vx+uy*vy+uz*vz;denominator=1-g*g
            if abs(denominator)<1e-15:
                # Leave an invalid basis for the later geometry screen to flag.
                continue
            a=(cosines[0]-g*cosines[1])/denominator;b=(cosines[1]-g*cosines[0])/denominator
            px=a*ux+b*vx;py=a*uy+b*vy;pz=a*uz+b*vz
            nx=uy*vz-uz*vy;ny=uz*vx-ux*vz;nz=ux*vy-uy*vx;norm=max(math.sqrt(nx*nx+ny*ny+nz*nz),1e-12)
            height=sign*math.sqrt(max(0.,1-px*px-py*py-pz*pz))/norm
            dx=px+height*nx;dy=py+height*ny;dz=pz+height*nz;norm=max(math.sqrt(dx*dx+dy*dy+dz*dz),1e-12)
            x[row[3],0]=x[row[1],0]+length*dx/norm;x[row[3],1]=x[row[1],1]+length*dy/norm;x[row[3],2]=x[row[1],2]+length*dz/norm
    return output

def prepare_seed_data(seed):
    if seed.anchor_weight!=0 or seed.include_trp:
        raise ValueError('This seed kernel supports the default three-bead ring mapping')
    ptr=[0];atoms=[];beads=[];centred=[];templates=[]
    for family in seed._rings:
        for row,ids in enumerate(family['atoms']):
            atoms.extend(ids);ptr.append(len(atoms));beads.append(family['beads'][row]);centred.append(family['source_centered'])
            templates.extend(family['atom_template']-family['a'])
    return(np.array(ptr,np.int64),np.array(atoms,np.int64),np.array(beads,np.int64).reshape(-1,3),
        np.array(centred,float).reshape(-1,3,3),np.array(templates,float).reshape(-1,3),seed._ala,
        seed._ala_cos,float(seed._ala_sign),float(seed._ala_length))
