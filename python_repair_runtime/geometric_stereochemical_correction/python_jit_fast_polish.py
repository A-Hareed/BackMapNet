"""Python local backbone projections with scalar, allocation-free row updates."""
import math
import numpy as np
from python_jit_geometry import njit,prange,torsion_value,project_omega,rama_values,rama_density,project_rama_budget

@njit(cache=True,parallel=True)
def finish_omega_batch(seed,coordinates,peptides,pro,passes=24):
    """Bounded final peptide screen after local closures, before CB rebuilding.

    Revisit only links outside a 25-degree band. Neighbouring links are screened
    again because a shared C-alpha may move. No molecular energy is evaluated.
    """
    output=coordinates.copy()
    for frame in prange(len(seed)):
        x=output[frame];mass=np.ones(len(x));targets=np.empty(len(peptides))
        for p in range(len(peptides)):
            ids=peptides[p];v=torsion_value(seed[frame],ids[0],ids[1],ids[2],ids[3])
            targets[p]=0. if abs(v)<math.pi/6 or(pro[p]and abs(v)<math.pi/2)else math.pi
        for iteration in range(passes):
            needed=False
            for k in range(len(peptides)):
                p=k if iteration%2==0 else len(peptides)-1-k;ids=peptides[p]
                value=torsion_value(x,ids[0],ids[1],ids[2],ids[3]);error=(value-targets[p]+math.pi)%(2*math.pi)-math.pi
                if abs(error)>.436332313:
                    needed=True;project_omega(x,ids,targets[p],mass,band=.41887902,step=.08)
            if not needed:break
    return output

@njit(cache=True,parallel=True)
def fast_polish_batch(seed,coordinates,bones,peptides,pro,rama,passes,fraction):
    bonds,lengths,angles,cosines=bones;rows,tables,cutoffs=rama;output=coordinates.copy();reports=np.zeros((len(seed),3))
    for frame in prange(len(seed)):
        x=output[frame];original=seed[frame];mass=np.zeros(len(x));targets=np.empty(len(peptides))
        for p in range(len(peptides)):
            ids=peptides[p];v=torsion_value(original,ids[0],ids[1],ids[2],ids[3]);cis=abs(v)<math.pi/6 or(pro[p]and abs(v)<math.pi/2);targets[p]=0. if cis else math.pi
            now=torsion_value(x,ids[0],ids[1],ids[2],ids[3])
            if abs((now-targets[p]+math.pi)%(2*math.pi)-math.pi)>math.pi/6:
                for d in range(4):mass[ids[d]]=1.
        for row in rows:
            p,s,kind=rama_values(x,row)
            if rama_density(tables,kind,p,s)<cutoffs[kind]:
                for d in range(5):mass[row[d]]=1.
        initial=mass.copy()
        for r in range(len(bonds)):
            a,b=bonds[r]
            if initial[a]or initial[b]:mass[a]=mass[b]=1.
        selected_bonds=np.empty(len(bonds),np.int64);nb=0;selected_angles=np.empty(len(angles),np.int64);nang=0;selected_peptides=np.empty(len(peptides),np.int64);np_=0
        for r in range(len(bonds)):
            if mass[bonds[r,0]]or mass[bonds[r,1]]:selected_bonds[nb]=r;nb+=1
        for r in range(len(angles)):
            if mass[angles[r,0]]or mass[angles[r,1]]or mass[angles[r,2]]:selected_angles[nang]=r;nang+=1
        for r in range(len(peptides)):
            if mass[peptides[r,0]]or mass[peptides[r,1]]or mass[peptides[r,2]]or mass[peptides[r,3]]:selected_peptides[np_]=r;np_+=1
        used=0
        for iteration in range(passes):
            used=iteration+1
            for k in range(np_):
                r=selected_peptides[k];project_omega(x,peptides[r],targets[r],mass)
            for k in range(nang):
                r=selected_angles[k];a,b,c=angles[r]
                ux=x[a,0]-x[b,0];uy=x[a,1]-x[b,1];uz=x[a,2]-x[b,2];vx=x[c,0]-x[b,0];vy=x[c,1]-x[b,1];vz=x[c,2]-x[b,2]
                lu2=max(ux*ux+uy*uy+uz*uz,1e-24);lv2=max(vx*vx+vy*vy+vz*vz,1e-24);product=math.sqrt(lu2*lv2);value=(ux*vx+uy*vy+uz*vz)/product;error=value-cosines[r]
                if abs(error)<=.035:continue
                error-=math.copysign(.035,error)
                ax=vx/product-value*ux/lu2;ay=vy/product-value*uy/lu2;az=vz/product-value*uz/lu2
                cx=ux/product-value*vx/lv2;cy=uy/product-value*vy/lv2;cz=uz/product-value*vz/lv2
                bx=-ax-cx;by=-ay-cy;bz=-az-cz;aa=ax*ax+ay*ay+az*az;bb=bx*bx+by*by+bz*bz;cc=cx*cx+cy*cy+cz*cz
                denominator=mass[a]*aa+mass[b]*bb+mass[c]*cc
                if denominator<1e-24:continue
                alpha=-error/denominator;largest=abs(alpha)*max(mass[a]*math.sqrt(aa),mass[b]*math.sqrt(bb),mass[c]*math.sqrt(cc));alpha*=min(1.,.05/max(largest,1e-12))
                x[a,0]+=alpha*mass[a]*ax;x[a,1]+=alpha*mass[a]*ay;x[a,2]+=alpha*mass[a]*az
                x[b,0]+=alpha*mass[b]*bx;x[b,1]+=alpha*mass[b]*by;x[b,2]+=alpha*mass[b]*bz
                x[c,0]+=alpha*mass[c]*cx;x[c,1]+=alpha*mass[c]*cy;x[c,2]+=alpha*mass[c]*cz
            for k in range(nb):
                r=selected_bonds[k];a,b=bonds[r];weight=mass[a]+mass[b]
                vx=x[a,0]-x[b,0];vy=x[a,1]-x[b,1];vz=x[a,2]-x[b,2];length=max(math.sqrt(vx*vx+vy*vy+vz*vz),1e-12);error=length-lengths[r]
                if abs(error)<=.025:continue
                error-=math.copysign(.025,error);step=max(-.05,min(.05,-error/weight))/length
                x[a,0]+=step*mass[a]*vx;x[a,1]+=step*mass[a]*vy;x[a,2]+=step*mass[a]*vz
                x[b,0]-=step*mass[b]*vx;x[b,1]-=step*mass[b]*vy;x[b,2]-=step*mass[b]*vz
            if(iteration+1)%2==0:project_rama_budget(x,rows,tables,cutoffs,fraction,.06)
        twists=0
        for ids in peptides:
            value=abs(torsion_value(x,ids[0],ids[1],ids[2],ids[3]));twists+=int(math.pi/6<value<5*math.pi/6)
        bad=0
        for row in rows:
            p,s,kind=rama_values(x,row);bad+=int(rama_density(tables,kind,p,s)<cutoffs[kind])
        reports[frame,0]=twists;reports[frame,1]=bad;reports[frame,2]=used
    return output,reports
