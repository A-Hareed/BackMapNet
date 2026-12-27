"""Bounded bond/angle projections for inference; no molecular energy model.

Dictionary targets only. Reference coordinates are never an input. The caller
must finish and recheck stereo after these coupled geometric updates.
"""
import math
import numpy as np
from python_jit_geometry import njit,prange,project_rama_budget

@njit(cache=True,parallel=True)
def contact_polish_batch(coordinates,radii,excluded,polar,mobile,passes=4,max_step=.04):
    """Bounded nonbonded distance projections; a heavy-atom proxy, not energy.

    Exclusions include graph distances 1..3 and the caller's disulfide links.
    A fixed neighbour list has a .6 A skin; each atom stays within .2 A of its
    entry position. Polar pairs allow hydrogen-bond distances. Hydrogens are
    not generated here, so this cannot certify a MolProbity clashscore.
    """
    out=coordinates.copy();report=np.zeros((len(out),4))
    for frame in prange(len(out)):
        x=out[frame];origin=np.empty(3);high=np.empty(3);n=len(x)
        for d in range(3):
            origin[d]=np.min(x[:,d])-1.;high[d]=np.max(x[:,d])+1.
        nx=int((high[0]-origin[0])/4.2)+1;ny=int((high[1]-origin[1])/4.2)+1;nz=int((high[2]-origin[2])/4.2)+1
        if nx*ny*nz>32000000:report[frame,3]=1.;continue
        head=np.full(nx*ny*nz,-1,np.int64);next_=np.full(n,-1,np.int64)
        for a in range(n):
            i=int((x[a,0]-origin[0])/4.2);j=int((x[a,1]-origin[1])/4.2);k=int((x[a,2]-origin[2])/4.2);cell=(i*ny+j)*nz+k
            next_[a]=head[cell];head[cell]=a
        pairs=[];targets=[]
        for a in range(n):
            i=int((x[a,0]-origin[0])/4.2);j=int((x[a,1]-origin[1])/4.2);k=int((x[a,2]-origin[2])/4.2)
            for ii in range(max(0,i-1),min(nx-1,i+1)+1):
                for jj in range(max(0,j-1),min(ny-1,j+1)+1):
                    for kk in range(max(0,k-1),min(nz-1,k+1)+1):
                        b=head[(ii*ny+jj)*nz+kk]
                        while b>=0:
                            if b>a and mobile[a]+mobile[b]>0:
                                dx=x[a,0]-x[b,0];dy=x[a,1]-x[b,1];dz=x[a,2]-x[b,2];d2=dx*dx+dy*dy+dz*dz
                                target=2.65 if polar[a]and polar[b]else radii[a]+radii[b]-.2
                                if d2<(target+.6)**2:
                                    code=a*n+b;at=np.searchsorted(excluded,code)
                                    if at==len(excluded)or excluded[at]!=code:
                                        pairs.append((a,b));targets.append(target)
                                        error=target-math.sqrt(d2)
                                        if error>0:report[frame,0]+=error*error
                            b=next_[b]
        for sweep in range(passes):
            for position in range(len(pairs)):
                row=position if sweep%2==0 else len(pairs)-1-position;a,b=pairs[row]
                dx=x[a,0]-x[b,0];dy=x[a,1]-x[b,1];dz=x[a,2]-x[b,2];distance=math.sqrt(dx*dx+dy*dy+dz*dz);error=targets[row]-distance
                if error<=0:continue
                if distance<1e-10:continue
                alpha=min(error/(mobile[a]+mobile[b]),max_step/max(mobile[a],mobile[b]))/distance
                for atom,sign in ((a,1.),(b,-1.)):
                    ux=x[atom,0]+sign*mobile[atom]*alpha*dx-coordinates[frame,atom,0]
                    uy=x[atom,1]+sign*mobile[atom]*alpha*dy-coordinates[frame,atom,1]
                    uz=x[atom,2]+sign*mobile[atom]*alpha*dz-coordinates[frame,atom,2]
                    scale=min(1.,.2/max(math.sqrt(ux*ux+uy*uy+uz*uz),1e-12))
                    x[atom,0]=coordinates[frame,atom,0]+scale*ux;x[atom,1]=coordinates[frame,atom,1]+scale*uy;x[atom,2]=coordinates[frame,atom,2]+scale*uz
        for row in range(len(pairs)):
            a,b=pairs[row];delta=x[a]-x[b];error=targets[row]-math.sqrt(np.dot(delta,delta))
            if error>0:report[frame,1]+=error*error;report[frame,2]+=1
    return out,report

@njit(cache=True,parallel=True)
def geometry_polish_batch(coordinates,bonds,lengths,angles,targets,mobile,passes=6,bond_band=.025,angle_band=.034906585,max_step=.06,severe_only=False,severe_threshold=.3):
    output=coordinates.copy()
    for frame in prange(len(output)):
        x=output[frame];mass=mobile
        if severe_only:
            selected=np.zeros(len(x),np.bool_)
            for row in range(len(bonds)):
                a,b=bonds[row];delta=x[a]-x[b]
                if abs(math.sqrt(np.dot(delta,delta))-lengths[row])>severe_threshold:selected[a]=True;selected[b]=True
            initial=selected.copy()
            for a,b in bonds:
                if initial[a]or initial[b]:selected[a]=True;selected[b]=True
            mass=mobile*selected
            if np.sum(mass)==0:continue
        for sweep in range(passes):
            for k in range(len(angles)):
                row=k if sweep%2==0 else len(angles)-1-k;a,b,c=angles[row]
                if mass[a]+mass[b]+mass[c]<=0:continue
                ux=x[a,0]-x[b,0];uy=x[a,1]-x[b,1];uz=x[a,2]-x[b,2]
                vx=x[c,0]-x[b,0];vy=x[c,1]-x[b,1];vz=x[c,2]-x[b,2]
                lu2=max(ux*ux+uy*uy+uz*uz,1e-24);lv2=max(vx*vx+vy*vy+vz*vz,1e-24);product=math.sqrt(lu2*lv2)
                cosine=max(-1.,min(1.,(ux*vx+uy*vy+uz*vz)/product));error=math.acos(cosine)-targets[row]
                if abs(error)<=angle_band:continue
                error-=math.copysign(angle_band,error);sine=max(.05,math.sqrt(max(0.,1-cosine*cosine)))
                ax=(cosine*ux/lu2-vx/product)/sine;ay=(cosine*uy/lu2-vy/product)/sine;az=(cosine*uz/lu2-vz/product)/sine
                cx=(cosine*vx/lv2-ux/product)/sine;cy=(cosine*vy/lv2-uy/product)/sine;cz=(cosine*vz/lv2-uz/product)/sine
                bx=-ax-cx;by=-ay-cy;bz=-az-cz;aa=ax*ax+ay*ay+az*az;bb=bx*bx+by*by+bz*bz;cc=cx*cx+cy*cy+cz*cz
                den=mass[a]*aa+mass[b]*bb+mass[c]*cc
                if den<1e-24:continue
                alpha=-error/den;largest=abs(alpha)*max(mass[a]*math.sqrt(aa),mass[b]*math.sqrt(bb),mass[c]*math.sqrt(cc))
                alpha*=min(1.,max_step/max(largest,1e-12))
                x[a,0]+=alpha*mass[a]*ax;x[a,1]+=alpha*mass[a]*ay;x[a,2]+=alpha*mass[a]*az
                x[b,0]+=alpha*mass[b]*bx;x[b,1]+=alpha*mass[b]*by;x[b,2]+=alpha*mass[b]*bz
                x[c,0]+=alpha*mass[c]*cx;x[c,1]+=alpha*mass[c]*cy;x[c,2]+=alpha*mass[c]*cz
            for k in range(len(bonds)):
                row=k if sweep%2==0 else len(bonds)-1-k;a,b=bonds[row];den=mass[a]+mass[b]
                if den<=0:continue
                dx=x[a,0]-x[b,0];dy=x[a,1]-x[b,1];dz=x[a,2]-x[b,2];length=max(1e-12,math.sqrt(dx*dx+dy*dy+dz*dz));error=length-lengths[row]
                if abs(error)<=bond_band:continue
                error-=math.copysign(bond_band,error);alpha=-error/den
                alpha*=min(1.,max_step/max(abs(alpha)*max(mass[a],mass[b]),1e-12));alpha/=length
                x[a,0]+=alpha*mass[a]*dx;x[a,1]+=alpha*mass[a]*dy;x[a,2]+=alpha*mass[a]*dz
                x[b,0]-=alpha*mass[b]*dx;x[b,1]-=alpha*mass[b]*dy;x[b,2]-=alpha*mass[b]*dz
    return output

@njit(cache=True,parallel=True)
def geometry_counts_batch(coordinates,bonds,lengths,angles,targets):
    """Cheap fixed-threshold diagnostics, explicitly not MolProbity Z-scores."""
    result=np.zeros((len(coordinates),4),np.int64)
    for frame in prange(len(coordinates)):
        x=coordinates[frame]
        for k in range(len(bonds)):
            a,b=bonds[k];dx=x[a,0]-x[b,0];dy=x[a,1]-x[b,1];dz=x[a,2]-x[b,2]
            error=abs(math.sqrt(dx*dx+dy*dy+dz*dz)-lengths[k])
            result[frame,0]+=int(error>.04);result[frame,1]+=int(error>.1)
        for k in range(len(angles)):
            a,b,c=angles[k]
            ux=x[a,0]-x[b,0];uy=x[a,1]-x[b,1];uz=x[a,2]-x[b,2]
            vx=x[c,0]-x[b,0];vy=x[c,1]-x[b,1];vz=x[c,2]-x[b,2]
            den=max(1e-24,math.sqrt((ux*ux+uy*uy+uz*uz)*(vx*vx+vy*vy+vz*vz)))
            value=math.acos(max(-1.,min(1.,(ux*vx+uy*vy+uz*vz)/den)))
            error=abs(value-targets[k]);result[frame,2]+=int(error>math.pi/45);result[frame,3]+=int(error>math.pi/18)
    return result

@njit(cache=True,parallel=True)
def rama_guard_batch(coordinates,rama,passes=3,fraction=.035):
    rows,tables,cutoffs=rama;output=coordinates.copy()
    for frame in prange(len(output)):
        for step in range(passes):
            count=project_rama_budget(output[frame],rows,tables,cutoffs,fraction,.08)
            if count<=int(fraction*len(rows)):break
    return output
