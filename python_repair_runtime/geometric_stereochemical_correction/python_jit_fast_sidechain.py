"""Scalar Python torsion fitting for Numba, avoiding tiny temporary arrays."""
import math
import numpy as np
from python_jit_geometry import njit,prange,torsion_value,rotate_chi,rotamer_score

@njit(cache=True,inline='always')
def cb_direction_scalar(x,other,parent,ca,angle,dihedral):
    ex=x[ca,0]-x[parent,0];ey=x[ca,1]-x[parent,1];ez=x[ca,2]-x[parent,2];length=max(math.sqrt(ex*ex+ey*ey+ez*ez),1e-12);ex/=length;ey/=length;ez/=length
    ax=x[other,0]-x[parent,0];ay=x[other,1]-x[parent,1];az=x[other,2]-x[parent,2]
    nx=ey*az-ez*ay;ny=ez*ax-ex*az;nz=ex*ay-ey*ax;length=max(math.sqrt(nx*nx+ny*ny+nz*nz),1e-12);nx/=length;ny/=length;nz/=length
    t=(dihedral-90)*math.pi/180;c=math.cos(t);s=math.sin(t);sa=math.sin(angle*math.pi/180);co=math.cos(angle*math.pi/180)
    return(sa*(c*nx+s*(ey*nz-ez*ny))-co*ex,sa*(c*ny+s*(ez*nx-ex*nz))-co*ey,sa*(c*nz+s*(ex*ny-ey*nx))-co*ez)

@njit(cache=True,inline='always')
def cb_scalar(x,bone,kind):
    distance=1.536 if kind==1 else 1.540 if kind==2 else 1.530
    a1=109.1 if kind==2 else 110.1;d1=122.9 if kind==1 else 123.4 if kind==2 else 122.8
    a2=111.5 if kind==2 else 110.6 if kind==1 else 110.5;d2=-122. if kind==2 else -122.6
    a=cb_direction_scalar(x,bone[0],bone[2],bone[1],a1,d1);b=cb_direction_scalar(x,bone[2],bone[0],bone[1],a2,d2)
    vx=a[0]+b[0];vy=a[1]+b[1];vz=a[2]+b[2];length=max(math.sqrt(vx*vx+vy*vy+vz*vz),1e-12)
    return(x[bone[1],0]+distance*vx/length,x[bone[1],1]+distance*vy/length,x[bone[1],2]+distance*vz/length)

@njit(cache=True,inline='always')
def volume_scalar(x,ids):
    ax=x[ids[1],0]-x[ids[0],0];ay=x[ids[1],1]-x[ids[0],1];az=x[ids[1],2]-x[ids[0],2]
    bx=x[ids[2],0]-x[ids[0],0];by=x[ids[2],1]-x[ids[0],1];bz=x[ids[2],2]-x[ids[0],2]
    cx=x[ids[3],0]-x[ids[0],0];cy=x[ids[3],1]-x[ids[0],1];cz=x[ids[3],2]-x[ids[0],2]
    return ax*(by*cz-bz*cy)+ay*(bz*cx-bx*cz)+az*(bx*cy-by*cx)

@njit(cache=True,parallel=True)
def fast_sidechain_batch(coordinates,anchors,cg,data,ccd=2,cg_weight=50.):
    rp,ri,source,backbone,classes,pseudo,cp,ci,mp,mi,vp,centres,periods,families,metadata,table_periods,grids,gp,gi,gw,gb,rg=data
    output=coordinates.copy();changes=np.zeros(len(output),np.int64)
    for frame in prange(len(output)):
        x=output[frame];target=anchors[frame];placed=np.empty((15,3));points=np.empty((4,3));local_ids=np.arange(4)
        for residue in range(len(classes)):
            atoms=ri[rp[residue]:rp[residue+1]];n=len(atoms);kind=classes[residue]
            if n==0 or kind<0:continue
            bone=backbone[residue];ca=bone[1]
            ux=x[bone[0],0]-x[ca,0];uy=x[bone[0],1]-x[ca,1];uz=x[bone[0],2]-x[ca,2];norm=max(math.sqrt(ux*ux+uy*uy+uz*uz),1e-12);ux/=norm;uy/=norm;uz/=norm
            vx=x[bone[2],0]-x[ca,0];vy=x[bone[2],1]-x[ca,1];vz=x[bone[2],2]-x[ca,2];projection=ux*vx+uy*vy+uz*vz;vx-=projection*ux;vy-=projection*uy;vz-=projection*uz;norm=max(math.sqrt(vx*vx+vy*vy+vz*vz),1e-12);vx/=norm;vy/=norm;vz/=norm
            wx=uy*vz-uz*vy;wy=uz*vx-ux*vz;wz=ux*vy-uy*vx
            for i in range(n):
                a,b,c=source[rp[residue]+i];placed[i,0]=x[ca,0]+a*ux+b*vx+c*wx;placed[i,1]=x[ca,1]+a*uy+b*vy+c*wy;placed[i,2]=x[ca,2]+a*uz+b*vz+c*wz
            ps=pseudo[residue]
            if ps[0]>=0:
                for k in range(4):
                    index=-1
                    for i in range(n):
                        if atoms[i]==ps[k]:index=i
                    for d in range(3):points[k,d]=placed[index,d]if index>=0 else x[ps[k],d]
                if volume_scalar(target,ps)*volume_scalar(points,local_ids)<0:
                    a=-1;b=-1
                    for i in range(n):
                        if atoms[i]==ps[2]:a=i
                        if atoms[i]==ps[3]:b=i
                    if a>=0 and b>=0:
                        for d in range(3):temporary=placed[a,d];placed[a,d]=placed[b,d];placed[b,d]=temporary
            cb=0
            for i in range(n):
                if atoms[i]==bone[3]:cb=i
            ix,iy,iz=cb_scalar(x,bone,kind)
            ax=placed[cb,0]-x[ca,0];ay=placed[cb,1]-x[ca,1];az=placed[cb,2]-x[ca,2];norm=max(math.sqrt(ax*ax+ay*ay+az*az),1e-12);ax/=norm;ay/=norm;az/=norm
            bx=ix-x[ca,0];by=iy-x[ca,1];bz=iz-x[ca,2];norm=max(math.sqrt(bx*bx+by*by+bz*bz),1e-12);bx/=norm;by/=norm;bz/=norm
            qx=ay*bz-az*by;qy=az*bx-ax*bz;qz=ax*by-ay*bx;den=max(1e-8,1+ax*bx+ay*by+az*bz)
            for i in range(n):
                ax=placed[i,0]-placed[cb,0];ay=placed[i,1]-placed[cb,1];az=placed[i,2]-placed[cb,2]
                bx=qy*az-qz*ay;by=qz*ax-qx*az;bz=qx*ay-qy*ax
                x[atoms[i],0]=ix+ax+bx+(qy*bz-qz*by)/den;x[atoms[i],1]=iy+ay+by+(qz*bx-qx*bz)/den;x[atoms[i],2]=iz+az+bz+(qx*by-qy*bx)/den
            start=cp[residue];stop=cp[residue+1];nchi=stop-start
            for chi in range(start,stop):rotate_chi(x,ci[chi],mi[mp[chi]:mp[chi+1]],torsion_value(target,ci[chi,0],ci[chi,1],ci[chi,2],ci[chi,3]))
            for sweep in range(ccd):
                for k in range(nchi):
                    chi=start+(k if sweep%2==0 else nchi-1-k);ids=ci[chi]
                    ox=x[ids[2],0];oy=x[ids[2],1];oz=x[ids[2],2];ux=ox-x[ids[1],0];uy=oy-x[ids[1],1];uz=oz-x[ids[1],2];norm=max(math.sqrt(ux*ux+uy*uy+uz*uz),1e-12);ux/=norm;uy/=norm;uz/=norm;xx=0.;yy=0.
                    for moving in mi[mp[chi]:mp[chi+1]]:
                        ax=x[moving,0]-ox;ay=x[moving,1]-oy;az=x[moving,2]-oz;bx=target[moving,0]-ox;by=target[moving,1]-oy;bz=target[moving,2]-oz
                        ap=ax*ux+ay*uy+az*uz;bp=bx*ux+by*uy+bz*uz;ax-=ap*ux;ay-=ap*uy;az-=ap*uz;bx-=bp*ux;by-=bp*uy;bz-=bp*uz
                        xx+=ax*bx+ay*by+az*bz;yy+=(uy*az-uz*ay)*bx+(uz*ax-ux*az)*by+(ux*ay-uy*ax)*bz
                    for group in range(rg[residue],rg[residue+1]):
                        ax=0.;ay=0.;az=0.;bx=cg[frame,gb[group],0];by=cg[frame,gb[group],1];bz=cg[frame,gb[group],2];sums=0.;active=False
                        for at in range(gp[group],gp[group+1]):
                            atom=gi[at];move=False
                            for moving in mi[mp[chi]:mp[chi+1]]:
                                if moving==atom:move=True;break
                            if move:
                                active=True;sums+=gw[at];ax+=gw[at]*(x[atom,0]-ox);ay+=gw[at]*(x[atom,1]-oy);az+=gw[at]*(x[atom,2]-oz)
                            else:bx-=gw[at]*x[atom,0];by-=gw[at]*x[atom,1];bz-=gw[at]*x[atom,2]
                        if not active:continue
                        bx-=sums*ox;by-=sums*oy;bz-=sums*oz;ap=ax*ux+ay*uy+az*uz;bp=bx*ux+by*uy+bz*uz;ax-=ap*ux;ay-=ap*uy;az-=ap*uz;bx-=bp*ux;by-=bp*uy;bz-=bp*uz
                        xx+=cg_weight*(ax*bx+ay*by+az*bz);yy+=cg_weight*((uy*az-uz*ay)*bx+(uz*ax-ux*az)*by+(ux*ay-uy*ax)*bz)
                    rotate_chi(x,ids,mi[mp[chi]:mp[chi+1]],torsion_value(x,ids[0],ids[1],ids[2],ids[3])+math.atan2(yy,xx))
            if nchi:
                angles=np.empty(4)
                for k in range(nchi):
                    ids=ci[start+k];angles[k]=torsion_value(x,ids[0],ids[1],ids[2],ids[3])
                family=families[residue]
                if rotamer_score(family,angles,metadata,table_periods,grids)<.003:
                    best=math.inf;delta=np.zeros(4);nv=(vp[residue+1]-vp[residue])//nchi
                    for v in range(nv):
                        trial=np.empty(4);cost=0.
                        for k in range(nchi):
                            period=periods[start+k];trial[k]=centres[vp[residue]+v*nchi+k]-angles[k];trial[k]-=period*math.floor(trial[k]/period+.5);cost+=trial[k]*trial[k]
                        if cost<best:
                            best=cost
                            for k in range(nchi):delta[k]=trial[k]
                    if math.isfinite(best):
                        lo=0.;hi=1.;trial=np.empty(4)
                        for iteration in range(9):
                            t=(lo+hi)/2
                            for k in range(nchi):trial[k]=angles[k]+t*delta[k]
                            if rotamer_score(family,trial,metadata,table_periods,grids)>=.006:hi=t
                            else:lo=t
                        for k in range(nchi):rotate_chi(x,ci[start+k],mi[mp[start+k]:mp[start+k+1]],angles[k]+hi*delta[k])
                        changes[frame]+=1
    return output,changes
