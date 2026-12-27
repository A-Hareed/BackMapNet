"""Python geometric kernels accelerated by Numba; no C++ source or extension.

All coordinates come from predictions and optional CG beads. These functions
contain geometric projections, not a molecular potential or ML training.
"""
from pathlib import Path
import os,sys,importlib.util,math
import numpy as np
from numba import njit,prange,set_num_threads

@njit(cache=True,inline='always')
def wrap(a):return(a+math.pi)%(2*math.pi)-math.pi

@njit(cache=True,inline='always')
def torsion_value(x,i,j,k,l):
    ux=x[k,0]-x[j,0];uy=x[k,1]-x[j,1];uz=x[k,2]-x[j,2]
    length=math.sqrt(ux*ux+uy*uy+uz*uz)
    if length<1e-12:return 0.
    ux/=length;uy/=length;uz/=length
    ax=x[i,0]-x[j,0];ay=x[i,1]-x[j,1];az=x[i,2]-x[j,2]
    bx=x[l,0]-x[k,0];by=x[l,1]-x[k,1];bz=x[l,2]-x[k,2]
    lp=ax*ux+ay*uy+az*uz;rp=bx*ux+by*uy+bz*uz
    xx=(ax-lp*ux)*(bx-rp*ux)+(ay-lp*uy)*(by-rp*uy)+(az-lp*uz)*(bz-rp*uz)
    yy=ux*(ay*bz-az*by)+uy*(az*bx-ax*bz)+uz*(ax*by-ay*bx)
    return math.atan2(yy,xx)

@njit(cache=True)
def torsion_derivative(x,ids):
    axis=np.empty(3);a=np.empty(3);b=np.empty(3)
    for d in range(3):axis[d]=x[ids[2],d]-x[ids[1],d];a[d]=x[ids[0],d]-x[ids[1],d];b[d]=x[ids[3],d]-x[ids[2],d]
    length=max(1e-12,math.sqrt(np.dot(axis,axis)));axis/=length
    lp=np.dot(a,axis);rp=np.dot(b,axis);left=a-lp*axis;right=b-rp*axis;ab=np.cross(a,b)
    xx=np.dot(left,right);yy=np.dot(axis,ab);den=max(xx*xx+yy*yy,1e-20)
    ga=(xx*np.cross(b,axis)-yy*right)/den;gb=(xx*np.cross(axis,a)-yy*left)/den
    gu=(xx*ab+yy*(lp*b+rp*a))/den;gc=(gu-np.dot(gu,axis)*axis)/length
    gradient=np.empty((4,3));gradient[0]=ga;gradient[1]=-ga-gc;gradient[2]=gc-gb;gradient[3]=gb
    return math.atan2(yy,xx),gradient

@njit(cache=True)
def project_omega(x,ids,target,mass,band=.3490658504,step=.08):
    value=torsion_value(x,ids[0],ids[1],ids[2],ids[3]);error=wrap(value-target)
    if abs(error)<=band:return
    value,g=torsion_derivative(x,ids);error=wrap(value-target);error-=math.copysign(band,error)
    denominator=0.;largest=0.
    for a in range(4):
        for d in range(3):denominator+=mass[ids[a]]*g[a,d]*g[a,d]
    if denominator<1e-24:return
    alpha=-error/denominator
    for a in range(4):largest=max(largest,abs(alpha)*mass[ids[a]]*math.sqrt(np.dot(g[a],g[a])))
    if largest>step:alpha*=step/largest
    for a in range(4):
        for d in range(3):x[ids[a],d]+=alpha*mass[ids[a]]*g[a,d]

@njit(cache=True,inline='always')
def rama_density(tables,kind,p,s):
    u=p*90/math.pi+89.5;v=s*90/math.pi+89.5;i=int(math.floor(u));j=int(math.floor(v));u-=math.floor(u);v-=math.floor(v);i%=180;j%=180
    return((1-u)*((1-v)*tables[kind,i,j,0]+v*tables[kind,i,(j+1)%180,0])+
        u*((1-v)*tables[kind,(i+1)%180,j,0]+v*tables[kind,(i+1)%180,(j+1)%180,0]))

@njit(cache=True,inline='always')
def rama_values(x,row):
    p=torsion_value(x,row[0],row[1],row[2],row[3]);s=torsion_value(x,row[1],row[2],row[3],row[4]);kind=row[6]
    if kind==3 and abs(torsion_value(x,row[5],row[0],row[1],row[2]))<math.pi/2:kind=2
    return p,s,kind

@njit(cache=True)
def project_rama_one(x,row,tables,cutoffs,step):
    p,s,kind=rama_values(x,row);i=int(math.floor(p*90/math.pi+90))%180;j=int(math.floor(s*90/math.pi+90))%180
    rp=wrap(p-tables[kind,i,j,1]);rs=wrap(s-tables[kind,i,j,2]);lo=0.;hi=1.
    for iteration in range(7):
        t=(lo+hi)/2
        if rama_density(tables,kind,wrap(p-t*rp),wrap(s-t*rs))>=2*cutoffs[kind]:hi=t
        else:lo=t
    rp*=hi;rs*=hi
    p,gp=torsion_derivative(x,row[:4]);s,gs=torsion_derivative(x,row[1:5]);a=np.zeros((5,3));b=np.zeros((5,3));a[:4]=gp;b[1:]=gs
    aa=0.;bb=0.;ab=0.
    for k in range(5):
        for d in range(3):aa+=a[k,d]*a[k,d];bb+=b[k,d]*b[k,d];ab+=a[k,d]*b[k,d]
    denominator=aa*bb-ab*ab
    if denominator<1e-20:return
    ap=(-bb*rp+ab*rs)/denominator;ass=(ab*rp-aa*rs)/denominator;delta=ap*a+ass*b;largest=0.
    for k in range(5):largest=max(largest,math.sqrt(np.dot(delta[k],delta[k])))
    scale=min(1.,step/max(largest,1e-12))
    for k in range(5):
        for d in range(3):x[row[k],d]+=scale*delta[k,d]

@njit(cache=True)
def project_rama_budget(x,rows,tables,cutoffs,fraction,step):
    costs=np.empty(len(rows));indices=np.empty(len(rows),np.int64);count=0
    for r in range(len(rows)):
        p,s,kind=rama_values(x,rows[r])
        if rama_density(tables,kind,p,s)>=cutoffs[kind]:continue
        i=int(math.floor(p*90/math.pi+90))%180;j=int(math.floor(s*90/math.pi+90))%180
        dp=wrap(p-tables[kind,i,j,1]);ds=wrap(s-tables[kind,i,j,2]);costs[count]=dp*dp+ds*ds;indices[count]=r;count+=1
    needed=max(0,count-int(fraction*len(rows)))
    if needed:
        order=np.argsort(costs[:count])
        for k in range(needed):project_rama_one(x,rows[indices[order[k]]],tables,cutoffs,step)
    return count

@njit(cache=True)
def fragment_fit(x,ids,source,confidence,mobile,matrix,eigenvectors,covariance,q):
    weight=0.;mx=0.;my=0.;mz=0.
    for i in range(len(ids)):
        atom=ids[i];w=confidence[atom];weight+=w;mx+=w*x[atom,0];my+=w*x[atom,1];mz+=w*x[atom,2]
    mx/=weight;my/=weight;mz/=weight
    covariance[:]=0.
    for i in range(len(ids)):
        atom=ids[i];w=confidence[atom]
        for a in range(3):
            covariance[a,0]+=w*source[i,a]*(x[atom,0]-mx);covariance[a,1]+=w*source[i,a]*(x[atom,1]-my);covariance[a,2]+=w*source[i,a]*(x[atom,2]-mz)
    s=covariance;k=matrix
    k[0,0]=s[0,0]+s[1,1]+s[2,2];k[0,1]=k[1,0]=s[1,2]-s[2,1];k[0,2]=k[2,0]=s[2,0]-s[0,2];k[0,3]=k[3,0]=s[0,1]-s[1,0]
    k[1,1]=s[0,0]-s[1,1]-s[2,2];k[1,2]=k[2,1]=s[0,1]+s[1,0];k[1,3]=k[3,1]=s[0,2]+s[2,0]
    k[2,2]=-s[0,0]+s[1,1]-s[2,2];k[2,3]=k[3,2]=s[1,2]+s[2,1];k[3,3]=-s[0,0]-s[1,1]+s[2,2]
    v=eigenvectors;v[:]=0.
    for d in range(4):v[d,d]=1.
    for sweep in range(8):
        off=0.;diagonal=0.
        for a in range(4):
            diagonal+=abs(k[a,a])
            for b in range(a+1,4):off+=abs(k[a,b])
        if off<1e-13*(1+diagonal):break
        for a in range(3):
            for b in range(a+1,4):
                ar=k[a,b]
                if abs(ar)<1e-15*(1+abs(k[a,a])+abs(k[b,b])):continue
                tau=(k[b,b]-k[a,a])/(2*ar);t=math.copysign(1.,tau)/(abs(tau)+math.sqrt(1+tau*tau));c=1/math.sqrt(1+t*t);sn=t*c
                k[a,a]-=t*ar;k[b,b]+=t*ar;k[a,b]=k[b,a]=0.
                for d in range(4):
                    if d!=a and d!=b:
                        kp=k[d,a];kr=k[d,b];k[d,a]=k[a,d]=c*kp-sn*kr;k[d,b]=k[b,d]=sn*kp+c*kr
                    kp=v[d,a];kr=v[d,b];v[d,a]=c*kp-sn*kr;v[d,b]=sn*kp+c*kr
    best=0
    for d in range(1,4):
        if k[d,d]>k[best,best]:best=d
    norm=0.
    for d in range(4):q[d]=v[d,best];norm+=q[d]*q[d]
    q/=math.sqrt(max(norm,1e-24));w,a,b,c=q
    r00=1-2*(b*b+c*c);r01=2*(a*b-w*c);r02=2*(a*c+w*b)
    r10=2*(a*b+w*c);r11=1-2*(a*a+c*c);r12=2*(b*c-w*a)
    r20=2*(a*c-w*b);r21=2*(b*c+w*a);r22=1-2*(a*a+b*b)
    for i in range(len(ids)):
        atom=ids[i]
        if mobile[atom]==0:continue
        a,b,c=source[i];x[atom,0]=mx+r00*a+r01*b+r02*c;x[atom,1]=my+r10*a+r11*b+r12*c;x[atom,2]=mz+r20*a+r21*b+r22*c

@njit(cache=True,parallel=True)
def fragment_batch(seed,cg,body,groups,rama,options):
    ptr,ids,first,second,kinds,pro,confidence,mobile=body
    gp,gi,gw,go=groups;rows,tables,cutoffs=rama;sweeps,strength,anchor,fraction=options
    output=seed.copy()
    for frame in prange(len(seed)):
        x=output[frame];original=seed[frame];variant=np.zeros(len(kinds),np.int8)
        matrix=np.empty((4,4));vectors=np.empty((4,4));cov=np.empty((3,3));q=np.empty(4)
        for group in range(len(kinds)):
            at=ids[ptr[group]:ptr[group+1]]
            if kinds[group]==1:
                omega=torsion_value(original,at[0],at[1],at[2],at[3]);cis=abs(omega)<math.pi/6 or(pro[group]and abs(omega)<math.pi/2);variant[group]=0 if cis else 1
            elif kinds[group]==2:
                omega=torsion_value(original,at[0],at[1],at[2],at[3]);source=first[ptr[group]:ptr[group+1]]
                v=torsion_value(source,0,1,2,3);variant[group]=0 if omega*v>=0 else 1
        for sweep in range(int(sweeps)):
            for k in range(len(kinds)):
                group=k if sweep%2==0 else len(kinds)-1-k;start=ptr[group];stop=ptr[group+1]
                source=first[start:stop]if variant[group]==0 else second[start:stop]
                fragment_fit(x,ids[start:stop],source,confidence,mobile,matrix,vectors,cov,q)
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

@njit(cache=True,parallel=True)
def local_polish_batch(seed,coordinates,bones,peptides,pro,rama,passes,fraction):
    bonds,lengths,angles,cosines=bones;rows,tables,cutoffs=rama;output=coordinates.copy();reports=np.zeros((len(seed),2))
    for frame in prange(len(seed)):
        x=output[frame];original=seed[frame];mass=np.zeros(len(x));targets=np.empty(len(peptides))
        for p in range(len(peptides)):
            ids=peptides[p];v=torsion_value(original,ids[0],ids[1],ids[2],ids[3]);cis=abs(v)<math.pi/6 or(pro[p]and abs(v)<math.pi/2);targets[p]=0. if cis else math.pi
            now=torsion_value(x,ids[0],ids[1],ids[2],ids[3])
            if abs(wrap(now-targets[p]))>math.pi/6:
                for d in range(4):mass[ids[d]]=1.
        for row in rows:
            p,s,kind=rama_values(x,row)
            if rama_density(tables,kind,p,s)<cutoffs[kind]:
                for d in range(5):mass[row[d]]=1.
        initial=mass.copy()
        for r in range(len(bonds)):
            a,b=bonds[r]
            if initial[a]or initial[b]:mass[a]=mass[b]=1.
        for iteration in range(passes):
            for p in range(len(peptides)):project_omega(x,peptides[p],targets[p],mass)
            for r in range(len(angles)):
                a,b,c=angles[r]
                if not(mass[a]or mass[b]or mass[c]):continue
                u=x[a]-x[b];v=x[c]-x[b];lu=max(math.sqrt(np.dot(u,u)),1e-12);lv=max(math.sqrt(np.dot(v,v)),1e-12);value=np.dot(u,v)/(lu*lv);error=value-cosines[r]
                if abs(error)<=.035:continue
                error-=math.copysign(.035,error);ga=v/(lu*lv)-value*u/(lu*lu);gc=u/(lu*lv)-value*v/(lv*lv);gb=-ga-gc
                den=mass[a]*np.dot(ga,ga)+mass[b]*np.dot(gb,gb)+mass[c]*np.dot(gc,gc)
                if den<1e-24:continue
                alpha=-error/den;largest=max(mass[a]*math.sqrt(np.dot(ga,ga)),mass[b]*math.sqrt(np.dot(gb,gb)),mass[c]*math.sqrt(np.dot(gc,gc)))*abs(alpha)
                alpha*=min(1.,.05/max(largest,1e-12));x[a]+=alpha*mass[a]*ga;x[b]+=alpha*mass[b]*gb;x[c]+=alpha*mass[c]*gc
            for r in range(len(bonds)):
                a,b=bonds[r];w=mass[a]+mass[b]
                if w==0:continue
                v=x[a]-x[b];length=max(math.sqrt(np.dot(v,v)),1e-12);error=length-lengths[r]
                if abs(error)<=.025:continue
                error-=math.copysign(.025,error);step=max(-.05,min(.05,-error/w));x[a]+=step*mass[a]*v/length;x[b]-=step*mass[b]*v/length
            if(iteration+1)%2==0:project_rama_budget(x,rows,tables,cutoffs,fraction,.06)
        twists=0
        for ids in peptides:
            v=abs(torsion_value(x,ids[0],ids[1],ids[2],ids[3]));twists+=int(v>math.pi/6 and v<5*math.pi/6)
        reports[frame,0]=twists
        bad=0
        for row in rows:
            p,s,kind=rama_values(x,row);bad+=int(rama_density(tables,kind,p,s)<cutoffs[kind])
        reports[frame,1]=bad
    return output,reports

@njit(cache=True,inline='always')
def rotate_chi(x,ids,moving,target):
    angle=wrap(target-torsion_value(x,ids[0],ids[1],ids[2],ids[3]));c=math.cos(angle);s=math.sin(angle)
    ox=x[ids[2],0];oy=x[ids[2],1];oz=x[ids[2],2];ux=ox-x[ids[1],0];uy=oy-x[ids[1],1];uz=oz-x[ids[1],2]
    length=max(math.sqrt(ux*ux+uy*uy+uz*uz),1e-12);ux/=length;uy/=length;uz/=length
    for atom in moving:
        vx=x[atom,0]-ox;vy=x[atom,1]-oy;vz=x[atom,2]-oz;axial=ux*vx+uy*vy+uz*vz
        x[atom,0]=ox+c*vx+s*(uy*vz-uz*vy)+(1-c)*ux*axial
        x[atom,1]=oy+c*vy+s*(uz*vx-ux*vz)+(1-c)*uy*axial
        x[atom,2]=oz+c*vz+s*(ux*vy-uy*vx)+(1-c)*uz*axial

@njit(cache=True,inline='always')
def signed_volume(x,ids):
    a=x[ids[1]]-x[ids[0]];b=x[ids[2]]-x[ids[0]];c=x[ids[3]]-x[ids[0]]
    return np.dot(a,np.cross(b,c))

@njit(cache=True)
def cb_direction(a,b,ca,angle,dihedral):
    e=ca-b;e/=max(math.sqrt(np.dot(e,e)),1e-12);v=a-b;n=np.cross(e,v);n/=max(math.sqrt(np.dot(n,n)),1e-12)
    t=(dihedral-90)*math.pi/180;q=n*math.cos(t)+np.cross(e,n)*math.sin(t);angle*=math.pi/180
    return q*math.sin(angle)-e*math.cos(angle)

@njit(cache=True)
def ideal_cb(x,backbone,kind):
    distance=1.536 if kind==1 else 1.540 if kind==2 else 1.530
    a1=109.1 if kind==2 else 110.1;d1=122.9 if kind==1 else 123.4 if kind==2 else 122.8
    a2=111.5 if kind==2 else 110.6 if kind==1 else 110.5;d2=-122. if kind==2 else -122.6
    n=x[backbone[0]];ca=x[backbone[1]];c=x[backbone[2]];direction=cb_direction(n,c,ca,a1,d1)+cb_direction(c,n,ca,a2,d2)
    return ca+distance*direction/max(math.sqrt(np.dot(direction,direction)),1e-12)

@njit(cache=True)
def rotamer_score(family,angles,metadata,periods,grids):
    ndim=metadata[family,0];offset=metadata[family,1];index=np.empty(4,np.int64);fraction=np.empty(4)
    for d in range(ndim):
        bins=metadata[family,2+d];period=periods[family,d];a=angles[d]-period*math.floor(angles[d]/period);p=a/period*bins-.5
        index[d]=int(math.floor(p));fraction[d]=p-math.floor(p)
    value=0.
    for bits in range(1<<ndim):
        at=0;weight=1.
        for d in range(ndim):
            bit=(bits>>d)&1;bins=metadata[family,2+d];bin_=(index[d]+bit+bins)%bins;at=at*bins+bin_;weight*=fraction[d]if bit else 1-fraction[d]
        value+=weight*grids[offset+at]
    return value

@njit(cache=True,parallel=True)
def sidechain_batch(coordinates,anchors,cg,data,ccd=4,cg_weight=50.):
    rp,ri,source,backbone,classes,pseudo,cp,ci,mp,mi,vp,centres,periods,families,metadata,table_periods,grids,gp,gi,gw,gb,rg=data
    output=coordinates.copy();changes=np.zeros(len(output),np.int64)
    for frame in prange(len(output)):
        x=output[frame];target=anchors[frame];placed=np.empty((15,3))
        for residue in range(len(classes)):
            atoms=ri[rp[residue]:rp[residue+1]];n=len(atoms);kind=classes[residue]
            if n==0 or kind<0:continue
            bone=backbone[residue];ca=x[bone[1]].copy();e1=x[bone[0]]-ca;e1/=max(math.sqrt(np.dot(e1,e1)),1e-12)
            e2=x[bone[2]]-ca;e2-=np.dot(e2,e1)*e1;e2/=max(math.sqrt(np.dot(e2,e2)),1e-12);e3=np.cross(e1,e2)
            for i in range(n):
                s=source[rp[residue]+i]
                for d in range(3):placed[i,d]=ca[d]+s[0]*e1[d]+s[1]*e2[d]+s[2]*e3[d]
            ps=pseudo[residue]
            if ps[0]>=0:
                q=np.empty((4,3));old=signed_volume(target,ps)
                for k in range(4):
                    index=-1
                    for i in range(n):
                        if atoms[i]==ps[k]:index=i
                    for d in range(3):q[k,d]=placed[index,d]if index>=0 else x[ps[k],d]
                value=np.dot(q[1]-q[0],np.cross(q[2]-q[0],q[3]-q[0]))
                if old*value<0:
                    a=-1;b=-1
                    for i in range(n):
                        if atoms[i]==ps[2]:a=i
                        if atoms[i]==ps[3]:b=i
                    if a>=0 and b>=0:
                        for d in range(3):tmp=placed[a,d];placed[a,d]=placed[b,d];placed[b,d]=tmp
            cb=0
            for i in range(n):
                if atoms[i]==bone[3]:cb=i
            ideal=ideal_cb(x,bone,kind);old_axis=placed[cb]-ca;old_axis/=max(math.sqrt(np.dot(old_axis,old_axis)),1e-12)
            new_axis=ideal-ca;new_axis/=max(math.sqrt(np.dot(new_axis,new_axis)),1e-12);axis=np.cross(old_axis,new_axis);den=max(1e-8,1+np.dot(old_axis,new_axis))
            for i in range(n):
                v=placed[i]-placed[cb];u=np.cross(axis,v);w=np.cross(axis,u)
                for d in range(3):x[atoms[i],d]=ideal[d]+v[d]+u[d]+w[d]/den
            start=cp[residue];stop=cp[residue+1];nchi=stop-start
            for chi in range(start,stop):rotate_chi(x,ci[chi],mi[mp[chi]:mp[chi+1]],torsion_value(target,ci[chi,0],ci[chi,1],ci[chi,2],ci[chi,3]))
            for sweep in range(ccd):
                for k in range(nchi):
                    chi=start+(k if sweep%2==0 else nchi-1-k);ids=ci[chi];origin=x[ids[2]].copy();axis=x[ids[2]]-x[ids[1]];axis/=max(math.sqrt(np.dot(axis,axis)),1e-12)
                    xx=0.;yy=0.
                    for moving in mi[mp[chi]:mp[chi+1]]:
                        a=x[moving]-origin;b=target[moving]-origin;a-=np.dot(a,axis)*axis;b-=np.dot(b,axis)*axis
                        xx+=np.dot(a,b);yy+=np.dot(np.cross(axis,a),b)
                    for group in range(rg[residue],rg[residue+1]):
                        current=np.zeros(3);wanted=cg[frame,gb[group]].copy();sums=0.;active=False
                        for at in range(gp[group],gp[group+1]):
                            atom=gi[at];move=False
                            for moving in mi[mp[chi]:mp[chi+1]]:
                                if moving==atom:move=True;break
                            if move:active=True;sums+=gw[at];current+=gw[at]*(x[atom]-origin)
                            else:wanted-=gw[at]*x[atom]
                        if not active:continue
                        wanted-=sums*origin;current-=np.dot(current,axis)*axis;wanted-=np.dot(wanted,axis)*axis
                        xx+=cg_weight*np.dot(current,wanted);yy+=cg_weight*np.dot(np.cross(axis,current),wanted)
                    current=torsion_value(x,ids[0],ids[1],ids[2],ids[3]);rotate_chi(x,ids,mi[mp[chi]:mp[chi+1]],current+math.atan2(yy,xx))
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
