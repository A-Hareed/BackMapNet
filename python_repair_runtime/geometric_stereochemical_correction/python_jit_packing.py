"""Bounded local packing in Python, accelerated by Numba.

Uses a heavy-atom overlap proxy and retains the closest prediction-compatible
allowed rotamers. This proxy is not the hydrogen-inclusive MolProbity score.
In fast_mode, only poor rotamers are searched and reported costs cover those
tested neighbourhoods; the caller performs separate contact projections.
"""
import math
import numpy as np
from python_jit_geometry import njit,prange,torsion_value,rotate_chi,rotamer_score

@njit(cache=True,inline='always')
def grid_location(p,origin,nx,ny,nz):
    i=int(math.floor((p[0]-origin[0])/3.6));j=int(math.floor((p[1]-origin[1])/3.6));k=int(math.floor((p[2]-origin[2])/3.6))
    if i<0 or i>=nx or j<0 or j>=ny or k<0 or k>=nz:return -1
    return(i*ny+j)*nz+k

@njit(cache=True)
def packing_cost(x,atoms,owner,radii,excluded,origin,dimensions,head,next_,global_total=False):
    nx,ny,nz=dimensions;cost=0.
    for atom in atoms:
        p=x[atom];i=int(math.floor((p[0]-origin[0])/3.6));j=int(math.floor((p[1]-origin[1])/3.6));k=int(math.floor((p[2]-origin[2])/3.6))
        for ii in range(max(0,i-1),min(nx-1,i+1)+1):
            for jj in range(max(0,j-1),min(ny-1,j+1)+1):
                for kk in range(max(0,k-1),min(nz-1,k+1)+1):
                    other=head[(ii*ny+jj)*nz+kk]
                    while other>=0:
                        if abs(owner[atom])!=abs(owner[other]):
                            target=radii[atom]+radii[other]-.4;dx=p[0]-x[other,0];dy=p[1]-x[other,1];dz=p[2]-x[other,2];d2=dx*dx+dy*dy+dz*dz
                            if d2<target*target:
                                code=min(atom,other)*len(x)+max(atom,other);at=np.searchsorted(excluded,code)
                                if at==len(excluded)or excluded[at]!=code:
                                    overlap=target-math.sqrt(d2);cost+=overlap*overlap*(.5 if global_total and owner[other]>0 else 1.)
                        other=next_[other]
    return cost

@njit(cache=True)
def candidate_metrics(x,atoms,origin,target):
    movement=0.;model=0.;largest=0.
    for atom in atoms:
        size=0.
        for d in range(3):
            value=x[atom,d]-origin[atom,d];size+=value*value;value=x[atom,d]-target[atom,d];model+=value*value/len(atoms)
        movement+=size/len(atoms);largest=max(largest,size)
    return movement,largest,model

@njit(cache=True,parallel=True)
def packing_batch(coordinates,anchors,data,owner,radii,excluded,passes=1,max_movement=.8,fix_rotamers=False,fast_mode=False):
    rp,ri,source,backbone,classes,pseudo,cp,ci,mp,mi,vp,centres,periods,families,metadata,table_periods,grids,gp,gi,gw,gb,rg=data
    output=coordinates.copy();reports=np.zeros((len(output),5))
    for frame in prange(len(output)):
        x=output[frame];packing_origin=coordinates[frame];target=anchors[frame];origin=np.empty(3);hi=np.empty(3)
        for d in range(3):
            origin[d]=x[0,d];hi[d]=x[0,d]
            for atom in range(1,len(x)):origin[d]=min(origin[d],x[atom,d]);hi[d]=max(hi[d],x[atom,d])
            origin[d]-=6.
        dimensions=np.empty(3,np.int64)
        for d in range(3):dimensions[d]=int((hi[d]+6-origin[d])/3.6)+1
        nx,ny,nz=dimensions;head=np.full(nx*ny*nz,-1,np.int64);next_=np.full(len(x),-1,np.int64);previous=np.full(len(x),-1,np.int64);cell=np.empty(len(x),np.int64)
        for atom in range(len(x)):
            location=grid_location(x[atom],origin,nx,ny,nz);cell[atom]=location;next_[atom]=head[location]
            if head[location]>=0:previous[head[location]]=atom
            head[location]=atom
        changed=np.zeros(len(classes),np.int8);initial_cost=0.;original=np.empty((15,3));best=np.empty((15,3));base=np.empty((15,3));angles=np.empty(4)
        if not fast_mode:
            for residue in range(len(classes)):
                atoms=ri[rp[residue]:rp[residue+1]]
                if len(atoms):initial_cost+=packing_cost(x,atoms,owner,radii,excluded,origin,dimensions,head,next_,True)
        selected_final_cost=0.
        for sweep in range(passes):
            for k in range(len(classes)):
                residue=k if sweep%2==0 else len(classes)-1-k;atoms=ri[rp[residue]:rp[residue+1]];n=len(atoms);nchi=cp[residue+1]-cp[residue]
                if n==0 or(fast_mode and classes[residue]<0):continue
                if nchi==0:continue
                start=cp[residue];nv=(vp[residue+1]-vp[residue])//nchi
                if nv==0:continue
                for chi in range(nchi):
                    ids=ci[start+chi];angles[chi]=torsion_value(x,ids[0],ids[1],ids[2],ids[3])
                family=families[residue]
                poor=fix_rotamers and rotamer_score(family,angles,metadata,table_periods,grids)<.003
                # The separate contact projection handles allowed residues.
                # Avoid full neighbour scans when only poor rotamers need
                # candidate fitting in the inference profile.
                if fast_mode and not poor:continue
                current=packing_cost(x,atoms,owner,radii,excluded,origin,dimensions,head,next_)
                if fast_mode:initial_cost+=current
                for i in range(n):original[i]=x[atoms[i]];best[i]=original[i]
                movement,largest,model=candidate_metrics(x,atoms,packing_origin,target);best_overlap=current
                if current<1e-8 and not poor:continue
                best_cost=100*current+2*model+(10. if poor else 0.)
                distances=np.empty(nv)
                for v in range(nv):
                    distance=0.
                    for chi in range(nchi):
                        period=periods[start+chi];delta=centres[vp[residue]+v*nchi+chi]-angles[chi];delta-=period*math.floor(delta/period+.5);distance+=delta*delta
                    distances[v]=distance
                order=np.argsort(distances)
                for candidate in range(min(nv,1 if fast_mode else 3)):
                    v=order[candidate]
                    fraction=1.
                    if poor:
                        lo=0.;hi=1.;trial=np.empty(4)
                        for iteration in range(9):
                            fraction=.5*(lo+hi)
                            for chi in range(nchi):
                                period=periods[start+chi];delta=centres[vp[residue]+v*nchi+chi]-angles[chi];delta-=period*math.floor(delta/period+.5)
                                trial[chi]=angles[chi]+fraction*delta
                            if rotamer_score(family,trial,metadata,table_periods,grids)>=.0035:hi=fraction
                            else:lo=fraction
                        fraction=hi
                    for i in range(n):x[atoms[i]]=original[i]
                    for chi in range(nchi):
                        index=start+chi;period=periods[index];delta=centres[vp[residue]+v*nchi+chi]-angles[chi];delta-=period*math.floor(delta/period+.5)
                        rotate_chi(x,ci[index],mi[mp[index]:mp[index+1]],angles[chi]+fraction*delta)
                    movement,largest,model=candidate_metrics(x,atoms,packing_origin,target)
                    if movement>max_movement*max_movement or largest>4.:continue
                    overlap=packing_cost(x,atoms,owner,radii,excluded,origin,dimensions,head,next_);cost=100*overlap+2*model
                    if ((poor and overlap<=current+1e-8)or overlap<current-1e-8)and cost<best_cost:
                        best_overlap=overlap;best_cost=cost
                        for i in range(n):best[i]=x[atoms[i]]
                for chi in range(0 if fast_mode else nchi):
                    for i in range(n):x[atoms[i]]=best[i];base[i]=best[i]
                    index=start+chi;ids=ci[index];angle=torsion_value(x,ids[0],ids[1],ids[2],ids[3])
                    for sign in(-1.,1.):
                        for size in(.0872664626,.1745329252):
                            for i in range(n):x[atoms[i]]=base[i]
                            rotate_chi(x,ids,mi[mp[index]:mp[index+1]],angle+sign*size)
                            trial=np.empty(4)
                            for d in range(nchi):
                                row=ci[start+d];trial[d]=torsion_value(x,row[0],row[1],row[2],row[3])
                            if rotamer_score(families[residue],trial,metadata,table_periods,grids)<.0035:continue
                            movement,largest,model=candidate_metrics(x,atoms,packing_origin,target)
                            if movement>max_movement*max_movement or largest>4.:continue
                            overlap=packing_cost(x,atoms,owner,radii,excluded,origin,dimensions,head,next_);cost=100*overlap+2*model
                            if overlap<best_overlap-1e-8 and cost<best_cost:
                                best_overlap=overlap;best_cost=cost
                                for i in range(n):best[i]=x[atoms[i]]
                for i in range(n):x[atoms[i]]=best[i]
                if fast_mode:selected_final_cost+=best_overlap
                moved=False
                for i in range(n):
                    for d in range(3):
                        if abs(best[i,d]-original[i,d])>1e-10:moved=True
                if moved:
                    changed[residue]=1
                    for atom in atoms:
                        location=cell[atom]
                        if previous[atom]>=0:next_[previous[atom]]=next_[atom]
                        else:head[location]=next_[atom]
                        if next_[atom]>=0:previous[next_[atom]]=previous[atom]
                        location=grid_location(x[atom],origin,nx,ny,nz);cell[atom]=location;next_[atom]=head[location];previous[atom]=-1
                        if head[location]>=0:previous[head[location]]=atom
                        head[location]=atom
        final_cost=0.;largest_move=0.;largest_residue=0.
        for residue in range(len(classes)):
            atoms=ri[rp[residue]:rp[residue+1]]
            if len(atoms)and(not fast_mode or changed[residue]):
                if not fast_mode:final_cost+=packing_cost(x,atoms,owner,radii,excluded,origin,dimensions,head,next_,True)
                movement,largest,model=candidate_metrics(x,atoms,packing_origin,target)
                largest_move=max(largest_move,math.sqrt(largest));largest_residue=max(largest_residue,math.sqrt(movement))
        if fast_mode:final_cost=selected_final_cost
        reports[frame,0]=np.sum(changed);reports[frame,1]=initial_cost;reports[frame,2]=final_cost;reports[frame,3]=largest_residue;reports[frame,4]=largest_move
    return output,reports
