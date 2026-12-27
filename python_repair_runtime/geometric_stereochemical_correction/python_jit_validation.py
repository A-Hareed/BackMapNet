"""Independent typed geometric screens on rounded coordinates, in Python."""
import math
import numpy as np
from python_jit_geometry import njit,prange,torsion_value,rama_values,rama_density,ideal_cb,cb_direction,rotamer_score
from python_jit_fast_sidechain import volume_scalar,cb_scalar,cb_direction_scalar

@njit(cache=True,parallel=True)
def screen_batch(raw,coordinates,centres,signs,pseudo,magnitudes,peptides,rama,cb_ids,cb_classes,rot_ids,rot_families,rot_ndim,rot_tables,bonds,lengths):
    rows,tables,cutoffs=rama;metadata,periods,grids=rot_tables
    # swaps, tetrahedral, pseudo changes, twists, rama bad/total, CB bad/max,
    # rotamer bad/total, bonds >0.1/max error, max atom displacement.
    reports=np.zeros((len(coordinates),13))
    for frame in prange(len(coordinates)):
        x=coordinates[frame];original=raw[frame]
        for k in range(len(centres)):
            v=volume_scalar(x,centres[k]);before=volume_scalar(original,centres[k])
            if not pseudo[k]and signs[k]*v<=.25:reports[frame,0]+=1
            if abs(abs(v)-magnitudes[k])>.6:reports[frame,1]+=1
            if pseudo[k]and before*v<=0:reports[frame,2]+=1
        for ids in peptides:
            v=abs(torsion_value(x,ids[0],ids[1],ids[2],ids[3]))
            if math.pi/6<v<5*math.pi/6:reports[frame,3]+=1
        for row in rows:
            p,s,kind=rama_values(x,row)
            if rama_density(tables,kind,p,s)<cutoffs[kind]:reports[frame,4]+=1
        reports[frame,5]=len(rows)
        for k in range(len(cb_ids)):
            ids=cb_ids[k];kind=cb_classes[k]
            if kind==3:
                a=cb_direction_scalar(x,ids[0],ids[2],ids[1],112.2,115.1);b=cb_direction_scalar(x,ids[2],ids[0],ids[1],103.,-120.7)
                ux=a[0]+b[0];uy=a[1]+b[1];uz=a[2]+b[2];scale=1.530/max(math.sqrt(ux*ux+uy*uy+uz*uz),1e-12)
                ex=x[ids[1],0]+scale*ux;ey=x[ids[1],1]+scale*uy;ez=x[ids[1],2]+scale*uz
            else:ex,ey,ez=cb_scalar(x,ids,kind)
            dx=x[ids[3],0]-ex;dy=x[ids[3],1]-ey;dz=x[ids[3],2]-ez;deviation=math.sqrt(dx*dx+dy*dy+dz*dz)
            reports[frame,7]=max(reports[frame,7],deviation)
            if deviation>=.25:reports[frame,6]+=1
        for residue in range(len(rot_ndim)):
            ndim=rot_ndim[residue]
            if ndim==0:continue
            angles=np.zeros(4)
            for k in range(ndim):
                ids=rot_ids[residue,k];angles[k]=torsion_value(x,ids[0],ids[1],ids[2],ids[3])
            score=rotamer_score(rot_families[residue],angles,metadata,periods,grids)
            if score<.003:reports[frame,8]+=1
            reports[frame,9]+=1
        for k in range(len(bonds)):
            a,b=bonds[k];dx=x[a,0]-x[b,0];dy=x[a,1]-x[b,1];dz=x[a,2]-x[b,2];error=abs(math.sqrt(dx*dx+dy*dy+dz*dz)-lengths[k]);reports[frame,11]=max(reports[frame,11],error)
            if error>.1:reports[frame,10]+=1
        for atom in range(len(x)):
            dx=x[atom,0]-original[atom,0];dy=x[atom,1]-original[atom,1];dz=x[atom,2]-original[atom,2];reports[frame,12]=max(reports[frame,12],math.sqrt(dx*dx+dy*dy+dz*dz))
    return reports
