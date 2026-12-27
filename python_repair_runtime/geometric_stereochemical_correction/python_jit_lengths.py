import math
import numpy as np
from python_jit_geometry import njit,prange


def prepare_lengths(bonds,gp,gi,gw,mobile,atoms):
    gp=np.asarray(gp);gi=np.asarray(gi);gw=np.asarray(gw);mobile=np.asarray(mobile)
    bonds=np.asarray(bonds)
    if (atoms<1 or gp.ndim!=1 or len(gp)<1 or gp[0]!=0 or gp[-1]!=len(gi)
            or np.any(np.diff(gp)<0) or gi.ndim!=1 or gw.shape!=gi.shape
            or mobile.shape!=(atoms,) or bonds.ndim!=2 or bonds.shape[1]!=2):
        raise ValueError('Invalid bond projection topology or group dimensions')
    if (not np.issubdtype(gi.dtype,np.integer) or not np.issubdtype(gp.dtype,np.integer)
            or not np.issubdtype(bonds.dtype,np.integer) or np.any(gi<0) or np.any(gi>=atoms)
            or np.any(bonds<0) or np.any(bonds>=atoms) or len(np.unique(gi))!=len(gi)):
        raise ValueError('Bond projection requires valid indices and disjoint CG groups')
    if not np.isfinite(gw).all()or not np.isfinite(mobile).all()or np.any(gw<0)or np.any(mobile<0):
        raise ValueError('Bond projection weights and mobility must be finite and nonnegative')
    owners=np.full(atoms,-1,np.int64);weights=np.zeros(atoms);denoms=np.zeros(len(gp)-1)
    for group in range(len(gp)-1):
        ids=gi[gp[group]:gp[group+1]];ws=gw[gp[group]:gp[group+1]]
        if len(ids)==0 or not np.isclose(ws.sum(),1.,rtol=0.,atol=1e-8):
            raise ValueError('Each CG group requires weights summing to one')
        owners[ids]=group;weights[ids]=ws;denoms[group]=np.dot(mobile[ids],ws*ws)
    ptr=[0];ids=[];coeff=[];den=[];largest=[]
    for a,b in bonds:
        ga,gb=owners[a],owners[b]
        values={}
        for group in ({int(ga),int(gb)}-{-1}):
            lam=(mobile[a]*weights[a]if ga==group else 0.)-(mobile[b]*weights[b]if gb==group else 0.)
            d=max(denoms[group],1e-24)
            for k in range(gp[group],gp[group+1]):
                atom=gi[k]
                values[int(atom)]=(mobile[a]if atom==a else -mobile[b]if atom==b else 0.)-mobile[atom]*gw[k]*lam/d
        if ga<0:values[int(a)]=mobile[a]
        if gb<0:values[int(b)]=-mobile[b]
        denominator=values.get(int(a),0.)-values.get(int(b),0.)
        if denominator<1e-15:values={};denominator=0.
        for atom,value in values.items():
            if abs(value)>1e-15:ids.append(atom);coeff.append(value)
        ptr.append(len(ids));den.append(denominator);largest.append(max([abs(v)for v in values.values()]or[0.]))
    return(np.array(ptr,np.int64),np.array(ids,np.int64),np.array(coeff),np.array(den),np.array(largest))


@njit(cache=True,parallel=True)
def fit_lengths(coordinates,bonds,lengths,rows,passes=16,band=.025,max_step=.1):
    ptr,ids,coeff,denoms,maxcoeff=rows;out=coordinates.copy()
    for frame in prange(len(out)):
        x=out[frame]
        for sweep in range(passes):
            for k in range(len(bonds)):
                row=k if sweep%2==0 else len(bonds)-1-k
                if denoms[row]<=0:continue
                a,b=bonds[row];dx=x[a,0]-x[b,0];dy=x[a,1]-x[b,1];dz=x[a,2]-x[b,2]
                distance=math.sqrt(dx*dx+dy*dy+dz*dz)
                if distance<1e-12:continue
                error=distance-lengths[row]
                if abs(error)<=band:continue
                error-=math.copysign(band,error)
                alpha=-error/denoms[row]
                alpha*=min(1.,max_step/max(abs(alpha)*maxcoeff[row],1e-24));alpha/=distance
                for at in range(ptr[row],ptr[row+1]):
                    atom=ids[at];step=alpha*coeff[at]
                    x[atom,0]+=step*dx;x[atom,1]+=step*dy;x[atom,2]+=step*dz
    return out
