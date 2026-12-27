"""Python handling of proline ring closure and fixed disulfide sulfur atoms."""
import math
import numpy as np
from python_jit_geometry import njit,prange,ideal_cb,cb_direction,torsion_value

@njit(cache=True,parallel=True)
def special_batch(coordinates,anchors,proline_ids,proline_templates,cysteine_ids,cysteine_lengths):
    output=coordinates.copy();reports=np.zeros((len(output),2))
    for frame in prange(len(output)):
        x=output[frame];target=anchors[frame]
        for row in range(len(proline_ids)):
            ids=proline_ids[row];n=x[ids[0]].copy();ca=x[ids[1]].copy();c=x[ids[5]].copy()
            direction=cb_direction(n,c,ca,112.2,115.1)+cb_direction(c,n,ca,103.,-120.7)
            cb=ca+1.530*direction/max(math.sqrt(np.dot(direction,direction)),1e-12);x[ids[2]]=cb
            observed=torsion_value(target,ids[0],ids[1],ids[2],ids[3]);reference=torsion_value(proline_templates[0],0,1,2,3)
            source=proline_templates[0]if observed*reference>=0 else proline_templates[1]
            a=np.empty((3,3));b=np.empty((3,3))
            for i in range(3):a[i]=source[i];b[i]=x[ids[i]]
            ac=np.zeros(3);bc=np.zeros(3)
            for i in range(3):ac+=a[i]/3;bc+=b[i]/3
            covariance=(a-ac).T@(b-bc);u,s,vt=np.linalg.svd(covariance);sign=np.linalg.det(u@vt)
            for i in range(3):u[i,2]*=sign
            rotation=u@vt
            for i in range(3,5):x[ids[i]]=(source[i]-ac)@rotation+bc
        for row in range(len(cysteine_ids)):
            ids=cysteine_ids[row];ca=x[ids[1]].copy();sg=x[ids[4]].copy();ideal=ideal_cb(x,ids[:4],0)
            axis=sg-ca;length=max(math.sqrt(np.dot(axis,axis)),1e-12);axis/=length
            left=cysteine_lengths[row,0];right=cysteine_lengths[row,1]
            along=(left*left-right*right+length*length)/(2*length);radius2=left*left-along*along
            if radius2<0:
                reports[frame,0]+=1;continue
            normal=ideal-ca-along*axis;normal-=np.dot(normal,axis)*axis;normal/=max(math.sqrt(np.dot(normal,normal)),1e-12)
            point=ca+along*axis+math.sqrt(radius2)*normal;delta=ideal-point;deviation=math.sqrt(np.dot(delta,delta))
            # Balance two finite geometric tolerances instead of requiring an
            # exact SG bond at the expense of a Cbeta deviation outlier.
            if deviation>.23:
                candidate=point+delta*((deviation-.23)/deviation)
                ca_error=abs(math.sqrt(np.dot(candidate-ca,candidate-ca))-left)
                sg_error=abs(math.sqrt(np.dot(candidate-sg,candidate-sg))-right)
                if ca_error<=.04 and sg_error<=.05:point=candidate
            x[ids[3]]=point
            reports[frame,1]=max(reports[frame,1],math.sqrt(np.dot(point-ideal,point-ideal)))
    return output,reports
