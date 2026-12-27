"""Python local connected-fragment closure around fixed cysteine sulfurs."""
import math
import numpy as np
from python_jit_geometry import njit,prange,fragment_fit,ideal_cb,torsion_value

@njit(cache=True,parallel=True)
def cysteine_closure_batch(coordinates,anchors,cysteines,lengths,data,passes=32):
    cases,ptr,ids,first,second,kinds,pro,confidence,mobile,member_ptr,members=data
    output=coordinates.copy();reports=np.zeros((len(output),2))
    for frame in prange(len(output)):
        x=output[frame];target=anchors[frame];matrix=np.empty((4,4));vectors=np.empty((4,4));cov=np.empty((3,3));q=np.empty(4)
        for case in range(len(member_ptr)-1):
            needed=False
            for k in range(member_ptr[case],member_ptr[case+1]):
                index=members[k];cb=cysteines[index,3];ideal=ideal_cb(x,cysteines[index,:4],0);delta=x[cb]-ideal;deviation=math.sqrt(np.dot(delta,delta))
                ca_error=abs(math.sqrt(np.dot(x[cb]-x[cysteines[index,1]],x[cb]-x[cysteines[index,1]]))-lengths[index,0])
                sg_error=abs(math.sqrt(np.dot(x[cb]-x[cysteines[index,4]],x[cb]-x[cysteines[index,4]]))-lengths[index,1])
                if deviation>=.15 or ca_error>=.03 or sg_error>=.03:needed=True
            if not needed:continue
            reports[frame,0]+=1;variants=np.zeros(cases[case+1]-cases[case],np.int8)
            for k in range(cases[case],cases[case+1]):
                if kinds[k]==1:
                    row=ids[ptr[k]:ptr[k+1]];omega=torsion_value(target,row[0],row[1],row[2],row[3]);cis=abs(omega)<math.pi/6 or(pro[k]and abs(omega)<math.pi/2)
                    variants[k-cases[case]]=0 if cis else 1
            count=passes if member_ptr[case+1]-member_ptr[case]==1 else passes*3
            for iteration in range(count):
                for position in range(cases[case+1]-cases[case]):
                    k=cases[case]+(position if iteration%2==0 else cases[case+1]-cases[case]-1-position)
                    source=first[ptr[k]:ptr[k+1]]if variants[k-cases[case]]==0 else second[ptr[k]:ptr[k+1]]
                    fragment_fit(x,ids[ptr[k]:ptr[k+1]],source,confidence[case],mobile[case],matrix,vectors,cov,q)
                if(iteration+1)%8==0:
                    ready=True
                    for k in range(member_ptr[case],member_ptr[case+1]):
                        index=members[k];cb=cysteines[index,3];ideal=ideal_cb(x,cysteines[index,:4],0);delta=x[cb]-ideal
                        ca_delta=x[cb]-x[cysteines[index,1]];sg_delta=x[cb]-x[cysteines[index,4]]
                        if math.sqrt(np.dot(delta,delta))>=.15 or abs(math.sqrt(np.dot(ca_delta,ca_delta))-lengths[index,0])>=.03 or abs(math.sqrt(np.dot(sg_delta,sg_delta))-lengths[index,1])>=.03:ready=False
                    if ready:break
            for k in range(member_ptr[case],member_ptr[case+1]):
                index=members[k];cb=cysteines[index,3];ideal=ideal_cb(x,cysteines[index,:4],0);delta=x[cb]-ideal;reports[frame,1]=max(reports[frame,1],math.sqrt(np.dot(delta,delta)))
    return output,reports
