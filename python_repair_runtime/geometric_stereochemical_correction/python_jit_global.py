"""Bounded whole-protein CG consensus followed by original-target stereo checks.

CG centroid updates are closed-form minimum-motion projections for disjoint
mapping groups. Overlapping ideal fragments are fitted in alternating order.
This is not the sparse nonlinear least-squares objective of the older solver.
No molecular energy or all-atom reference enters this method.
"""
import time
import numpy as np
from python_jit_geometry import njit,prange
from python_jit_fast_body import fast_fragment_batch
from python_jit_local import local_batch,local_screen
from python_jit_seed import seed_batch
from python_jit_validation import screen_batch
from python_jit_geometry_polish import geometry_polish_batch,geometry_counts_batch,rama_guard_batch,contact_polish_batch
from python_jit_packing import packing_batch


@njit(cache=True,parallel=True)
def centroid_errors(x,cg,groups):
    gp,gi,gw,owners=groups
    errors=np.empty((len(x),len(gp)-1))
    for frame in prange(len(x)):
        for group in range(len(gp)-1):
            delta=np.zeros(3)
            for i in range(gp[group],gp[group+1]):
                for d in range(3):delta[d]+=gw[i]*x[frame,gi[i],d]
            for d in range(3):delta[d]-=cg[frame,group,d]
            errors[frame,group]=np.dot(delta,delta)
    return errors


class PythonGlobalCGProjection:
    def __init__(self,context):
        self.context=context
        p=context.geometry_problem;t=context.topology;known=~p.reference_angle_from_input
        self.polish_angles=np.ascontiguousarray(t.angle_triples[known],dtype=np.int64)
        self.polish_targets=np.ascontiguousarray(np.deg2rad(p.reference_angles[known]))
        self.polish_mobile=(~context.sg).astype(float)
        for i,label in enumerate(context.labels):
            if label[4]in {'N','CA','C','O','OXT'}:self.polish_mobile[i]*=.5
        self.contact_polar=np.array([label[4][0]in 'NO'for label in context.labels])
        adjacency=[set(row)for row in t.adjacency]
        # SG stays fixed. The chemical neighbourhood of plausible disulfides
        # is excluded from nonbonded projections along with ordinary 1..3
        # bond graph neighbours. This uses the prediction, never a reference.
        sg=np.flatnonzero(context.sg);xyz=p.original
        for position,a in enumerate(sg):
            for b in sg[position+1:]:
                if 1.6<np.linalg.norm(xyz[a]-xyz[b])<2.3:adjacency[a].add(b);adjacency[b].add(a)
        excluded=set()
        for a in range(len(adjacency)):
            near={a};edge={a}
            for depth in range(3):
                edge={b for atom in edge for b in adjacency[atom]}-near;near.update(edge)
            excluded.update(a*len(adjacency)+b for b in near if b>a)
        self.contact_excluded=np.array(sorted(excluded),np.int64)
        self.length_rows=None

    def _finish_lengths(self,raw,baseline,output_dtype,max_sweeps,bond_sweeps,angle_passes=1,allow_retry=True):
        from python_jit_lengths import prepare_lengths,fit_lengths
        start=time.perf_counter();c=self.context;t=c.topology;p=c.geometry_problem
        if self.length_rows is None:
            gp,gi,gw,_=c.group_data
            self.length_rows=prepare_lengths(t.bonds,gp,gi,gw,self.polish_mobile,len(c.labels))
        base=baseline.astype(np.float64)
        before=geometry_counts_batch(base,t.bonds,p.ideal_bonds,self.polish_angles,self.polish_targets)
        first_sweeps=(bond_sweeps+1)//2;last_sweeps=bond_sweeps//2
        candidate=fit_lengths(base,t.bonds,p.ideal_bonds,self.length_rows,first_sweeps,.025,.1)
        candidate=geometry_polish_batch(candidate,t.bonds,p.ideal_bonds,self.polish_angles,self.polish_targets,self.polish_mobile,angle_passes)
        if last_sweeps:
            candidate=fit_lengths(candidate,t.bonds,p.ideal_bonds,self.length_rows,last_sweeps,.025,.1)
        candidate,metrics=local_batch(raw,candidate,t.centres,t.signs,t.pseudo,c.validation_data[3],t.peptides,t.peptide_pro,
            t.bonds,p.ideal_bonds,(~c.sg).astype(float),max_sweeps)
        candidate=np.round(candidate,3).astype(output_dtype)
        quality=screen_batch(raw,candidate.astype(np.float64),*c.validation_data)
        original_quality=screen_batch(raw,raw,*c.validation_data)
        after=geometry_counts_batch(candidate.astype(np.float64),t.bonds,p.ideal_bonds,self.polish_angles,self.polish_targets)
        movement=np.sqrt(np.mean(np.sum((candidate-base)**2,axis=2),axis=1));selected=[];reasons=[]
        for i in range(len(raw)):
            why=[]
            if not metrics[i,0]or np.any(quality[i,:4]!=0):why.append('targeted_stereo_or_sound_bond_check')
            if after[i,0]>before[i,0]or after[i,1]>before[i,1]:why.append('bond_count_increase')
            if after[i,3]>before[i,3]:why.append('severe_angle_count_increase')
            if quality[i,6]>original_quality[i,6]or quality[i,8]>original_quality[i,8]:why.append('Cbeta_or_rotamer_budget')
            if quality[i,4]>max(original_quality[i,4],int(.04*quality[i,5])):why.append('Ramachandran_budget')
            if movement[i]>.25:why.append('bond_cleanup_movement_budget')
            selected.append(not why);reasons.append(','.join(why)if why else'accepted')
            if why:candidate[i]=baseline[i]
        report=dict(bond_cleanup_seconds=time.perf_counter()-start,bond_cleanup_selected=selected,
            bond_cleanup_reasons=reasons,bond_geometry_before=before.tolist(),bond_geometry_after_attempt=after.tolist(),
            bond_cleanup_movement_RMS_A=movement.tolist(),bond_cleanup_retried=[False]*len(raw),
            bond_cleanup_angle_passes_per_frame=[angle_passes]*len(raw))
        retry=np.array([i for i,why in enumerate(reasons)if why=='severe_angle_count_increase'],dtype=int)
        if allow_retry and len(retry):
            again,detail,extra=self._finish_lengths(raw[retry],baseline[retry],output_dtype,max_sweeps,bond_sweeps,angle_passes=2,allow_retry=False)
            for j,i in enumerate(retry):
                candidate[i]=again[j];metrics[i]=detail[j]
                for field in ('bond_cleanup_selected','bond_cleanup_reasons','bond_geometry_before','bond_geometry_after_attempt','bond_cleanup_movement_RMS_A','bond_cleanup_angle_passes_per_frame'):
                    report[field][i]=extra[field][j]
                report['bond_cleanup_retried'][i]=True
            report['bond_cleanup_seconds']=time.perf_counter()-start
        return candidate,metrics,report

    def _geometry_finish(self,raw,seed,output_dtype,max_sweeps,geometry_sweeps,packing_passes):
        start=time.perf_counter();c=self.context;t=c.topology
        baseline=np.round(seed,3).astype(output_dtype).astype(np.float64)
        # A body/CG intermediate has not yet passed the stereo finish. Use the
        # actual assembled prediction for Cbeta/rotamer/Rama non-regression;
        # bond/angle proposals are compared with the current CG body geometry.
        oldq=screen_batch(raw,raw,*c.validation_data)
        geom0=geometry_counts_batch(baseline,t.bonds,c.geometry_problem.ideal_bonds,self.polish_angles,self.polish_targets)
        candidate=seed
        if geometry_sweeps:
            candidate=geometry_polish_batch(candidate,t.bonds,c.geometry_problem.ideal_bonds,self.polish_angles,self.polish_targets,self.polish_mobile,geometry_sweeps)
        pack=np.zeros((len(raw),5));contact=np.zeros((len(raw),4))
        if packing_passes:
            candidate,pack=packing_batch(candidate,baseline,c.side_data,c.packing_owner,c.side.radii,c.side.excluded,packing_passes,.8,True,True)
            candidate,contact=contact_polish_batch(candidate,c.side.radii,self.contact_excluded,self.contact_polar,self.polish_mobile,4)
        candidate=rama_guard_batch(candidate,c.rama_data,3,.035)
        out,metrics=local_batch(raw,candidate,t.centres,t.signs,t.pseudo,c.validation_data[3],t.peptides,t.peptide_pro,
            t.bonds,c.geometry_problem.ideal_bonds,(~c.sg).astype(float),max_sweeps)
        out=np.round(out,3).astype(output_dtype);checked=out.astype(np.float64,copy=False)
        quality=screen_batch(raw,checked,*c.validation_data)
        geom1=geometry_counts_batch(checked,t.bonds,c.geometry_problem.ideal_bonds,self.polish_angles,self.polish_targets)
        selected=np.ones(len(raw),np.bool_);reasons=[]
        for i in range(len(raw)):
            why=[]
            if not metrics[i,0]or np.any(quality[i,:4]!=0):why.append('targeted_stereo_or_sound_bond_check')
            if quality[i,10]>oldq[i,10]or geom1[i,3]>geom0[i,3]:why.append('bond_or_angle_count_increase')
            if quality[i,6]>oldq[i,6]or quality[i,8]>oldq[i,8]:why.append('Cbeta_or_rotamer_count_increase')
            if quality[i,4]>max(oldq[i,4],int(.04*quality[i,5])):why.append('Ramachandran_budget')
            movement=float(np.sqrt(np.mean(np.sum((checked[i]-baseline[i])**2,axis=1))))
            if movement>.25:why.append('cleanup_movement_budget')
            selected[i]=not why;reasons.append(','.join(why)if why else'accepted')
        fallback=np.flatnonzero(~selected)
        if len(fallback):
            # Only rejected geometry proposals need the earlier stereo-only
            # finish. Both paths return corrected candidates, never raw input.
            earlier,detail=local_batch(raw[fallback],seed[fallback],t.centres,t.signs,t.pseudo,c.validation_data[3],t.peptides,t.peptide_pro,
                t.bonds,c.geometry_problem.ideal_bonds,(~c.sg).astype(float),max_sweeps)
            earlier=np.round(earlier,3).astype(output_dtype);out[fallback]=earlier;metrics[fallback]=detail
            quality[fallback]=screen_batch(raw[fallback],earlier.astype(np.float64),*c.validation_data)
        final_geometry=geom1.copy()
        if len(fallback):final_geometry[fallback]=geometry_counts_batch(out[fallback].astype(np.float64),t.bonds,c.geometry_problem.ideal_bonds,self.polish_angles,self.polish_targets)
        report=dict(geometry_cleanup_seconds=time.perf_counter()-start,geometry_cleanup_selected=selected.tolist(),
            geometry_cleanup_reasons=reasons,geometry_before=geom0.tolist(),geometry_after_attempt=geom1.tolist(),
            geometry_final=final_geometry.tolist(),packing_metrics=pack.tolist(),contact_metrics=contact.tolist(),cleanup_metrics=metrics.tolist())
        return out,metrics,quality,report

    def correct_batch(self,raw,bb,sc,output_dtype='float32',max_sweeps=48,cg_sweeps=24,allow_retry=True,geometry_sweeps=4,packing_passes=1,bond_sweeps=16):
        start=time.perf_counter();c=self.context;n=len(c.labels)
        raw=np.ascontiguousarray(raw,dtype=np.float64).reshape(-1,n,3)
        bb=np.ascontiguousarray(bb,dtype=np.float64).reshape(len(raw),-1,3)
        sc=np.ascontiguousarray(sc,dtype=np.float64).reshape(len(raw),-1,3)
        if bb.shape[1]!=len(c.side.classes)or sc.shape[1]!=c.seed.expected_sc:raise ValueError('CG bead shape mismatch')
        if cg_sweeps<8 or max_sweeps<1:raise ValueError('CG sweeps >=8 and stereo sweeps >=1 required')
        if not 0<=geometry_sweeps<=16 or not 0<=packing_passes<=2:raise ValueError('Geometry sweeps must be 0..16 and packing passes 0..2')
        if not 0<=bond_sweeps<=64:raise ValueError('Bond sweeps must be 0..64')
        if output_dtype not in ('float32','float64')or not all(np.isfinite(a).all()for a in (raw,bb,sc)):raise ValueError('Invalid coordinates or output dtype')
        # Rigid fragments already impose CA chirality and peptide orientation;
        # do not spend a separate local stereo pass before the global stage.
        initial=seed_batch(raw,sc,c.seed_data)
        seed_seconds=time.perf_counter()-start
        cg=np.ascontiguousarray(np.concatenate((bb,sc),axis=1)[:,c.cg_selection],dtype=np.float64)
        body_start=time.perf_counter()
        body=fast_fragment_batch(initial,cg,c.body_data,c.group_data,c.rama_data,(cg_sweeps,.3,.005,0.),16 if geometry_sweeps or packing_passes else 8)
        body_seconds=time.perf_counter()-body_start
        # Preserve all naming, cis/trans and sound-bond targets from the actual
        # original ML coordinates, never from a possibly inverted body update.
        finish_start=time.perf_counter();seed=seed_batch(body,sc,c.seed_data);t=c.topology
        cleanup=dict(geometry_cleanup_seconds=0.,geometry_cleanup_selected=[False]*len(raw),
            geometry_cleanup_reasons=['disabled']*len(raw),geometry_before=[],geometry_after_attempt=[],geometry_final=[],packing_metrics=[],contact_metrics=[],cleanup_metrics=[])
        if geometry_sweeps or packing_passes:
            out,metrics,quality,cleanup=self._geometry_finish(raw,seed,output_dtype,max_sweeps,geometry_sweeps,packing_passes)
        else:
            out,metrics=local_batch(raw,seed,t.centres,t.signs,t.pseudo,c.validation_data[3],t.peptides,t.peptide_pro,
                t.bonds,c.geometry_problem.ideal_bonds,(~c.sg).astype(float),max_sweeps)
            out=np.round(out,3).astype(output_dtype,copy=False)
            quality=screen_batch(raw,out.astype(np.float64,copy=False),*c.validation_data)
        bond_cleanup=dict(bond_cleanup_seconds=0.,bond_cleanup_selected=[False]*len(raw),
            bond_cleanup_reasons=['disabled']*len(raw),bond_geometry_before=[],bond_geometry_after_attempt=[],bond_cleanup_movement_RMS_A=[],
            bond_cleanup_retried=[False]*len(raw),bond_cleanup_angle_passes_per_frame=[0]*len(raw))
        if bond_sweeps:
            out,bond_metrics,bond_cleanup=self._finish_lengths(raw,out,output_dtype,max_sweeps,bond_sweeps)
            selected=np.asarray(bond_cleanup['bond_cleanup_selected'],bool)
            metrics[selected]=bond_metrics[selected]
            quality=screen_batch(raw,out.astype(np.float64),*c.validation_data)
            cleanup['geometry_final']=geometry_counts_batch(out.astype(np.float64),t.bonds,c.geometry_problem.ideal_bonds,self.polish_angles,self.polish_targets).tolist()
        stored=out.astype(np.float64,copy=False)
        passed=[]
        for i in range(len(raw)):
            lengths=np.linalg.norm(raw[i,t.bonds[:,0]]-raw[i,t.bonds[:,1]],axis=1)
            errors=np.abs(lengths-c.geometry_problem.ideal_bonds)
            passed.append(bool(local_screen(raw[i],stored[i],t.centres,t.signs,t.pseudo,c.validation_data[3],t.peptides,
                t.bonds,c.geometry_problem.ideal_bonds,errors<=.1,errors)))
            delivered=np.abs(np.linalg.norm(stored[i,t.bonds[:,0]]-stored[i,t.bonds[:,1]],axis=1)-c.geometry_problem.ideal_bonds)
            protected=errors<=.1
            metrics[i,2]=max(0.,float(np.max(delivered[protected]-errors[protected],initial=0.)))
        errors=centroid_errors(stored,cg,c.group_data)
        bb_mask=c.cg_selection<bb.shape[1]
        cg_metrics=np.stack((np.sqrt(errors[:,bb_mask].mean(1)),np.sqrt(errors[:,~bb_mask].mean(1))),axis=1)
        used=np.full(len(raw),cg_sweeps,dtype=int)
        failed=np.flatnonzero(~np.asarray(passed,bool));retried=[];retry_seconds=0.
        if allow_retry and cg_sweeps<64 and len(failed):
            # One deterministic bounded retry, only for unresolved rows. Every
            # retry starts from that row's original prediction and CG targets.
            before=time.perf_counter()
            retry,detail=self.correct_batch(raw[failed],bb[failed],sc[failed],output_dtype=output_dtype,
                max_sweeps=max_sweeps,cg_sweeps=64,allow_retry=False,geometry_sweeps=geometry_sweeps,packing_passes=packing_passes,bond_sweeps=bond_sweeps)
            out[failed]=retry;quality[failed]=np.asarray(detail['quality']);metrics[failed]=np.asarray(detail['local_metrics'])
            cg_metrics[failed]=np.asarray(detail['cg_centroid_RMS_A']);used[failed]=64
            for j,index in enumerate(failed):
                passed[index]=detail['local_passed'][j]
                for field in ('geometry_cleanup_selected','geometry_cleanup_reasons','geometry_before','geometry_after_attempt','geometry_final','packing_metrics','contact_metrics','cleanup_metrics'):
                    if cleanup[field]and detail[field]:cleanup[field][index]=detail[field][j]
                for field in ('bond_cleanup_selected','bond_cleanup_reasons','bond_geometry_before','bond_geometry_after_attempt','bond_cleanup_movement_RMS_A','bond_cleanup_retried','bond_cleanup_angle_passes_per_frame'):
                    if bond_cleanup[field]and detail[field]:bond_cleanup[field][index]=detail[field][j]
            cleanup['geometry_cleanup_seconds']+=detail['geometry_cleanup_seconds']
            bond_cleanup['bond_cleanup_seconds']+=detail['bond_cleanup_seconds']
            retried=failed.tolist();retry_seconds=time.perf_counter()-before
        return out,dict(total_seconds=time.perf_counter()-start,seed_seconds=seed_seconds,
            global_CG_seconds=body_seconds,final_local_seconds=time.perf_counter()-finish_start,
            profile='global-cg',CG_backbone_used=True,CG_sidechain_rings_used=True,global_CG_fitting=True,
            global_matrix_solve=False,global_method='Batched alternating ideal-fragment fits and closed-form CG centroid projections',
            same_objective_as_sparse_global_solver=False,original_input_stereo_targets_preserved=True,
            max_local_sweeps=max_sweeps,cg_sweeps=cg_sweeps,quality=quality.tolist(),local_passed=passed,
            local_metrics=metrics.tolist(),cg_centroid_RMS_A=cg_metrics.tolist(),
            cg_sweeps_per_frame=used.tolist(),retried_rows=retried,retry_seconds=retry_seconds,
            geometry_sweeps=geometry_sweeps,packing_passes=packing_passes,bond_sweeps=bond_sweeps,**cleanup,**bond_cleanup,
            bond_cleanup_angle_passes=1 if bond_sweeps else 0,
            bond_cleanup_scope='Length projections, joint geometry and stereo checks; final centres can move and official validation remains offline',
            exact_quaternion_interval=16 if geometry_sweeps or packing_passes else 8,
            contact_passes=4 if packing_passes else 0,
            packing_metric_scope='Tested poor-rotamer neighbourhoods before contact/stereo finish; not global clashscore',
            contact_metric_scope='Heavy-atom proxy at contact stage, before final stereo; not MolProbity',
            geometry_count_columns=['bonds_over_0p04_A','bonds_over_0p1_A','angles_over_4deg','angles_over_10deg'],
            cleanup_reference_used=False,cleanup_fused_with_stereo_finish=True,
            cleanup_quality_reference='Original assembled prediction for Cbeta/rotamer/Rama; CG body for bond/angle counts',
            cleanup_fallback='Stereo-only corrected CG candidate, never original uncorrected coordinates',
            custom_Cpp=False,reference_used=False,energy_minimization=False,output_dtype=output_dtype)
