"""Python/Numba correction after BackMapNet backbone/sidechain array assembly.

One prepared context serves all chunks. No subprocess pool, PDB roundtrip,
custom C++ extension, all-atom reference or molecular energy model is used.
"""
from pathlib import Path
import sys,time,json,hashlib
import numpy as np

def run_python_array_correction(coords_file,cg_sidechain,sequence_file,output,*,chain_lengths='',
        jobs=8,frame_spec='all',repair_root=None,filename_template='frame_BackMapNet_V3_{frame}.pdb',
        retry_list=None,max_sweeps=48,progress=True,chunk_size=128,include_unresolved_candidates=False,
        profile='local',cg_backbone=None,cg_sweeps=24,geometry_sweeps=4,packing_passes=1,bond_sweeps=None):
    from stereochemistry_array import load_coordinate_array,build_labels,select_retry_tasks
    from MakePDB_temp import parse_sequence,parse_chain_lengths,apply_chain_lengths,parse_frame_spec
    started=time.perf_counter()
    if bond_sweeps is None:bond_sweeps=16 if profile=='global-cg'else 0
    if cg_sidechain is None:raise ValueError('Python CG-ring correction requires --cg-sidechain')
    if profile not in ('local','global-cg'):raise ValueError('Unknown Python correction profile')
    if profile=='global-cg'and cg_backbone is None:raise ValueError('Global CG correction requires --cg-backbone')
    if cg_sweeps<8:raise ValueError('Global CG sweeps must be >=8')
    if not 0<=geometry_sweeps<=16 or not 0<=packing_passes<=2:raise ValueError('Invalid geometry/packing budget')
    if not 0<=bond_sweeps<=64:raise ValueError('Bond sweeps must be 0..64')
    if bond_sweeps and profile!='global-cg':raise ValueError('Centroid-preserving bond cleanup requires global-cg')
    if jobs<1 or max_sweeps<1 or chunk_size<1:raise ValueError('Positive thread, chunk and sweep budgets required')
    sys.path.insert(0,str(Path(repair_root)/'geometric_stereochemical_correction'))
    from numba_prediction_repair import NumbaPredictionRepair,f,QUALITY_COLUMNS
    from python_jit_local import PythonLocalProjection
    raw_path=Path(coords_file).resolve();cg_path=Path(cg_sidechain).resolve();seq_path=Path(sequence_file).resolve();output=Path(output).resolve()
    files=dict(output=output,manifest=output.with_suffix('.manifest.jsonl'),summary=output.with_suffix('.summary.json'),
        deferred=output.with_suffix('.deferred_frames.txt'),accepted=output.with_suffix('.accepted_frames.txt'),
        export_frames=output.with_suffix('.export_frames.txt'),needs_minimization=output.with_suffix('.needs_minimization.txt'),
        retried=output.with_suffix('.retried_frames.txt'))
    bb_path=Path(cg_backbone).resolve()if profile=='global-cg'else None
    protected={raw_path,cg_path,seq_path}
    if bb_path is not None:protected.add(bb_path)
    if retry_list is not None:protected.add(Path(retry_list).resolve())
    for path in files.values():
        if path in protected:raise ValueError('Output would overwrite an input')
        if path.exists():raise FileExistsError(path)
    raw=load_coordinate_array(raw_path,'Combined prediction');cg=load_coordinate_array(cg_path,'CG sidechain')
    bb=load_coordinate_array(bb_path,'CG backbone')if bb_path is not None else None
    if bb is not None and len(bb)!=len(raw):raise ValueError('Prediction/CG backbone frame count mismatch')
    if len(raw)!=len(cg):raise ValueError('Prediction/CG frame count mismatch')
    chains=apply_chain_lengths(parse_sequence(seq_path),parse_chain_lengths(chain_lengths));labels=build_labels(chains,f.atom_name)
    if raw.shape[1]!=len(labels)*3:raise ValueError('Prediction coordinate width does not match sequence atom order')
    indices=parse_frame_spec(frame_spec,len(raw));tasks=[(index,filename_template.format(frame=index,i=i))for i,index in enumerate(indices)]
    if not tasks or len({i for i,_ in tasks})!=len(tasks)or len({n for _,n in tasks})!=len(tasks):raise ValueError('Empty or duplicate frame selection/names')
    tasks,retry_provenance=select_retry_tasks(tasks,retry_list)
    output.parent.mkdir(parents=True,exist_ok=True)
    if not tasks:
        result=dict(status='NO_WORK',frames=0,backend='global-cg'if profile=='global-cg'else'python',targeted_stereo_passed=0,deferred_or_failed=0,status_counts={},output=None,retry_list=retry_provenance,summary=str(files['summary']))
        files['summary'].write_text(json.dumps(result,indent=2)+'\n');return result
    model=f.Model(labels,np.asarray(raw[tasks[0][0]],float).reshape(-1,3),[],[],0,'',())
    context=NumbaPredictionRepair(model,jobs=jobs)
    if profile=='global-cg':
        from python_jit_global import PythonGlobalCGProjection
        worker=PythonGlobalCGProjection(context)
    else:worker=PythonLocalProjection(context)
    def correct(selection):
        extra=dict(cg_sweeps=cg_sweeps,geometry_sweeps=geometry_sweeps,packing_passes=packing_passes,bond_sweeps=bond_sweeps)if profile=='global-cg'else{}
        return worker.correct_batch(raw[selection],bb[selection]if bb is not None else None,cg[selection],
            output_dtype='float32',max_sweeps=max_sweeps,**extra)
    warm=time.perf_counter();i=tasks[0][0];correct(slice(i,i+1));warmup=time.perf_counter()-warm
    measured=time.perf_counter();saved=np.lib.format.open_memmap(output,mode='w+',dtype='float32',shape=raw.shape);saved[:]=np.nan
    accepted=[];deferred=[];exported=[];retried=[];review=[];cleanup_selected=0;bond_selected=0;bond_retried=0;last_update=measured;compute=0.
    with files['manifest'].open('x')as manifest:
        for offset in range(0,len(tasks),chunk_size):
            chunk=tasks[offset:offset+chunk_size];ids=[i for i,_ in chunk];selection=slice(ids[0],ids[-1]+1)if ids==list(range(ids[0],ids[-1]+1))else ids
            data=raw[selection];out,report=correct(selection);compute+=report['total_seconds']
            for row,(frame,name)in enumerate(chunk):
                passed=report['local_passed'][row]
                written=passed or include_unresolved_candidates
                if written:
                    if not np.isfinite(out[row]).all():raise ValueError(f'Nonfinite corrected candidate for frame {frame}')
                    saved[frame]=out[row].ravel();exported.append(frame)
                if passed:accepted.append(frame)
                else:deferred.append((frame,name))
                record=dict(frame=frame,name=name,status='TARGETED_STEREO_PASSED'if passed else'DEFERRED',
                    targeted_stereo_checks_passed=passed,output_row_written=written,full_geometry_assessed=False,
                    needs_minimization=not passed,coordinate_source='attempted_correction',
                    reference_used=False,energy_minimization=False,custom_Cpp=False,
                    sweeps=int(report['local_metrics'][row][1]),max_protected_bond_error_increase_A=report['local_metrics'][row][2],
                    quality=dict(zip(QUALITY_COLUMNS,report['quality'][row])),
                    input_coordinates_sha256=hashlib.sha256(np.asarray(data[row],dtype='<f8').tobytes()).hexdigest())
                # Targeted stereo acceptance is not whole-structure acceptance.
                # Keep candidate export while logging residual internal flags.
                q=report['quality'][row];reasons=[]
                if not passed:reasons.append('targeted_stereo')
                if q[10]>0:reasons.append('bond_geometry')
                if q[6]>0:reasons.append('Cbeta_geometry')
                if q[9]>0 and q[8]/q[9]>.003:reasons.append('rotamers')
                if q[5]>0 and q[4]/q[5]>.04:reasons.append('Ramachandran')
                record['review_reasons']=reasons;record['needs_minimization']=bool(reasons)
                record['internal_geometry_screened']=True
                if reasons:review.append(name)
                record['profile']=profile
                if profile=='global-cg':
                    record['cg_backbone_centroid_RMS_A'],record['cg_sidechain_centroid_RMS_A']=report['cg_centroid_RMS_A'][row]
                    record['CG_backbone_used']=True;record['global_cg_sweeps']=cg_sweeps
                    record['global_cg_sweeps_used']=report['cg_sweeps_per_frame'][row]
                    record['bounded_CG_retry']=row in report['retried_rows']
                    record['geometry_sweeps']=geometry_sweeps;record['packing_passes']=packing_passes
                    record['geometry_cleanup_selected']=report['geometry_cleanup_selected'][row]
                    record['geometry_cleanup_reason']=report['geometry_cleanup_reasons'][row]
                    if record['geometry_cleanup_selected']:cleanup_selected+=1
                    record['bond_sweeps']=bond_sweeps
                    record['bond_cleanup_selected']=report['bond_cleanup_selected'][row]
                    record['bond_cleanup_reason']=report['bond_cleanup_reasons'][row]
                    if record['bond_cleanup_selected']:bond_selected+=1
                    record['bond_cleanup_bounded_angle_retry']=report['bond_cleanup_retried'][row]
                    record['bond_cleanup_angle_passes']=report['bond_cleanup_angle_passes_per_frame'][row]
                    if record['bond_cleanup_bounded_angle_retry']:bond_retried+=1
                    if bond_sweeps:
                        record['bond_cleanup_movement_RMS_A']=report['bond_cleanup_movement_RMS_A'][row]
                        record['bond_geometry_before']=dict(zip(report['geometry_count_columns'],report['bond_geometry_before'][row]))
                        record['bond_geometry_after_attempt']=dict(zip(report['geometry_count_columns'],report['bond_geometry_after_attempt'][row]))
                    if report['geometry_final']:
                        geom=report['geometry_final'][row]
                        record['geometry_counts']=dict(zip(report['geometry_count_columns'],geom))
                        if geom[3]>0 and 'angle_geometry'not in reasons:
                            reasons.append('angle_geometry');record['needs_minimization']=True
                            if name not in review:review.append(name)
                    if record['bounded_CG_retry']:retried.append(name)
                if written:record['output_coordinates_sha256']=hashlib.sha256(np.asarray(out[row],dtype='<f8').ravel().tobytes()).hexdigest()
                manifest.write(json.dumps(record,separators=(',',':'))+'\n')
            now=time.perf_counter()
            if progress and now-last_update>=10:print(json.dumps(dict(processed=offset+len(chunk),total=len(tasks),accepted=len(accepted),deferred=len(deferred))),flush=True);last_update=now
    saved.flush();del saved
    files['accepted'].write_text(''.join(f'{i}\n'for i in sorted(accepted)));files['deferred'].write_text(''.join(name+'\n'for _,name in deferred))
    files['export_frames'].write_text(''.join(f'{i}\n'for i in exported))
    files['needs_minimization'].write_text(''.join(name+'\n'for name in review))
    files['retried'].write_text(''.join(name+'\n'for name in retried))
    elapsed=time.perf_counter()-measured;total=time.perf_counter()-started
    result=dict(frames=len(tasks),workers=jobs,backend='global-cg'if profile=='global-cg'else'python',profile=profile,targeted_stereo_passed=len(accepted),deferred_or_failed=len(deferred),
        status_counts={'TARGETED_STEREO_PASSED':len(accepted),'DEFERRED':len(deferred)},total_seconds=total,
        attempted_frames_per_second=len(tasks)/total,accepted_frames_per_second=len(accepted)/total,
        measured_with_output_seconds=elapsed,warmed_accepted_frames_per_second=len(accepted)/elapsed,
        correction_and_screen_seconds=compute,warmup_seconds=warmup,output_dtype='float32',coordinate_array_shape=list(raw.shape),
        incomplete_rows=('Requested unresolved rows retain attempted corrected coordinates; unrequested rows remain NaN'if include_unresolved_candidates else'NaN; never eligible for PDB export'),
        include_unresolved_candidates=include_unresolved_candidates,frames_for_PDB_export=len(exported),
        unresolved_corrected_candidates_written=len(deferred)if include_unresolved_candidates else 0,
        max_local_sweeps=max_sweeps,chunk_size=chunk_size,
        CG_coordinates_used=True,CG_sidechain_rings_used=True,CG_backbone_used=profile=='global-cg',global_matrix_solve=False,
        global_CG_fitting=profile=='global-cg',global_cg_sweeps=cg_sweeps if profile=='global-cg'else None,
        retried_frame_count=len(retried),
        geometry_review_frames=len(review),geometry_cleanup_selected=cleanup_selected,
        bond_sweeps=bond_sweeps if profile=='global-cg'else 0,bond_cleanup_selected=bond_selected,bond_cleanup_retried=bond_retried,
        geometry_sweeps=geometry_sweeps if profile=='global-cg'else 0,packing_passes=packing_passes if profile=='global-cg'else 0,
        same_objective_as_sparse_global_solver=False,
        reference_used=False,energy_minimization=False,custom_Cpp=False,full_structural_acceptance=False,
        scope=('Whole-protein CG/ideal-fragment consensus, bounded optional geometry/rotamer/contact polish, original-target stereo and sound-bond safeguard; full MolProbity remains offline'
            if profile=='global-cg'else'CG ring/ALA seed, local stereo and sound-bond safeguard; broad geometry remains for later review/refinement'),
        source_coordinates=str(raw_path),cg_sidechain=str(cg_path),cg_backbone=str(bb_path)if bb_path is not None else None,sequence_file=str(seq_path),repair_root=str(repair_root),retry_list=retry_provenance,
        **{name:str(path)for name,path in files.items()})
    files['summary'].write_text(json.dumps(result,indent=2)+'\n');return result
