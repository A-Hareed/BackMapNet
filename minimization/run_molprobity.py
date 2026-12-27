"""Official CCTBX checks for minimisation contact preparation and final output.

Heavy coordinates are not refined, and source files are hash-verified unchanged.
"""
from pathlib import Path
import os,sys,argparse,hashlib,json,io,time,signal,faulthandler,shutil
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
import validation_support as m
from iotbx.cli_parser import CCTBXParser
from mmtbx.programs.clashscore2 import Program

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--label',default='model');ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--result-dir',type=Path,required=True);a=ap.parse_args()
    source=a.source;folder=a.result_dir
    folder.mkdir(parents=True,exist_ok=True)
    if(folder/'summary.json').exists():raise FileExistsError(folder/'summary.json')
    started=time.perf_counter();digest=hashlib.sha256(source.read_bytes()).hexdigest()
    lines,identities=m.heavy_atoms(source);heavy=folder/'normalised.heavy.pdb';heavy.write_text(''.join(lines))
    if not identities:raise ValueError('No heavy atoms')
    settings=dict(outlier_sigma=4.,CDL=True,hydrogens_regenerated_for_clashscore=True,nuclear=False,
        sidechain_flips=False,clash_engine='CCTBX Reduce2/Probe2',reference_tables='Top8000, official rlabduke/reference_data')
    version=m.importlib.metadata.version('cctbx-base')
    result=dict(label=a.label,source=str(source),source_sha256=digest,heavy_atoms=len(identities),
        cctbx_version=version,settings=settings,components={},cache_reused=False)
    def save():
        result['elapsed_seconds']=time.perf_counter()-started
        temporary=folder/'summary.tmp';temporary.write_text(json.dumps(result,indent=2)+'\n');os.replace(temporary,folder/'summary.json')
    model=m.manager(model_input=m.pdb.input(file_name=str(heavy)),log=m.null_out());model.set_stop_for_unknowns(False)
    params=m.manager.get_default_pdb_interpretation_params()
    params.pdb_interpretation.allow_polymer_cross_special_position=True
    params.pdb_interpretation.flip_symmetric_amino_acids=False
    params.pdb_interpretation.clash_guard.nonbonded_distance_threshold=None
    params.pdb_interpretation.restraints_library.cdl=True
    model.process(make_restraints=True,pdb_interpretation_params=params)
    h=model.get_hierarchy();h.atoms().reset_i_seq();rm=model.get_restraints_manager();xrs=model.get_xray_structure()
    energies=rm.energies_sites(sites_cart=xrs.sites_cart(),compute_gradients=False).geometry
    chir=m.chiralities(pdb_atoms=h.atoms(),sites_cart=xrs.sites_cart(),energies_sites=energies,
        restraint_proxies=rm.geometry.chirality_proxies,unit_cell=xrs.unit_cell(),ignore_hd=True,
        sigma_cutoff=4.,outliers_only=True,use_segids_in_place_of_chainids=False)
    result['components']['chirality']=m.summary(chir)
    (folder/'chirality.json').write_text(chir.as_JSON()+'\n')
    geo=m.mp_validate_bonds(pdb_hierarchy=h,geometry_restraints_manager=rm.geometry,outliers_only=True)
    (folder/'bond_angle_geometry.json').write_text(geo.as_JSON()+'\n')
    result['components']['bonds']=m.geometry_summary(geo.bonds);result['components']['angles']=m.geometry_summary(geo.angles)
    save();print(a.label,'geometry complete',flush=True)
    for name,cls in [('ramachandran',m.ramalyze),('rotamers',m.rotalyze),('Cbeta_deviations',m.cbetadev),('peptide_omega',m.omegalyze)]:
        kwargs=dict(pdb_hierarchy=h,nontrans_only=False)if name=='peptide_omega'else dict(pdb_hierarchy=h,outliers_only=False,out=io.StringIO(),quiet=True)
        obj=cls(**kwargs);(folder/(name+'.json')).write_text(obj.as_JSON()+'\n');result['components'][name]=m.summary(obj)
        save();print(a.label,name,'complete',flush=True)
    def deadline(signum,frame):raise TimeoutError('Clashscore exceeded the 900 second offline budget')
    signal.signal(signal.SIGALRM,deadline);signal.alarm(900)
    start=time.perf_counter()
    with(folder/'clash_trace.log').open('w')as trace:
        faulthandler.dump_traceback_later(120,repeat=True,file=trace)
        try:
            args=[str(heavy),'fast=True','condensed_probe=True','keep_hydrogens=False','do_flips=False','nuclear=False','verbose=False']
            parser=CCTBXParser(program_class=Program,logger=m.null_out());parser.parse_args(args)
            task=Program(parser.data_manager,parser.working_phil.extract(),logger=m.null_out());task.validate();task.run()
            clashes=task.results;pm=clashes.probe_clashscore_manager
            result['components']['clashes']=dict(clashscore=float(clashes.get_clashscore()),num_clashes=int(pm.n_clashes),
                atoms_including_hydrogens=int(pm.n_atoms),mode='Official score-only condensed Probe2; manager counts used')
            result['MolProbity_score']=float(m.molprobity_score(clashes.get_clashscore(),result['components']['rotamers']['outlier_percentage'],result['components']['ramachandran']['favored_percentage']))
        except Exception as exc:
            result['components']['clashes']=dict(status='ERROR',error=str(exc));result['MolProbity_score']=None;raise
        finally:
            faulthandler.cancel_dump_traceback_later();signal.alarm(0);result['clash_seconds']=time.perf_counter()-start
            assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
            result['source_unchanged']=True;save()
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
