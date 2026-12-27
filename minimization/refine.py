#*************************************************************************
#
#   Program:    BackMapNet
#   File:       refine.py
#   Function:   Builds the OpenMM system and minimises one structure
#
#*************************************************************************
from pathlib import Path
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
import sys,json,hashlib,argparse,time,itertools
import numpy as np
import openmm as mm
from openmm import app,unit
HERE=Path(__file__).resolve().parent
from common import ROOT,f,key,write_json
from numba_prediction_repair import NumbaPredictionRepair
from convergence import minimize_to_convergence,minimize_bounded

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--label',required=True);ap.add_argument('--seed',type=Path)
    ap.add_argument('--source',type=Path,required=True);ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--nonbonded-method',choices=['no-cutoff'],default='no-cutoff')
    ap.add_argument('--initial',type=Path,required=True);ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--probe-dir',type=Path);ap.add_argument('--bb-k',type=float,default=100000.)
    ap.add_argument('--profile',choices=['fast','full'],default='full')
    ap.add_argument('--max-iterations',type=int,default=300)
    ap.add_argument('--max-seconds',type=float,default=120.)
    ap.add_argument('--max-heavy-rms-A',type=float,default=.25)
    ap.add_argument('--sc-k',type=float,default=50000.);ap.add_argument('--contact-k',type=float,default=2000000.)
    ap.add_argument('--margin-A',type=float,default=.25);ap.add_argument('--resume',action='store_true')
    ap.add_argument('--planarity-k',type=float,default=20000.);ap.add_argument('--start-checkpoint',type=Path)
    ap.add_argument('--extra-probe-dir',type=Path,action='append',default=[]);args=ap.parse_args()
    if args.profile=='full'and args.probe_dir is None:ap.error('--probe-dir is required for the full profile')
    if args.profile=='fast'and(args.resume or args.start_checkpoint or args.extra_probe_dir):
        ap.error('Fast profile starts from the input and does not use extra Probe guides or restarts')
    folder=args.output_dir.resolve()if args.output_dir else HERE/args.label;folder.mkdir(parents=True,exist_ok=True)
    if(folder/'results.json').exists():raise FileExistsError(folder/'results.json')
    source=args.source.resolve();model=f.read_pdb(source)
    if args.seed is None:args.seed=source
    seed=f.read_pdb(args.seed);assert seed.labels==model.labels
    cache=args.cache.resolve();indices=np.load(cache/'original_atom_indices.npy')
    assert json.loads((cache/'protocol.json').read_text())['source_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    prepared=app.PDBFile(str(cache/'prepared_with_H.pdb'));atoms=list(prepared.topology.atoms())
    initial=np.load(args.initial)
    assert [key(atoms[i])for i in indices]==list(model.labels)
    original_of=np.full(len(atoms),-1,int);original_of[indices]=np.arange(len(indices))
    bonded=[[]for _ in atoms]
    for a,b in prepared.topology.bonds():bonded[a.index].append(b.index);bonded[b.index].append(a.index)
    adjacency=[[]for _ in indices]
    for i,at in enumerate(indices):adjacency[i]=[int(original_of[j])for j in bonded[at]if original_of[j]>=0]
    xyz=model.xyz/10;target=seed.xyz/10;positions=initial.copy()
    for atom in atoms:
        if original_of[atom.index]>=0:continue
        parents=[int(original_of[j])for j in bonded[atom.index]if original_of[j]>=0]
        if not parents:raise ValueError('Added atom has no original heavy parent: '+str(key(atom)))
        parent=parents[0];near=set(adjacency[parent])
        near.update(k for j in list(near)for k in adjacency[j]);near.discard(parent)
        pairs=list(itertools.combinations(sorted(near),2))
        q,r=max(pairs,key=lambda pair:np.linalg.norm(np.cross(xyz[pair[0]]-xyz[parent],xyz[pair[1]]-xyz[parent])))
        u=xyz[q]-xyz[parent];v=xyz[r]-xyz[parent];basis=np.column_stack((u,v,np.cross(u,v)))
        coeff=np.linalg.solve(basis,initial[atom.index]-xyz[parent])
        u=target[q]-target[parent];v=target[r]-target[parent]
        positions[atom.index]=target[parent]+coeff[0]*u+coeff[1]*v+coeff[2]*np.cross(u,v)
    positions[indices]=target;offset=xyz.mean(0);positions-=offset
    fast=args.profile=='fast'
    if fast:
        system=app.ForceField('amber14/protein.ff14SB.xml','implicit/obc2.xml').createSystem(
            prepared.topology,nonbondedMethod=app.CutoffNonPeriodic,nonbondedCutoff=1.2*unit.nanometer,
            constraints=None,rigidWater=False,removeCMMotion=False)
    else:
        system=app.ForceField('amber14/protein.ff14SB.xml','implicit/obc2.xml').createSystem(
            prepared.topology,nonbondedMethod=app.NoCutoff,constraints=None,rigidWater=False,removeCMMotion=False)
    for force in system.getForces():
        if isinstance(force,mm.HarmonicBondForce):group=0
        elif isinstance(force,mm.HarmonicAngleForce):group=1
        elif isinstance(force,mm.PeriodicTorsionForce):group=2
        elif isinstance(force,mm.NonbondedForce):group=3
        elif isinstance(force,(mm.GBSAOBCForce,mm.CustomGBForce)):group=4
        else:raise ValueError(type(force).__name__)
        force.setForceGroup(group)
    for atom in atoms:system.setParticleMass(atom.index,atom.element.mass)
    nb=next(force for force in system.getForces()if isinstance(force,mm.NonbondedForce))
    nb.setUseSwitchingFunction(True);nb.setSwitchingDistance(1.0*unit.nanometer)
    if not fast:
        nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff);nb.setUseSwitchingFunction(False)
        for force in system.getForces():
            if isinstance(force,(mm.GBSAOBCForce,mm.CustomGBForce)):
                force.setNonbondedMethod(force.NoCutoff)
    anchors=mm.CustomExternalForce('0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)')
    for name in ('k','x0','y0','z0'):anchors.addPerParticleParameter(name)
    for j,(i,label)in enumerate(zip(indices,model.labels)):
        anchors.addParticle(int(i),[args.bb_k if label[4]in f.BACKBONE else args.sc_k,*(xyz[j]-offset)])
    for atom in atoms:
        if atom.element.symbol!='H'and original_of[atom.index]<0:anchors.addParticle(atom.index,[1000.,*(initial[atom.index]-offset)])
    anchors.setForceGroup(5);system.addForce(anchors)
    context_data=NumbaPredictionRepair(model,jobs=args.threads);t=context_data.topology;p=context_data.geometry_problem
    chiral=mm.CustomCompoundBondForce(4,'2000*max(0,abs(v-target)-0.5)^2;v=1000*((x2-x1)*((y3-y1)*(z4-z1)-(z3-z1)*(y4-y1))-(y2-y1)*((x3-x1)*(z4-z1)-(z3-z1)*(x4-x1))+(z2-z1)*((x3-x1)*(y4-y1)-(y3-y1)*(x4-x1)))')
    chiral.addPerBondParameter('target');vol=f.signed_volumes(model.xyz,t.centres)
    for j,row in enumerate(t.centres):
        sign=float(np.sign(vol[j]))if t.pseudo[j]else float(t.signs[j])
        chiral.addBond(indices[row].tolist(),[sign*float(context_data.validation_data[3][j])])
    chiral.setForceGroup(6);system.addForce(chiral)
    safety=mm.CustomBondForce('100*(0.08/r)^12')
    regularized=[]
    for j in range(nb.getNumExceptions()):
        a,b,q,s,e=nb.getExceptionParameters(j);q=q.value_in_unit(unit.elementary_charge**2);e=e.value_in_unit(unit.kilojoule_per_mole)
        if q<0 and e==0 and (atoms[a].element.symbol=='H'or atoms[b].element.symbol=='H'):
            safety.addBond(int(a),int(b),[]);regularized.append([int(a),int(b)])
    safety.setForceGroup(7);system.addForce(safety)
    contact_meta=dict(enabled=False,reason='Fast profile uses force-field contacts directly')
    if not fast:
        from probe_guides import build_probe_guide_force
        contacts,contact_meta=build_probe_guide_force(args.probe_dir/'atoms.json',args.probe_dir/'contacts.json',xyz,indices,
            k=args.contact_k,margin_angstrom=args.margin_A,heavy_adjacency=adjacency)
        contacts.setForceGroup(8);system.addForce(contacts)
    if args.planarity_k:
        terms=['planeK*max(0,0.906307787-abs(ct))^2',
            'ct=(nx*mx+ny*my+nz*mz)/sqrt((nx^2+ny^2+nz^2+0.000001)*(mx^2+my^2+mz^2+0.000001))',
            'nx=(y2-y1)*(z3-z2)-(z2-z1)*(y3-y2)',
            'ny=(z2-z1)*(x3-x2)-(x2-x1)*(z3-z2)',
            'nz=(x2-x1)*(y3-y2)-(y2-y1)*(x3-x2)',
            'mx=(y3-y2)*(z4-z3)-(z3-z2)*(y4-y3)',
            'my=(z3-z2)*(x4-x3)-(x3-x2)*(z4-z3)',
            'mz=(x3-x2)*(y4-y3)-(y3-y2)*(x4-x3)']
        planes=mm.CustomCompoundBondForce(4,';'.join(terms));planes.addGlobalParameter('planeK',args.planarity_k)
        for row in t.peptides:planes.addBond(indices[row].tolist(),[])
        planes.setForceGroup(9);system.addForce(planes)
    extra_meta=[]
    for j,directory in enumerate(args.extra_probe_dir):
        guide,meta=build_probe_guide_force(directory/'atoms.json',directory/'contacts.json',xyz,indices,
            k=args.contact_k,margin_angstrom=args.margin_A,heavy_adjacency=adjacency)
        guide.setForceGroup(10+j);system.addForce(guide);extra_meta.append(dict(directory=str(directory),group=10+j,metadata=meta))
    (folder/'system.xml').write_text(mm.XmlSerializer.serialize(system));np.save(folder/'initial.positions_nm.npy',positions)
    protocol=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),seed=str(args.seed),
        bb_k=args.bb_k,sc_k=args.sc_k,contact_k=args.contact_k,contact_margin_A=args.margin_A,
        profile=args.profile,
        forcefield=('ff14SB/OBC2, 1.2nm CutoffNonPeriodic, LJ switching1.0nm'if fast else'ff14SB/OBC2, all-pairs nonperiodic NoCutoff'),
        nonbonded_method='cutoff-nonperiodic'if fast else'no-cutoff',
        all_particles_mobile=True,particles=len(atoms),heavy_atoms=len(indices),H_particles=sum(a.element.symbol=='H'for a in atoms),threads=args.threads,
        objective_RMS_tolerance_kJ_mol_nm=10.,time_budget=args.max_seconds if fast else None,
        total_iteration_budget=args.max_iterations if fast else None,
        max_heavy_RMS_movement_A=args.max_heavy_rms_A if fast else None,
        source_position_targets=True,reference_used_for_refinement=False,contacts=contact_meta,
        zero_LJ_attractive_H_1_4_regularized=len(regularized),coordinate_offset_nm=offset.tolist(),
        physical_force_groups=[0,1,2,3,4],objective_force_groups=list(range(10 if args.planarity_k else 9))+[10+j for j in range(len(extra_meta))],
        additional_contact_guides=extra_meta,start_checkpoint=str(args.start_checkpoint)if args.start_checkpoint else None,
        planarity_k=args.planarity_k,planarity_description='Regularized plane-normal cosine, 25-degree flat band, cis/trans both allowed')
    write_json(folder/'protocol.json',protocol)
    integrator=mm.VerletIntegrator(.001);context=mm.Context(system,integrator,mm.Platform.getPlatformByName('CPU'),{'Threads':str(args.threads),'DeterministicForces':'true'})
    if args.start_checkpoint:positions=np.load(args.start_checkpoint)
    if args.resume:
        choices=[folder/'convergence'/name for name in ['latest.positions_nm.npy','native_latest.positions_nm.npy']if (folder/'convergence'/name).exists()]
        if choices:positions=np.load(max(choices,key=lambda path:path.stat().st_mtime))
    context.setPositions(positions);np.save(folder/'actual_start.positions_nm.npy',positions)
    start_delta=float(np.max(np.abs((positions+offset)[indices]*10-model.xyz)))
    assert start_delta<1e-10
    before=context.getState(getEnergy=True,getForces=True,groups={0,1,2,3,4})
    before_force=np.asarray(before.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer))
    before_energy=float(before.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    before_Fmax=float(np.linalg.norm(before_force,axis=1).max())
    started=time.perf_counter()
    if fast:
        print('Fast restrained minimisation: 1.2nm cutoff, bounded L-BFGS, heavy-atom movement guard',flush=True)
        result=minimize_bounded(context,set(protocol['objective_force_groups']),folder/'convergence',indices,xyz-offset,
            tolerance=10.,max_iterations=args.max_iterations,max_seconds=args.max_seconds,max_rms_A=args.max_heavy_rms_A,
            coordinate_offset_nm=offset)
    else:
        print('Minimizing to independent objective RMS <=10; no wall or total iteration cutoff',flush=True)
        result=minimize_to_convergence(context,np.ones(len(atoms),bool),set(protocol['objective_force_groups']),folder/'convergence',tolerance=10.)
    state=context.getState(getPositions=True);pos=np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer));full=pos+offset;heavy=full[indices]*10
    output_stem='relaxed'if fast else'converged'
    np.save(folder/(output_stem+'.all_nm.npy'),full);f.write_pdb(model,heavy,folder/(output_stem+'.pdb'))
    with(folder/(output_stem+'_with_H.pdb')).open('w')as stream:app.PDBFile.writeFile(prepared.topology,full*unit.nanometer,stream,keepIds=True)
    physical=context.getState(getEnergy=True,getForces=True,groups={0,1,2,3,4});pf=np.asarray(physical.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer))
    from python_jit_validation import screen_batch
    quality=screen_batch(model.xyz[None],np.round(heavy,3)[None],*context_data.validation_data)[0]
    record=dict(protocol=protocol,convergence=result,seconds=time.perf_counter()-started,source_unchanged=True,
        before_physical_energy_kJ_mol=before_energy,before_physical_Fmax_kJ_mol_nm=before_Fmax,
        max_original_heavy_start_difference_A=start_delta,
        physical_energy_kJ_mol=float(physical.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)),
        physical_Fmax_kJ_mol_nm=float(np.linalg.norm(pf,axis=1).max()),targeted_stereo_counts=quality[:4].tolist(),
        additional_heavy_RMS_movement_A=float(np.sqrt(np.mean(np.sum((np.round(heavy,3)-model.xyz)**2,axis=1)))),status='AWAITING_INDEPENDENT_VALIDATION',output=str(folder/(output_stem+'.pdb')))
    assert hashlib.sha256(source.read_bytes()).hexdigest()==protocol['source_sha256']
    write_json(folder/'results.json',record);print(json.dumps({k:v for k,v in record.items()if k!='protocol'},indent=2),flush=True)

if __name__=='__main__':main()
