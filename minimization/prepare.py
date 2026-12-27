"""Prepare a protein for restrained minimisation while preserving its original heavy atoms."""
from pathlib import Path
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import sys, argparse, json, hashlib, time, random
import numpy as np
import openmm as mm
from openmm import app, unit
from pdbfixer import PDBFixer
from scipy.optimize import minimize

from common import ROOT,f


def key(atom):
    r=atom.residue
    return r.chain.id,int(r.id),r.insertionCode.strip(),r.name,f.atom_name(r.name,atom.name)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    source=args.source.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if(out/'protocol.json').exists():raise FileExistsError(out/'protocol.json')
    began=time.perf_counter();model=f.read_pdb(source)
    f.write_pdb(model,model.xyz,out/'input.pdb')
    platform=mm.Platform.getPlatformByName('CPU')
    fixer=PDBFixer(filename=str(out/'input.pdb'),platform=platform)
    fixer.findMissingResidues();fixer.missingResidues={}
    fixer.findNonstandardResidues();assert not fixer.nonstandardResidues
    fixer.findMissingAtoms();assert not fixer.missingAtoms
    terminals={r.chain.id+':'+r.id:list(names)for r,names in fixer.missingTerminals.items()}
    assert all(names==['OXT']for names in terminals.values())
    fixer.addMissingAtoms(seed=20261102)
    modeller=app.Modeller(fixer.topology,fixer.positions)
    random.seed(20261102)
    print('Geometric hydrogen placement; original heavy atoms retained',flush=True)
    variants=modeller.addHydrogens(None,pH=7.,platform=platform)
    atoms=list(modeller.topology.atoms());lookup={key(a):a.index for a in atoms}
    indices=np.array([lookup[label]for label in model.labels],int)
    positions=np.array(modeller.positions.value_in_unit(unit.nanometer))
    target=model.xyz/10
    assert np.max(np.abs(positions[indices]-target))<1e-10
    forcefield=app.ForceField('amber14/protein.ff14SB.xml','implicit/obc2.xml')
    system=forcefield.createSystem(modeller.topology,nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=1.2*unit.nanometer,constraints=None,rigidWater=False,removeCMMotion=False)
    for force in system.getForces():
        if isinstance(force,mm.HarmonicBondForce):group=0
        elif isinstance(force,mm.HarmonicAngleForce):group=1
        elif isinstance(force,mm.PeriodicTorsionForce):group=2
        elif isinstance(force,mm.NonbondedForce):group=3
        elif isinstance(force,(mm.CustomGBForce,mm.GBSAOBCForce)):group=4
        else:raise ValueError(type(force).__name__)
        force.setForceGroup(group)
    for i in indices:system.setParticleMass(int(i),0.)
    context=mm.Context(system,mm.VerletIntegrator(.001),platform,{'Threads':'4','DeterministicForces':'true'})
    movable=np.ones(len(atoms),bool);movable[indices]=False
    widths=np.array([.02 if a.element.symbol=='H'else .03 for a in atoms])[movable,None]
    added=positions[movable].copy();offset=target.mean(0)
    bounds=list(zip((added-widths).ravel(),(added+widths).ravel()))
    calls=0;best={'energy':float('inf'),'positions':positions.copy()}
    def objective(x):
        nonlocal calls
        xyz=positions.copy();xyz[movable]=x.reshape(-1,3)
        context.setPositions(xyz-offset)
        state=context.getState(getEnergy=True,getForces=True)
        energy=float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        forces=np.asarray(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer))
        assert np.isfinite(energy)and np.isfinite(forces).all()
        if energy<best['energy']:best.update(energy=energy,positions=xyz)
        calls+=1
        return energy,-forces[movable].ravel()
    print('Bounded added-H/OXT preparation, separate from timed full minimisation',flush=True)
    result=minimize(objective,added.ravel(),jac=True,bounds=bounds,method='L-BFGS-B',
                    options=dict(maxiter=300,maxls=30,ftol=1e-12,gtol=1e-6))
    xyz=best['positions'];assert np.max(np.abs(xyz[indices]-target))<1e-10
    np.save(out/'positions_nm.npy',xyz);np.save(out/'original_atom_indices.npy',indices)
    (out/'system.xml').write_text(mm.XmlSerializer.serialize(system))
    with(out/'prepared_with_H.pdb').open('w')as stream:
        app.PDBFile.writeFile(modeller.topology,xyz*unit.nanometer,stream,keepIds=True)
    disulfides=[[key(a),key(b)]for a,b in modeller.topology.bonds()if a.name==b.name=='SG']
    record=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        original_heavy_atoms=len(indices),particles=len(atoms),extra_terminal_atoms=terminals,
        disulfides=disulfides,disulfide_source='Input PDB topology and input-coordinate detection, no reference',
        protonation_pH=7.,variants=variants,forcefield='ff14SB/OBC2',
        original_heavy_atoms_unchanged=True,max_preparation_heavy_delta_A=float(np.max(np.abs(xyz[indices]-target))*10),
        H_OXT_bounds_nm=[.02,.03],bounded_preparation_iterations=int(result.nit),
        bounded_preparation_evaluations=calls,bounded_preparation_success=bool(result.success),
        bounded_preparation_message=str(result.message),preparation_seconds=time.perf_counter()-began,
        reference_used=False,preparation_is_not_full_minimisation=True)
    (out/'protocol.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':main()
