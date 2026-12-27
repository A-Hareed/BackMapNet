from pathlib import Path
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
import sys,argparse,json,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
import run_molprobity as runner
import validation_support as capture_tools
import build_contacts
from mmtbx.programs import probe2

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=True)
    source=args.input.resolve();out=folder/'validation';probe=folder/'probe';probe.mkdir(exist_ok=True)
    lines,_=runner.m.heavy_atoms(source)
    normal=probe/'normalised.heavy.pdb';normal.write_text(''.join(lines))
    hierarchy=runner.m.pdb.input(file_name=str(normal)).construct_hierarchy(sort_atoms=False)
    source_indices={capture_tools.physical_key(a):i for i,a in enumerate(hierarchy.atoms())}
    original=probe2.Program.run
    def wrapped(program):
        result=original(program);atoms=program.model.get_hierarchy().atoms()
        program.model.get_hierarchy().write_pdb_file(file_name=str(probe/'hydrogenated.pdb'))
        (probe/'probe_condensed.txt').write_text(result[1]);metadata=[]
        for atom in atoms:
            extra=program._extraAtomInfo.getMappingFor(atom);bonds=program._allBondedNeighborLists[atom]
            parents=[a for a in bonds if not a.element_is_hydrogen()]
            parent=parents[0]if atom.element_is_hydrogen()and len(parents)==1 else atom
            metadata.append(dict(index=atom.i_seq,key=capture_tools.atom_key(atom),label=capture_tools.raw_label(atom),
                source_index=source_indices.get(capture_tools.physical_key(atom)),xyz=list(atom.xyz),element=atom.element.strip(),
                radius=extra.vdwRadius,isDonor=extra.isDonor,isAcceptor=extra.isAcceptor,bonded=[a.i_seq for a in bonds],
                parent_index=parent.i_seq,parent_source_index=source_indices.get(capture_tools.physical_key(parent))))
        (probe/'atoms.json').write_text(json.dumps(metadata,indent=2)+'\n')
        return result
    probe2.Program.run=wrapped
    sys.argv=['run_molprobity.py','--label','converged_restrained','--source',str(source),'--result-dir',str(out)]
    runner.main()
    sys.argv=['build_contacts.py',str(probe)];build_contacts.main()
    summary=json.loads((out/'summary.json').read_text())
    summary['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    (probe/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('FULL VALIDATION AND NEXT-PASS CONTACTS COMPLETE',flush=True)

if __name__=='__main__':main()
