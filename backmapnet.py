#!/usr/bin/env python3
#*************************************************************************
#
#   Program:    BackMapNet
#   File:       backmapnet.py
#   Function:   Runs prediction, stereochemical correction and minimisation
#
#*************************************************************************
"""Deployable CG inference with global-CG correction and optional restrained minimisation."""
from pathlib import Path
# import libraries
import argparse
import collections
from fnmatch import fnmatchcase
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / 'python_scripts'
BACKBONE_MODEL = ROOT / 'weights/continued_refined26_model9_check_epoch_07.keras'
# use the sidechain model and prior already in the repo
SIDECHAIN_MODEL = ROOT / 'weights/ckpt_epoch_SINGLE_BASE_37_147.keras'
RAMA_PRIOR = ROOT / 'weights/RamachandranEval_prors.npy'
VERSION = '2026.11.14.3'
CG_FRAME_NAME = re.compile(r'CG_frame_([0-9]+)\.pdb', re.IGNORECASE)


def available_workers():
    count = os.cpu_count() or 1
    if hasattr(os, 'sched_getaffinity'):
        count = min(count, len(os.sched_getaffinity(0)))
    for name in ['SLURM_CPUS_PER_TASK', 'NUMBA_NUM_THREADS']:
        try:
            value = int(os.environ.get(name, count))
            if value > 0:
                count = min(count, value)
        except ValueError:
            pass
    return max(1, count)


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_python(explicit):
    if explicit:
        candidate = shutil.which(explicit) if os.sep not in explicit else str(Path(explicit).expanduser())
        if not candidate or not Path(candidate).is_file() or not os.access(candidate, os.X_OK):
            raise ValueError(f'Python executable not found: {explicit}')
        return str(Path(candidate).absolute())
    return sys.executable


def probe_environment(executable, modules):
    code = ('import importlib.util,importlib.metadata,json,sys; '
            'names=json.loads(sys.argv[1]); out={}; '
            '\nfor module,distribution in names.items():\n'
            ' found=importlib.util.find_spec(module) is not None\n'
            ' try: version=importlib.metadata.version(distribution) if found else None\n'
            ' except importlib.metadata.PackageNotFoundError: version="present" if found else None\n'
            ' out[module]=version\n'
            'print(json.dumps(out))')
    result = subprocess.run([executable, '-c', code, json.dumps(modules)], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'Cannot inspect {executable}: {result.stderr.strip()}')
    versions = json.loads(result.stdout)
    missing = [name for name, value in versions.items() if value is None]
    if missing:
        raise ValueError(f'{executable} is missing {", ".join(missing)}. See the environment files in {ROOT}.')
    return dict(python=executable, packages=versions)


def environments(args, prediction, minimization):
    result = {}
    if prediction:
        result['ml'] = probe_environment(resolve_python(args.ml_python),
            dict(tensorflow='tensorflow', keras='keras', numpy='numpy', h5py='h5py'))
        for asset in (BACKBONE_MODEL, SIDECHAIN_MODEL, RAMA_PRIOR):
            if not asset.is_file():
                raise FileNotFoundError(f'Missing required model asset: {asset}. Run BackMapNet from a checkout with its weights directory.')
    stereo_modules = dict(numpy='numpy', scipy='scipy', numba='numba', llvmlite='llvmlite')
    if minimization:
        stereo_modules.update(openmm='openmm', pdbfixer='pdbfixer')
    result['stereo'] = probe_environment(resolve_python(args.stereo_python), stereo_modules)
    if minimization:
        result['validation'] = probe_environment(resolve_python(args.validation_python),
            dict(iotbx='cctbx-base', mmtbx='cctbx-base'))
    return result


class Stages:
    def __init__(self, total, verbose=False):
        self.total, self.verbose = total, verbose
        self.tty = sys.stdout.isatty() and not verbose
        self.number = 0
        self.timings = []

    def run(self, label, command, cwd, env, log):
        self.number += 1
        log = Path(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        if not self.tty:
            print(f'[{self.number}/{self.total}] {label}', flush=True)
        with log.open('w') as stream:
            stream.write('COMMAND ' + json.dumps([str(v) for v in command]) + '\n')
            stream.flush()
            child = subprocess.Popen([str(v) for v in command], cwd=cwd, env=env,
                stdout=None if self.verbose else stream, stderr=None if self.verbose else subprocess.STDOUT)
            try:
                while child.poll() is None:
                    if self.tty:
                        elapsed = time.monotonic() - started
                        done = min(20, int(20 * (self.number - 1) / self.total))
                        bar = '#' * done + '-' * (20 - done)
                        sys.stdout.write(f'\r\x1b[2K[{bar}] {self.number}/{self.total} {label}  {elapsed:.0f}s')
                        sys.stdout.flush()
                    time.sleep(.2)
            except BaseException:
                child.terminate()
                child.wait()
                raise
        seconds = time.monotonic() - started
        self.timings.append(dict(stage=label, seconds=seconds, returncode=child.returncode, log=str(log)))
        if self.tty:
            sys.stdout.write('\r\x1b[2K')
            sys.stdout.flush()
        if child.returncode:
            tail = '\n'.join(log.read_text(errors='replace').splitlines()[-14:])
            raise RuntimeError(f'{label} failed (exit {child.returncode}). Log: {log}\n{tail}')
        if not self.tty:
            print(f'  completed in {seconds:.1f}s', flush=True)


def clean_environment(ml=None, threads=8):
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
        TF_NUM_INTRAOP_THREADS=str(threads), TF_NUM_INTEROP_THREADS='1', PYTHONUNBUFFERED='1',
        NUMBA_THREADING_LAYER='workqueue')
    if ml:
        env['PATH'] = str(Path(ml).parent) + os.pathsep + env.get('PATH', '')
    for name in ['SIDECHAIN_MODEL40_MANIFEST', 'SIDECHAIN_DEFAULT_BUFFER', 'SIDECHAIN_AROMATIC_BUFFER']:
        env.pop(name, None)
    cache = Path(env.get('BACKMAPNET_CACHE_DIR',
        str(Path(env.get('XDG_CACHE_HOME', str(Path.home() / '.cache'))) / 'backmapnet'))).expanduser()
    env.setdefault('NUMBA_CACHE_DIR', str(cache / 'numba'))
    return env


# ------------------------------------------------------------------------
# Read input frames
# ------------------------------------------------------------------------
def choose_frames(text, available):
    if text == 'auto':
        return sorted(available)
    try:
        if '-' in text:
            first, last = map(int, text.split('-'))
            requested = list(range(first, last + 1))
        else:
            requested = [int(v) for v in text.split(',')]
    except ValueError:
        raise ValueError('Frame range must be auto, 0-399, or a comma-separated list') from None
    if not requested or len(set(requested)) != len(requested) or any(v < 0 for v in requested):
        raise ValueError('Frame selection must contain distinct nonnegative indices')
    absent = set(requested) - set(available)
    if absent:
        raise ValueError(f'Missing CG frame indices: {sorted(absent)[:20]}')
    return sorted(requested)


def frame_name_key(path):
    parts = re.split(r'([0-9]+)', path.name.casefold())
    return tuple(int(part) if index % 2 else part for index, part in enumerate(parts)), path.name


def directory_frames(directory, pattern):
    numbered, named = {}, []
    for path in directory.iterdir():
        if path.suffix.casefold() != '.pdb' or not path.is_file():
            continue
        if pattern and not fnmatchcase(path.name.casefold(), pattern.casefold()):
            continue
        match = CG_FRAME_NAME.fullmatch(path.name)
        if not match:
            named.append(path)
            continue
        index = int(match[1])
        if index in numbered:
            raise ValueError(f'Duplicate CG frame index {index}: {numbered[index].name!r} and {path.name!r}')
        numbered[index] = path

    # Keep existing frame numbers and put the other PDBs after them.
    next_index = max(numbered, default=-1) + 1
    numbered.update(enumerate(sorted(named, key=frame_name_key), start=next_index))
    return numbered


def cg_inputs(args, work):
    if args.cg_pdb_file:
        if args.frame_range != 'auto' or args.pdb_glob is not None:
            raise ValueError('--frame-range and --pdb-glob apply to --cg-pdb-dir')
        source = args.cg_pdb_file.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        match = CG_FRAME_NAME.fullmatch(source.name)
        source_id = int(match[1]) if match else 0
        directory = work / 'single_cg'
        directory.mkdir()
        shutil.copy2(source, directory / 'CG_frame_0.pdb')
        return directory, [0], [dict(source_frame=source_id, source=str(source))]

    source_dir = args.cg_pdb_dir.expanduser().resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(source_dir)
    available = directory_frames(source_dir, args.pdb_glob)
    if not available:
        selection = f' matching {args.pdb_glob!r}' if args.pdb_glob else ''
        raise ValueError(f'No CG PDB files{selection} found in {source_dir}')
    indices = choose_frames(args.frame_range, available)

    # The converter uses numbered names inside the working directory.
    directory = work / 'cg_input'
    directory.mkdir()
    for index in indices:
        target = directory / f'CG_frame_{index}.pdb'
        try:
            target.symlink_to(available[index])
        except (OSError, NotImplementedError):
            # Some filesystems do not allow symbolic links.
            shutil.copy2(available[index], target)
    return directory, indices, [dict(source_frame=i, source=str(available[i])) for i in indices]


def chain_lengths(path, explicit):
    records = []
    segment = 0
    for line in Path(path).read_text().splitlines():
        if line.startswith('TER'):
            segment += 1
        elif line.startswith(('ATOM  ', 'HETATM')) and line[12:16].strip() == 'BB':
            records.append(((line[21:22], segment), int(line[22:26]), line[26:27]))
    inferred, seen = [], set()
    last_chain = last_residue = last_number = None
    count = 0
    for chain, number, insertion in records:
        residue = (number, insertion)
        boundary = last_chain is None or chain != last_chain
        if not boundary:
            boundary = number < last_number or residue in seen and residue != last_residue
        if boundary:
            if count:
                inferred.append(count)
            count, last_residue, seen = 0, None, set()
        if residue != last_residue:
            count += 1
            seen.add(residue)
        last_chain, last_number, last_residue = chain, number, residue
    if count:
        inferred.append(count)
    if not inferred:
        raise ValueError('Cannot infer chains: the CG PDB must contain backbone beads named BB')
    values = inferred if explicit == 'auto' else [int(v) for v in explicit.split(',')]
    if any(v <= 0 for v in values) or sum(values) != sum(inferred):
        raise ValueError(f'Chain lengths must be positive and sum to {sum(inferred)}')
    return ','.join(map(str, values))


def prepare_output(path):
    path = path.expanduser().resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f'Output must be new or empty: {path}')
    path.mkdir(parents=True, exist_ok=True)
    (path / '.work').mkdir()
    (path / 'logs').mkdir()
    return path, path / '.work'


# ------------------------------------------------------------------------
# Energy minimisation
# ------------------------------------------------------------------------
def minimize_frames(inputs, args, output, work, envs, env):
    stereo, validator = envs['stereo']['python'], envs['validation']['python']
    fast = args.minimize_mode == 'fast'
    for name in ['minimised', 'minimised_with_H', 'minimization_details']:
        (output / name).mkdir(exist_ok=True)
    summary = dict(frames=len(inputs), converged=0, relaxed=0, needs_review=[], failed=[], reference_used=False,
                   profile=args.minimize_mode,
                   forcefield='ff14SB/OBC2 1.2nm CutoffNonPeriodic' if fast else 'ff14SB/OBC2 NoCutoff', frames_results=[])
    steps = Stages((3 if fast else 4) * len(inputs), args.verbose)
    for source in inputs:
        stem = source.stem
        folder = work / 'minimization' / stem
        folder.mkdir(parents=True)
        logs = output / 'logs/minimization' / stem
        try:
            steps.run(f'{stem}: prepare hydrogens/termini', [stereo, ROOT / 'minimization/prepare.py',
                '--source', source, '--output', folder / 'preparation'], work, env, logs / 'prepare.log')
            if not fast:
                steps.run(f'{stem}: prepare original-frame contacts', [validator, ROOT / 'minimization/capture_contacts.py',
                    '--input', source, '--output', folder / 'before'], work, env, logs / 'before.log')
            refinement = [stereo, ROOT / 'minimization/refine.py',
                '--label', stem, '--source', source, '--cache', folder / 'preparation',
                '--initial', folder / 'preparation/positions_nm.npy', '--profile', args.minimize_mode,
                '--output-dir', folder / 'refinement', '--threads', str(args.minimize_threads),
                '--bb-k', str(args.backbone_restraint), '--sc-k', str(args.sidechain_restraint)]
            if fast:
                refinement += ['--max-iterations', str(args.minimize_max_iterations),
                    '--max-seconds', str(args.minimize_max_seconds), '--max-heavy-rms-A', str(args.minimize_max_rmsd)]
            else:
                refinement += ['--probe-dir', folder / 'before/probe']
            steps.run(f'{stem}: restrained minimisation ({args.minimize_mode})', refinement, work, env, logs / 'refine.log')
            output_stem = 'relaxed' if fast else 'converged'
            candidate = folder / 'refinement' / (output_stem + '.pdb')
            validation = ([validator, ROOT / 'minimization/run_molprobity.py', '--source', candidate,
                '--result-dir', folder / 'after/validation', '--label', stem] if fast else
                [validator, ROOT / 'minimization/capture_contacts.py', '--input', candidate, '--output', folder / 'after'])
            steps.run(f'{stem}: check final geometry', validation, work, env, logs / 'after.log')
            result = read(folder / 'refinement/results.json')
            before = None if fast else read(folder / 'before/validation/summary.json')
            after = read(folder / 'after/validation/summary.json')
            c = after['components']
            converged = result['convergence'].get('converged', False)
            quality = dict(force_RMS=converged,
                movement=result['additional_heavy_RMS_movement_A'] <= args.minimize_max_rmsd + 1e-8 if fast else True,
                handedness=c['chirality']['num_handedness_outliers'] == 0,
                tetrahedral=c['chirality']['num_tetrahedral_outliers'] == 0,
                peptide_twists=c['peptide_omega']['num_twisted_general'] + c['peptide_omega']['num_twisted_proline'] == 0,
                clashscore=c['clashes']['clashscore'] <= 1.)
            target = output / 'minimised' / source.name
            shutil.copy2(candidate, target)
            shutil.copy2(folder / 'refinement' / (output_stem + '_with_H.pdb'), output / 'minimised_with_H' / source.name)
            detail = output / 'minimization_details' / stem
            detail.mkdir()
            with (folder / 'refinement/system.xml').open('rb') as src, gzip.open(detail / 'system.xml.gz', 'wb') as dst:
                shutil.copyfileobj(src, dst)
            for relative, name in [('refinement/' + output_stem + '.all_nm.npy', 'full_precision_positions_nm.npy'),
                                   ('preparation/original_atom_indices.npy', 'original_atom_indices.npy'),
                                   ('refinement/convergence/' + ('result.json' if fast else 'converged.json'), 'convergence.json')]:
                shutil.copy2(folder / relative, detail / name)
            protocol = result['protocol'].copy()
            protocol['contacts'] = {k: v for k, v in protocol['contacts'].items() if k not in {'frames', 'pairs', 'contacts'}}
            save(detail / 'protocol.json', protocol)
            status = ('CONVERGED' if all(quality.values()) else 'CONVERGED_REVIEW_REQUIRED') if converged else 'RELAXED_REVIEW_REQUIRED'
            row = dict(name=source.name, status=status,
                quality_targets=quality, output=str(target), output_sha256=sha(target),
                minimisation_seconds=result['convergence']['seconds'], convergence=result['convergence'],
                physical_energy_before_kJ_mol=result['before_physical_energy_kJ_mol'],
                physical_energy_after_kJ_mol=result['physical_energy_kJ_mol'],
                physical_Fmax_before_kJ_mol_nm=result['before_physical_Fmax_kJ_mol_nm'],
                physical_Fmax_after_kJ_mol_nm=result['physical_Fmax_kJ_mol_nm'],
                added_heavy_RMS_movement_A=result['additional_heavy_RMS_movement_A'],
                before=before, after=after, reference_used=False)
            save(detail / 'report.json', row)
            summary['converged' if converged else 'relaxed'] += 1
            if not all(quality.values()):
                summary['needs_review'].append(source.name)
            summary['frames_results'].append(dict(name=source.name, status=row['status'], report=str(detail / 'report.json')))
        except Exception as exc:
            summary['failed'].append(dict(name=source.name, error=str(exc), work=str(folder)))
            summary['needs_review'].append(source.name)
            print(f'Minimisation failed for {source.name}; diagnostics retained in {folder}', file=sys.stderr)
        save(output / 'minimization_summary.json', summary)
        (output / 'minimization_needs_review.txt').write_text(''.join(v + '\n' for v in summary['needs_review']))
    return summary


# ------------------------------------------------------------------------
# Predict and correct the structures
# ------------------------------------------------------------------------
def predict(args, envs, output, work):
    ml, stereo = envs['ml']['python'], envs['stereo']['python']
    env = clean_environment(ml, args.jobs)
    env['SIDECHAIN_MODEL_PATH'] = str(SIDECHAIN_MODEL)
    configured_prior = env.get('RAMA_PRIOR_PATH', '').strip()
    prior = Path(configured_prior).expanduser() if configured_prior else RAMA_PRIOR
    env['RAMA_PRIOR_PATH'] = str(prior.resolve() if prior.is_file() else RAMA_PRIOR)
    env.update(MPLCONFIGDIR=str(work / 'cache/matplotlib'), XDG_CACHE_HOME=str(work / 'cache/xdg'))
    directory, indices, mapping = cg_inputs(args, work)
    lengths = chain_lengths(mapping[0]['source'], args.chain_lengths)
    tag = args.pdb_name or re.sub(r'[^A-Za-z0-9_]', '_', Path(mapping[0]['source']).stem)
    if not re.fullmatch(r'[A-Za-z0-9_]+', tag):
        raise ValueError('PDB name must contain only letters, numbers and underscores')
    save(output / 'input_frames.json', dict(chain_lengths=lengths, frames=mapping, reference_used=False))
    stages = Stages(6, args.verbose)
    stages.run('Read CG structures', [ml, SCRIPTS / 'pdb_preprocess_fast.py', '--pdb-name', tag,
        '--cg-pdb-dir', directory, '--sc-cluster-id', '2', '--jobs', str(args.jobs), '--output-dir', work,
        '--run-sidechain', '--fresh-start', '--frames', *map(str, indices)], work, env, output / 'logs/01_preprocess.log')
    shape = subprocess.check_output([ml, '-c', 'import numpy as n,sys;print(n.load(sys.argv[1],mmap_mode="r").shape[0])',
        str(work / 'cluster_ALL_CG.npy')], text=True, env=env)
    if int(shape.strip()) != len(mapping):
        raise ValueError('Each CG input must contain exactly one model; aggregated row count differs from input frame count')
    stages.run('Predict backbone', ['bash', ROOT / 'bash_scripts/workflow.sh', tag, lengths, 'ALL', str(args.jobs),
        BACKBONE_MODEL, '1', '0', 'minmax', '4.0', 'sliding',
        'cg-gated', '3.0'], work, env, output / 'logs/02_backbone.log')
    stages.run('Predict sidechains', ['bash', ROOT / 'bash_scripts/sidechain_workflow.sh', tag, lengths,
        '2', '1', '0', '0', '.05', '0', '.25', '15'], work, env, output / 'logs/03_sidechain.log')
    stages.run('Assemble backbone and sidechains', [ml, SCRIPTS / 'reconstruct_arr.py', '--mode', 'cg-only',
        '--pdb-name', tag, '--sequence-file', f'sequence_{tag}_FULL.txt'], work, env, output / 'logs/04_assembly.log')
    corrected = work / f'combined_{tag}_prediction_stereo.npy'
    stages.run('Apply global-CG stereochemistry correction', [stereo, SCRIPTS / 'stereochemistry_array.py',
        '--coords-file', work / f'combined_{tag}_prediction.npy', '--cg-backbone', work / 'cluster_2_CG_BB.npy',
        '--cg-sidechain', work / 'cluster_2_CG_SC.npy', '--sequence-file', work / f'sequence_{tag}_FULL.txt',
        '--chain-lengths', lengths, '--output', corrected, '--jobs', str(args.jobs)],
        work, env, output / 'logs/05_correction.log')
    stages.run('Write PDB structures', [ml, SCRIPTS / 'MakePDB_temp.py', '--coords-file', corrected,
        '--sequence-file', work / f'sequence_{tag}_FULL.txt', '--chain-lengths', lengths,
        '--frame-index-file', corrected.with_suffix('.export_frames.txt'), '--output-dir', work / 'export',
        '--jobs', str(args.jobs)], work, env, output / 'logs/06_export.log')
    destination = output / 'predicted'
    destination.mkdir()
    records = [json.loads(line) for line in corrected.with_suffix('.manifest.jsonl').read_text().splitlines()]
    review = []
    pdbs = []
    with (output / 'frame_manifest.jsonl').open('w') as stream:
        for row, source in enumerate(mapping):
            record = records[row]
            target = destination / f"frame_BackMapNet_V3_{source['source_frame']}.pdb"
            shutil.move(work / 'export' / f'frame_BackMapNet_V3_{row}.pdb', target)
            record.update(source_frame=source['source_frame'], source_CG=source['source'], output=str(target))
            stream.write(json.dumps(record) + '\n')
            pdbs.append(target)
            if record['needs_minimization']:
                review.append(target.name)
    correction = read(corrected.with_suffix('.summary.json'))
    save(output / 'correction_summary.json', correction)
    (output / 'needs_minimization.txt').write_text(''.join(v + '\n' for v in review))
    save(output / 'inference_timings.json', stages.timings)
    return pdbs, env


# ------------------------------------------------------------------------
# Command line options
# ------------------------------------------------------------------------
def parser():
    p = argparse.ArgumentParser(description=__doc__, epilog='Prediction always uses the current global-CG correction. No AA reference is needed.')
    p.add_argument('--version', action='version', version='BackMapNet deployment ' + VERSION)
    sub = p.add_subparsers(dest='command', required=True)
    predict_parser = sub.add_parser('predict', help='Predict from CG PDBs and apply global-CG correction')
    group = predict_parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--cg-pdb-file', type=Path, help='One CG PDB; any filename is accepted')
    group.add_argument('--cg-pdb-dir', type=Path, help='Directory of CG PDB files with any filenames')
    predict_parser.add_argument('--pdb-glob', help='Only use directory PDBs matching a quoted pattern, e.g. "run-*.pdb"')
    predict_parser.add_argument('--pdb-name', help='Optional tag for intermediate files')
    predict_parser.add_argument('--chain-lengths', default='auto', help='auto or comma-separated lengths')
    predict_parser.add_argument('--frame-range', default='auto', help='Select source or assigned frame indices (auto, 0-399, or 0,16,96)')
    predict_parser.add_argument('--jobs', type=int, default=min(8, available_workers()), help='Inference/correction workers (default: %(default)s)')
    predict_parser.add_argument('--minimize', '--minimise', action='store_true', help='Also run restrained minimisation and final geometry checks')
    minimum = sub.add_parser('minimize', aliases=['minimise'], help='Minimise existing predicted PDBs')
    group = minimum.add_mutually_exclusive_group(required=True)
    group.add_argument('--input', type=Path, help='One protein PDB')
    group.add_argument('--input-dir', type=Path, help='Directory of protein PDB files')
    check = sub.add_parser('check-env', help='Check environments and required model assets')
    check.add_argument('--with-minimization', action='store_true', help='Also check OpenMM/PDBFixer and CCTBX')
    for child in [predict_parser, minimum, check]:
        child.add_argument('--ml-python', default=os.environ.get('BACKMAPNET_ML_PYTHON'), help='ML Python (default: current interpreter; BACKMAPNET_ML_PYTHON overrides)')
        child.add_argument('--stereo-python', default=os.environ.get('BACKMAPNET_STEREO_PYTHON'), help='Geometry Python (default: current interpreter; BACKMAPNET_STEREO_PYTHON overrides)')
        child.add_argument('--validation-python', default=os.environ.get('BACKMAPNET_VALIDATION_PYTHON'), help='CCTBX Python (default: current interpreter; BACKMAPNET_VALIDATION_PYTHON overrides; only needed for minimisation)')
    for child in [predict_parser, minimum]:
        child.add_argument('--output', type=Path, required=True, help='New or empty output directory')
        child.add_argument('--minimize-threads', type=int, default=min(4, available_workers()), help='CPU threads per minimisation (default: %(default)s)')
        child.add_argument('--minimize-mode', choices=['fast', 'full'], default='fast', help='fast: bounded 1.2nm-cutoff relaxation (default); full: original unbounded NoCutoff/Probe method')
        child.add_argument('--minimize-max-iterations', type=int, default=300, help='Maximum L-BFGS iterations in fast mode (default: 300)')
        child.add_argument('--minimize-max-seconds', type=float, default=120., help='Fast optimiser time budget, checked between iterations; excludes setup/validation (default: 120)')
        child.add_argument('--minimize-max-rmsd', type=float, default=.25, help='Maximum heavy-atom RMS movement from input in Angstrom, fast mode (default: 0.25); not reference RMSD')
        child.add_argument('--backbone-restraint', type=float, default=100000., help='Backbone spring constant in kJ/mol/nm^2')
        child.add_argument('--sidechain-restraint', type=float, default=50000., help='Sidechain spring constant in kJ/mol/nm^2')
        child.add_argument('--keep-work', action='store_true', help='Keep intermediate arrays, contact captures and preparation files')
        child.add_argument('--verbose', action='store_true', help='Show full child-program output')
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].startswith('--') and argv[0] not in ['--help', '--version']:
        argv.insert(0, 'predict')
    p = parser()
    args = p.parse_args(argv)
    minimum = args.command in ['minimize', 'minimise'] or getattr(args, 'minimize', False) or getattr(args, 'with_minimization', False)
    try:
        if args.command != 'check-env':
            if getattr(args, 'jobs', 1) < 1 or args.minimize_threads < 1:
                raise ValueError('Worker/thread counts must be positive')
            if getattr(args, 'jobs', 1) > available_workers() or args.minimize_threads > available_workers():
                raise ValueError(f'Worker/thread counts exceed the available CPU allocation ({available_workers()})')
            if not all(0 < v < float('inf') for v in [args.backbone_restraint, args.sidechain_restraint]):
                raise ValueError('Restraint strengths must be finite and positive')
            if args.minimize_max_iterations < 1 or not all(0 < v < float('inf') for v in
                    [args.minimize_max_seconds, args.minimize_max_rmsd]):
                raise ValueError('Fast minimisation budgets and movement limit must be finite and positive')
        envs = environments(args, args.command in ['predict', 'check-env'], minimum)
        if args.command == 'check-env':
            print(json.dumps(envs, indent=2))
            return 0
        output, work = prepare_output(args.output)
        started = time.monotonic()
        run = dict(command=args.command, deployment_version=VERSION, environments=envs, global_cg=args.command == 'predict', reference_used=False,
                   status='RUNNING', framework=str(ROOT))
        save(output / 'run.json', run)
        try:
            if args.command == 'predict':
                inputs, env = predict(args, envs, output, work)
            else:
                inputs = [args.input.expanduser().resolve()] if args.input else sorted(args.input_dir.expanduser().resolve().glob('*.pdb'))
                if not inputs or any(not path.is_file() for path in inputs):
                    raise ValueError('No valid input PDBs')
                env = clean_environment(threads=args.minimize_threads)
            result = minimize_frames(inputs, args, output, work, envs, env) if minimum else None
            run.update(status='COMPLETE_WITH_MINIMIZATION_FAILURES' if result and result['failed'] else 'COMPLETE',
                seconds=time.monotonic() - started, predicted_frames=len(inputs) if args.command == 'predict' else 0,
                minimization=result)
            save(output / 'run.json', run)
            if not args.keep_work and not (result and result['failed']):
                shutil.rmtree(work)
            print(f"Completed: {output} ({run['seconds']:.1f}s)")
            if result:
                print(f"Converged {result['converged']}/{result['frames']}; bounded relaxation {result['relaxed']}; review: {len(result['needs_review'])}.")
            return 2 if result and result['failed'] else 0
        except BaseException as exc:
            run.update(status='FAILED', error=str(exc), seconds=time.monotonic() - started, work=str(work))
            save(output / 'run.json', run)
            raise
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f'BackMapNet: {exc}', file=sys.stderr)
        return 1


# ------------------------------------------------------------------------
# Main program
# ------------------------------------------------------------------------
if __name__ == '__main__':
    raise SystemExit(main())
