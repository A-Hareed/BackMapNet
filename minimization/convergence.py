#*************************************************************************
#
#   Program:    BackMapNet
#   File:       convergence.py
#   Function:   Runs the fast and full minimisation loops
#
#*************************************************************************
"""Bounded relaxation and convergence-gated restrained minimisation.

Only the explicitly selected force groups define the objective. The full method
has no overall budget and raises on stagnation. The fast method has explicit
budgets and reports relaxation separately from certified convergence.
"""
from pathlib import Path
import json
import math
import os
import time
import uuid

import numpy as np
import openmm as mm
from openmm import unit


class ConvergenceError(RuntimeError):
    """The solver failed to make progress above the requested force tolerance."""


# ------------------------------------------------------------------------
# Fast minimisation
# ------------------------------------------------------------------------
def minimize_bounded(context, groups, folder, heavy_indices, original_nm,
                     tolerance=10., max_iterations=300, max_seconds=120., max_rms_A=.25,
                     coordinate_offset_nm=None):
    """Run one bounded L-BFGS pass; report relaxation separately from convergence.

    The movement guard retains the last admissible optimiser iterate, rather
    than interpolating coordinates after minimisation. The time budget is
    checked between accepted iterations, not inside an OpenMM force evaluation.
    """
    if max_iterations < 1 or not all(math.isfinite(v) and v > 0
                                   for v in (tolerance, max_seconds, max_rms_A)):
        raise ValueError('Fast minimisation budgets must be finite and positive.')
    output = Path(folder)
    output.mkdir(parents=True, exist_ok=True)
    mask = _group_mask(groups)
    context.getIntegrator().setIntegrationForceGroups(mask)
    started = time.perf_counter()
    initial = np.array(context.getState(getPositions=True).getPositions(asNumpy=True)
                       .value_in_unit(unit.nanometer), copy=True)
    offset = np.zeros(3) if coordinate_offset_nm is None else np.asarray(coordinate_offset_nm)
    original_A = np.round((original_nm + offset) * 10, 3)

    def movement_A(xyz):
        # Guard the actual PDB precision, including undoing coordinate centering.
        delta = np.round((xyz[heavy_indices] + offset) * 10, 3) - original_A
        return float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))

    class Reporter(mm.MinimizationReporter):
        def __init__(self):
            super().__init__()
            self.calls = 0
            self.last_allowed = initial.copy()
            self.reason = None

        def report(self, iteration, x, grad, args):
            self.calls += 1
            xyz = np.asarray(x).reshape(-1, 3)
            rms = movement_A(xyz)
            if not np.isfinite(xyz).all() or not np.isfinite(grad).all():
                raise FloatingPointError('Nonfinite fast-minimisation iterate.')
            if rms > max_rms_A:
                self.reason = 'heavy_atom_movement_limit'
                return True
            self.last_allowed = xyz.copy()
            elapsed = time.perf_counter() - started
            if self.calls % 25 == 0:
                progress = dict(iterations=self.calls, seconds=elapsed,
                                heavy_RMS_movement_A=rms,
                                independent_convergence_certified=False)
                _atomic_json(output / 'native_progress.json', progress)
                _atomic_npy(output / 'latest.positions_nm.npy', xyz)
                print('fast progress ' + json.dumps(progress), flush=True)
            if elapsed >= max_seconds:
                self.reason = 'time_budget'
                return True
            return False

    reporter = Reporter()
    before = context.getState(getEnergy=True, groups=mask).getPotentialEnergy()
    before = float(before.value_in_unit(unit.kilojoule_per_mole))
    mm.LocalEnergyMinimizer.minimize(context, tolerance, max_iterations, reporter)
    if reporter.reason == 'heavy_atom_movement_limit':
        context.setPositions(reporter.last_allowed * unit.nanometer)
    state = context.getState(getPositions=True, getEnergy=True, getForces=True, groups=mask)
    xyz = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    forces = np.asarray(state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer))
    energy = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    if not (np.isfinite(xyz).all() and np.isfinite(forces).all() and math.isfinite(energy)):
        raise FloatingPointError('Nonfinite fast-minimisation endpoint.')
    if energy > before + 1e-8 * max(1., abs(before)):
        raise ConvergenceError('Fast minimisation increased the restrained objective.')
    rms = movement_A(xyz)
    if rms > max_rms_A + 1e-8:
        raise ConvergenceError('Fast minimisation exceeded its heavy-atom movement limit.')
    force_rms = float(np.sqrt(np.mean(forces ** 2)))
    converged = force_rms <= tolerance
    result = dict(event='converged' if converged else 'relaxed', converged=converged,
        seconds=time.perf_counter() - started, iterations=reporter.calls,
        tolerance_kJ_mol_nm=tolerance, max_iterations=max_iterations,
        max_seconds=max_seconds, time_budget_scope='Checked between accepted iterations',
        max_heavy_RMS_movement_A=max_rms_A, heavy_RMS_movement_A=rms,
        mobile_force_component_RMS_kJ_mol_nm=force_rms,
        mobile_Fmax_kJ_mol_nm=float(np.linalg.norm(forces, axis=1).max()),
        objective_energy_kJ_mol=energy, initial_objective_energy_kJ_mol=before,
        stop_reason='force_RMS_gate' if converged else reporter.reason or 'iteration_limit_or_optimizer_return')
    _atomic_npy(output / 'latest.positions_nm.npy', xyz)
    _atomic_json(output / 'metrics.json', result)
    # The file name is neutral: a budget-limited result is never certified as converged.
    _atomic_json(output / 'result.json', result)
    return result


class _ProgressReporter(mm.MinimizationReporter):
    def __init__(self, folder=None, cycle=0):
        super().__init__()
        self.calls = 0
        self.folder = folder
        self.cycle = cycle
        self.started = time.perf_counter()

    def report(self, iteration, x, grad, args):
        self.calls += 1
        if self.folder is not None and self.calls % 50 == 0:
            xyz = np.asarray(x).reshape(-1, 3)
            gradient = np.asarray(grad).reshape(-1, 3)
            if np.isfinite(xyz).all() and np.isfinite(gradient).all():
                record = dict(cycle=self.cycle, native_calls=self.calls,
                    seconds=time.perf_counter()-self.started,
                    native_gradient_component_RMS=float(np.sqrt(np.mean(gradient**2))),
                    native_gradient_max_norm=float(np.linalg.norm(gradient, axis=1).max()),
                    independent_convergence_certified=False)
                _atomic_npy(self.folder/'native_latest.positions_nm.npy', xyz)
                _atomic_json(self.folder/'native_progress.json', record)
                print('native progress '+json.dumps(record), flush=True)
        return False


def _group_mask(groups):
    if isinstance(groups, (int, np.integer)):
        mask = int(groups)
    else:
        values = [int(g) for g in groups]
        if any(g < 0 or g > 31 for g in values):
            raise ValueError('Force groups must be integers from 0 through 31.')
        mask = sum(1 << g for g in set(values))
    if mask == -1:
        return (1 << 32) - 1
    if mask <= 0 or mask >= 1 << 32:
        raise ValueError('The objective must select at least one valid force group.')
    return mask


def _atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def _atomic_npy(path, value):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.save(stream, value)
    os.replace(temporary, path)


# ------------------------------------------------------------------------
# Full minimisation
# ------------------------------------------------------------------------
def minimize_to_convergence(context, mobile_bool, groups, folder, tolerance=10):
    """Return metrics only after the independent mobile force RMS gate passes.

    Checkpoints in ``folder`` contain positions in the Context's coordinate
    frame, in nm. ``mobile_bool`` must match the positive-mass particles. This
    function supports unconstrained Cartesian systems; positional restraints are
    ordinary objective forces and are fully included in the convergence check.
    Each native L-BFGS pass has 500 iterations, but passes have no total cap.
    On early solver return, poor force progress, or an exception, up to 20
    maximum-step-limited Armijo steepest-descent steps precede the next pass.
    """
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be finite and positive.')
    system = context.getSystem()
    if system.getNumConstraints():
        raise ValueError('Direct Cartesian force certification requires zero constraints.')
    mobile = np.asarray(mobile_bool, dtype=bool)
    if mobile.shape != (system.getNumParticles(),) or not mobile.any():
        raise ValueError('mobile_bool must select at least one system particle.')
    positive_mass = np.array([
        system.getParticleMass(i).value_in_unit(unit.dalton) > 0
        for i in range(system.getNumParticles())
    ])
    if not np.array_equal(mobile, positive_mass):
        raise ValueError('mobile_bool must exactly match particles with positive mass.')
    mask = _group_mask(groups)
    context.getIntegrator().setIntegrationForceGroups(mask)
    output = Path(folder)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    run_id = uuid.uuid4().hex
    sequence = 0
    cycle = 0
    stalled_cycles = 0

    def evaluate():
        state = context.getState(getPositions=True, getEnergy=True,
                                 getForces=True, groups=mask)
        xyz = np.array(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer), copy=True)
        force = np.array(state.getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.nanometer), copy=True)
        energy = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        if not (np.isfinite(xyz).all() and np.isfinite(force).all() and math.isfinite(energy)):
            raise FloatingPointError('Nonfinite objective energy, forces, or coordinates.')
        if xyz.shape != (len(mobile), 3) or force.shape != xyz.shape:
            raise ValueError('Unexpected Context coordinate or force dimensions.')
        force_norm = np.linalg.norm(force, axis=1)
        free_ids = np.flatnonzero(mobile)
        frozen_ids = np.flatnonzero(~mobile)
        free_max = int(free_ids[np.argmax(force_norm[mobile])])
        metrics = dict(
            objective_energy_kJ_mol=energy,
            mobile_force_component_RMS_kJ_mol_nm=float(np.sqrt(np.mean(force[mobile] ** 2))),
            mobile_atomic_norm_RMS_kJ_mol_nm=float(np.sqrt(np.mean(force_norm[mobile] ** 2))),
            mobile_Fmax_kJ_mol_nm=float(force_norm[free_max]),
            mobile_Fmax_particle_index=free_max,
            all_particle_Fmax_kJ_mol_nm=float(force_norm.max()),
            all_particle_Fmax_particle_index=int(force_norm.argmax()),
            frozen_force_component_RMS_kJ_mol_nm=(
                float(np.sqrt(np.mean(force[~mobile] ** 2))) if len(frozen_ids) else None),
            frozen_Fmax_kJ_mol_nm=(float(force_norm[frozen_ids].max()) if len(frozen_ids) else None),
            frozen_Fmax_particle_index=(
                int(frozen_ids[np.argmax(force_norm[frozen_ids])]) if len(frozen_ids) else None),
        )
        return xyz, force, metrics

    xyz, force, metrics = evaluate()
    fixed_positions = xyz[~mobile].copy()

    def check_frozen(positions):
        if len(fixed_positions) and np.max(np.abs(positions[~mobile] - fixed_positions)) > 1e-10:
            raise ConvergenceError('A frozen coordinate moved; the mobility contract was violated.')

    def checkpoint(event, positions, values, **details):
        nonlocal sequence
        sequence += 1
        record = dict(run_id=run_id, sequence=sequence, cycle=cycle, event=event,
                      seconds=time.perf_counter()-started, tolerance_kJ_mol_nm=tolerance,
                      force_groups_mask=mask, mobile_particles=int(mobile.sum()),
                      frozen_particles=int((~mobile).sum()), **values, **details)
        check_frozen(positions)
        _atomic_npy(output/'latest.positions_nm.npy', positions)
        _atomic_json(output/'metrics.json', record)
        with (output/'history.jsonl').open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False)+'\n')
        return record

    def finish(positions, values):
        final = checkpoint('converged', positions, values, converged=True,
                           convergence_reason='independent_mobile_force_component_RMS_gate')
        _atomic_npy(output/'converged.positions_nm.npy', positions)
        _atomic_json(output/'converged.json', final)
        return final

    checkpoint('initial', xyz, metrics, converged=False)
    if metrics['mobile_force_component_RMS_kJ_mol_nm'] <= tolerance:
        return finish(xyz, metrics)

    def armijo_descent(positions, forces, values):
        """At most 20 accepted steepest-descent steps, each <=0.02 Angstrom."""
        positions = positions.copy()
        accepted = 0
        evaluations = 0
        rejected_nonfinite = 0
        for _ in range(20):
            if values['mobile_force_component_RMS_kJ_mol_nm'] <= tolerance:
                break
            norm_max = float(np.linalg.norm(forces[mobile], axis=1).max())
            if norm_max == 0:
                break
            direction = np.zeros_like(positions)
            direction[mobile] = forces[mobile] / norm_max
            slope = -float(np.sum(forces[mobile] * direction[mobile]))
            step_nm = .002
            old_energy = values['objective_energy_kJ_mol']
            numerical_slack = 1e-12 * max(1., abs(old_energy))
            found = False
            for _ in range(30):
                trial = positions + step_nm * direction
                context.setPositions(trial * unit.nanometer)
                evaluations += 1
                try:
                    trial_xyz, trial_force, trial_values = evaluate()
                except (FloatingPointError, mm.OpenMMException):
                    rejected_nonfinite += 1
                    step_nm *= .5
                    continue
                if trial_values['objective_energy_kJ_mol'] <= old_energy + 1e-4 * step_nm * slope + numerical_slack:
                    positions, forces, values = trial_xyz, trial_force, trial_values
                    accepted += 1
                    found = True
                    break
                step_nm *= .5
            if not found:
                context.setPositions(positions * unit.nanometer)
                break
        context.setPositions(positions * unit.nanometer)
        return positions, forces, values, dict(
            accepted_steps=accepted, objective_evaluations=evaluations,
            rejected_nonfinite_trials=rejected_nonfinite,
            max_particle_step_nm=.002,
        )

    while True:
        cycle += 1
        before_xyz, before_force, before = xyz.copy(), force.copy(), metrics.copy()
        reporter = _ProgressReporter(output, cycle)
        native_error = None
        try:
            mm.LocalEnergyMinimizer.minimize(context, tolerance, 500, reporter)
        except Exception as exc:
            native_error = f'{type(exc).__name__}: {exc}'
        try:
            xyz, force, metrics = evaluate()
            check_frozen(xyz)
            increase = metrics['objective_energy_kJ_mol'] - before['objective_energy_kJ_mol']
            if increase > 1e-8 * max(1., abs(before['objective_energy_kJ_mol'])):
                native_error = (native_error or '') + '; native pass increased the objective; restored prior checkpoint'
                context.setPositions(before_xyz * unit.nanometer)
                xyz, force, metrics = before_xyz, before_force, before
        except Exception as exc:
            native_error = (native_error or '') + f'; invalid native endpoint ({type(exc).__name__}: {exc}); restored prior checkpoint'
            context.setPositions(before_xyz * unit.nanometer)
            xyz, force, metrics = before_xyz, before_force, before
        checkpoint('native_pass', xyz, metrics, converged=False,
                   native_reporter_calls=reporter.calls, native_error=native_error)
        if metrics['mobile_force_component_RMS_kJ_mol_nm'] <= tolerance:
            return finish(xyz, metrics)

        rms_before = before['mobile_force_component_RMS_kJ_mol_nm']
        relative_force_drop = (rms_before - metrics['mobile_force_component_RMS_kJ_mol_nm']) / rms_before
        if native_error or reporter.calls < 500 or relative_force_drop < .01:
            xyz, force, metrics, descent = armijo_descent(xyz, force, metrics)
            checkpoint('armijo_recovery', xyz, metrics, converged=False,
                       native_reporter_calls=reporter.calls, native_error=native_error,
                       armijo=descent)
            if metrics['mobile_force_component_RMS_kJ_mol_nm'] <= tolerance:
                return finish(xyz, metrics)

        rms_now = metrics['mobile_force_component_RMS_kJ_mol_nm']
        energy_drop = before['objective_energy_kJ_mol'] - metrics['objective_energy_kJ_mol']
        relative_force_drop = (rms_before - rms_now) / rms_before
        energy_scale = max(1., abs(before['objective_energy_kJ_mol']))
        max_motion = float(np.linalg.norm(xyz[mobile]-before_xyz[mobile], axis=1).max())
        no_progress = (max_motion <= 1e-11 or
                       (relative_force_drop < 1e-4 and energy_drop <= 1e-10 * energy_scale))
        stalled_cycles = stalled_cycles + 1 if no_progress else 0
        checkpoint('cycle_complete', xyz, metrics, converged=False,
                   native_reporter_calls=reporter.calls, native_error=native_error,
                   relative_mobile_RMS_drop=relative_force_drop,
                   objective_energy_drop_kJ_mol=energy_drop,
                   max_mobile_displacement_this_cycle_nm=max_motion,
                   stalled_cycles=stalled_cycles)
        print(f'convergence cycle {cycle}: RMS={rms_now:.8g}, '
              f'mobile Fmax={metrics["mobile_Fmax_kJ_mol_nm"]:.8g}, '
              f'E={metrics["objective_energy_kJ_mol"]:.12g}, '
              f'stalled={stalled_cycles}', flush=True)
        if stalled_cycles >= 6:
            failure = checkpoint('failed_no_progress', xyz, metrics, converged=False,
                                 stalled_cycles=stalled_cycles,
                                 failure_reason='Repeated solver/recovery stagnation above the force tolerance')
            _atomic_json(output/'failed.json', failure)
            raise ConvergenceError(
                f'Solver stagnated above tolerance: mobile force-component RMS '
                f'{rms_now:.8g} > {tolerance:.8g} kJ/mol/nm. '
                f'Unconverged checkpoint: {output / "metrics.json"}')
