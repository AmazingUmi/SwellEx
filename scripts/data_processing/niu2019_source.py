"""Independent label-blind Niu2019 simulation MAG bank; no measured inputs.

This is a disclosed SwellEx physical-prior and compute-budget adaptation. It
preserves the paper's noiseless single-hydrophone magnitude source frontend.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import h5py
import numpy as np
from scripts.data_processing.kraken import run_kraken_field, sha256_file
from scripts.data_processing.niu2019_contract import NORMALIZATION, input_signature
from scripts.data_processing.niu2019_frontend import normalize_magnitude

PLAN_SHA = '4a754f32f13b84297ab3e867ab701f99e83108a5b5475b14e0f7d88a8c9d4a2a'
BASE_SHA = '62d7b8e2d12de518c38e28c777fc34d9fbcd6c8ba390d6c461535b00c30ec9f0'
SCHEMA = 'swellex-niu2019-source-plan-v1'


def write_json(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    keys = {'schema', 'profile', 'physical_plan', 'physical_plan_sha256', 'input_env',
            'build_manifest', 'inputs', 'workers', 'gate_evidence'}
    if not isinstance(plan, dict) or set(plan) != keys or plan['schema'] != SCHEMA:
        raise ValueError('Unknown or missing source plan fields')
    if plan['profile'] not in ('gate', 'formal') or type(plan['workers']) is not int or not 1 <= plan['workers'] <= 4:
        raise ValueError('Invalid source profile/worker budget')
    if plan['physical_plan_sha256'] != PLAN_SHA or sha256_file(plan['physical_plan']) != PLAN_SHA:
        raise ValueError('Physical plan differs from accepted preregistration')
    if plan['profile'] == 'gate' and plan['gate_evidence'] is not None:
        raise ValueError('Gate cannot claim a previous gate')
    if plan['profile'] == 'formal':
        evidence = plan['gate_evidence']
        if not isinstance(evidence, dict) or set(evidence) != {'path', 'sha256'}:
            raise ValueError('Formal source generation requires pinned gate evidence')
        if sha256_file(evidence['path']) != evidence['sha256']:
            raise ValueError('Gate evidence SHA mismatch')
        result = json.loads(Path(evidence['path']).read_text())
        if result.get('status') != 'PASS' or result.get('profile') != 'gate' or result.get('physical_plan_sha256') != PLAN_SHA:
            raise ValueError('Prior physical gate is not PASS')
        if result.get('implementation_sha256') != implementation_hashes():
            raise ValueError('Physical gate implementation differs from current source')
    verify_inputs(plan)
    return plan


def implementation_hashes():
    root = Path(__file__).parent
    return {name: sha256_file(root/name) for name in ('niu2019_source.py', 'niu2019_frontend.py', 'niu2019_contract.py', 'kraken.py')}


def verify_inputs(plan, inputs=None):
    if inputs is not None and inputs != plan['inputs']:
        raise ValueError('Outer and inner input maps disagree')
    pinned = plan['inputs']
    if not isinstance(pinned, dict) or len(pinned) != 5 or any(not Path(p).is_absolute() for p in pinned):
        raise ValueError('Exactly five absolute environment/build/source/binary inputs required')
    if pinned.get(plan['input_env']) != BASE_SHA:
        raise ValueError('Unreviewed base environment')
    for path, digest in pinned.items():
        if sha256_file(path) != digest:
            raise ValueError('Pinned input SHA mismatch: '+path)
    build = json.loads(Path(plan['build_manifest']).read_text())
    required = {plan['input_env'], plan['build_manifest']}
    for item in (build['source_manifest'], *build['binaries'].values()):
        required.add(item['path'])
        if pinned.get(item['path']) != item['sha256']:
            raise ValueError('Toolchain dependency omitted or changed')
    if set(pinned) != required:
        raise ValueError('Unexpected source input set')


def environment_draws(physical, profile):
    names = physical['draw_order']
    priors = physical['independent_uniform_priors']
    low = np.asarray([priors[k]['low'] for k in names], np.float64)
    high = np.asarray([priors[k]['high'] for k in names], np.float64)
    if profile == 'formal':
        values = np.random.Generator(np.random.PCG64(2026)).uniform(low, high, size=(24, 6))
        ids = [f'env-{i:03d}' for i in range(24)]
        splits = ['train']*16+['val']*4+['test']*4
    elif profile == 'gate':
        nominal = np.asarray([216.5, 23.5, 1, 1.76, .2, 1])
        vectors = [nominal.copy()]
        ids = ['gate-nominal']
        for index, name in enumerate(names):
            for tag, bound in (('low', low), ('high', high)):
                vector = nominal.copy(); vector[index] = bound[index]
                vectors.append(vector); ids.append('gate-'+name+'-'+tag)
        vectors.extend((low, high)); ids.extend(('gate-all-low', 'gate-all-high'))
        values = np.stack(vectors); splits = ['gate']*len(ids)
    else:
        raise ValueError('Unsupported profile')
    if len({tuple(v) for v in values}) != len(values):
        raise ValueError('Duplicate environments; no resampling permitted')
    return [{'id': identity, 'split': split, 'parameters': dict(zip(names, vector.tolist(), strict=True))}
            for identity, split, vector in zip(ids, splits, values, strict=True)]


def acoustic_inputs(base_text, parameters, frequency_hz, depths, ranges):
    p = parameters
    water = p['water_depth_m']; bottom = water+p['sediment_thickness_m']; basement = bottom+800
    if not np.isfinite(list(p.values())).all() or min(p.values()) <= 0 or not max(max(depths), 212.25) < water:
        raise ValueError('Invalid environment/receiver/source immersion; no redraw')
    if not 200.162 < water or not 1488.26 < 1572.368*p['sediment_cp_multiplier'] or not 1593.016*p['sediment_cp_multiplier'] < 1881*p['mudstone_cp_multiplier'] < 5200:
        raise ValueError('Unreviewed layer geometry/sound-speed ordering')
    lines = base_text.splitlines()
    terminal = next(i for i, line in enumerate(lines) if line.strip().startswith('216.500'))
    ssp = lines[5:terminal]
    sd = ' '.join(f'{float(v):.12g}' for v in depths)
    rr = ' '.join(f'{float(v):.12g}' for v in ranges)
    env = ["'Niu2019 SwellEx independent random environment'", f'{frequency_hz:.12g}', '3', "'CVF'", f'1000 0 {water:.12g}', *ssp,
           f'{water:.12g} 1488.26 /', f'100 0 {bottom:.12g}',
           f"{water:.12g} {1572.368*p['sediment_cp_multiplier']:.12g} 0 {p['sediment_density_g_cm3']:.12g} {p['sediment_attenuation_db_per_km_hz']:.12g} 0",
           f"{bottom:.12g} {1593.016*p['sediment_cp_multiplier']:.12g} 0 {p['sediment_density_g_cm3']:.12g} {p['sediment_attenuation_db_per_km_hz']:.12g} 0",
           f'1500 0 {basement:.12g}', f"{bottom:.12g} {1881*p['mudstone_cp_multiplier']:.12g} 0 2.06 .06 0",
           f"{basement:.12g} {3245.8*p['mudstone_cp_multiplier']:.12g} 0 2.06 .06 0", "'A' 0",
           f'{basement:.12g} 5200 0 2.66 .02 0', '100 1650', '10', str(len(depths)), sd, '1', '212.25']
    flp = ["'Niu2019 full complex single-hydrophone field'", "'RAO'", '9999', '1', '0', str(len(ranges)), rr,
           str(len(depths)), sd, '1', '212.25', '1', '0']
    return '\n'.join(env)+'\n', '\n'.join(flp)+'\n'


def checked_pressure(field, frequency, depths, ranges):
    if not np.array_equal(field.frequencies_hz, [frequency]) or not np.array_equal(field.source_depths_m, np.asarray(depths, np.float32)) or not np.array_equal(field.receiver_depths_m, [212.25]):
        raise ValueError('FIELD frequency/depth coordinates mismatch')
    expected = np.asarray(ranges, np.float64)*1000
    if field.ranges_m.shape != expected.shape or not np.allclose(field.ranges_m, expected, rtol=0, atol=1e-7):
        raise ValueError('FIELD range coordinates mismatch')
    a = field.pressure
    if a.shape != (1, len(depths), 1, len(ranges)) or not np.isfinite(a).all() or not np.any(np.abs(a) > 0):
        raise ValueError('Invalid, empty-mode, zero, or nonfinite pressure field')
    return a[0, :, 0, :].reshape(-1)


def generate_niu2019_source(plan_path, output_dir, *, inputs=None):
    plan_path = Path(plan_path).resolve(); output = Path(output_dir).resolve()
    plan = load_plan(plan_path); verify_inputs(plan, inputs)
    output.mkdir(exist_ok=False)
    result = {'schema': 'swellex-niu2019-source-result-v1', 'status': 'RUNNING', 'profile': plan['profile'],
              'physical_plan_sha256': PLAN_SHA, 'plan_sha256': sha256_file(plan_path), 'inputs': plan['inputs'],
              'implementation_sha256': implementation_hashes(), 'all_measured_inputs_unread': True,
              'python': sys.version, 'executable': sys.executable, 'numpy': np.__version__, 'h5py': h5py.__version__, 'platform': platform.platform()}
    try:
        shutil.copyfile(plan_path, output/'data-plan.json')
        shutil.copyfile(plan['physical_plan'], output/'physical-plan.json')
        physical = json.loads(Path(plan['physical_plan']).read_text())
        envs = environment_draws(physical, plan['profile'])
        write_json(output/'environments.json', envs)
        formal = plan['profile'] == 'formal'
        frequencies = np.arange(200, 401, dtype=np.float64) if formal else np.asarray([200., 300., 400.])
        depths = list(range(2, 61, 2)) if formal else [2, 54, 60]
        ranges = [i/10 for i in range(5, 101)] if formal else [.5, 1., 10.]
        per_env = len(depths)*len(ranges); n = per_env*len(envs)
        signature = input_signature(frequencies)
        rawdir = output/'solver'; rawdir.mkdir()
        base_text = Path(plan['input_env']).read_text()
        rows = {'train': [], 'val': [], 'test': [], 'gate': []}
        env_ids = []; coordinates = []; source_depths = []; source_ranges = []
        for i, env in enumerate(envs):
            rows[env['split']].extend(range(i*per_env, (i+1)*per_env))
            env_ids.extend([env['id']]*per_env)
            coordinates.extend([f'depth-{d:03d}-range-{r:03d}' for d in range(len(depths)) for r in range(len(ranges))])
            source_depths.extend([d for d in depths for _ in ranges]); source_ranges.extend(ranges*len(depths))
        write_json(output/'partitions.json', {'rows': rows, 'unit': 'entire independently drawn environment', 'environments': envs})
        h5_path = output/'source.h5'; counters = {'constant_global_rows': 0, 'zero_max_segments': 0}
        artifact_records = []; started = time.monotonic()
        with h5py.File(h5_path, 'x') as h5:
            h5.attrs.update(pack='base_pack', schema='swellex-niu2019-mag-v1', method='MAG', model_family='Niu2019', profile=plan['profile'],
                            domain='simulation', role='source', source_noise_added=False, normalization_policy_json=json.dumps(NORMALIZATION, sort_keys=True),
                            input_signature_json=json.dumps(signature, sort_keys=True), physical_plan_sha256=PLAN_SHA,
                            pressure_convention='producer native: exp(+i omega t), outgoing exp(-ikr), relative 1m; not calibrated Pa',
                            source_spectrum='flat unit magnitude, noiseless; Niu2019 p217 Fig9 and p218 SecIII D4')
            for name, dtype in (('pressure', 'c8'), ('raw_magnitude', 'f4'), ('X', 'f4')):
                h5.create_dataset(name, (n, len(frequencies)), dtype=dtype, chunks=(min(256, n), len(frequencies)), compression='gzip', compression_opts=1)
            h5.create_dataset('y_range_km', data=np.asarray(source_ranges, np.float32)[:, None])
            h5.create_dataset('source_depth_m', data=np.asarray(source_depths, np.float32)[:, None])
            h5.create_dataset('environment_id', data=env_ids, dtype=h5py.string_dtype('utf-8'))
            h5.create_dataset('coordinate_id', data=coordinates, dtype=h5py.string_dtype('utf-8'))
            h5.create_dataset('frequency/freq_hz', data=frequencies)
            for split in rows:
                h5.create_dataset('split/'+split+'_indices', data=np.asarray(rows[split], np.int64))
            h5.attrs['inputs_manifest_json'] = json.dumps(plan['inputs'], sort_keys=True)
            h5.attrs['environment_manifest_json'] = json.dumps(envs, sort_keys=True)
            h5.attrs['solver_build_manifest_json'] = Path(plan['build_manifest']).read_text()
            def solve(task):
                env_index, frequency_index = task
                env = envs[env_index]; frequency = float(frequencies[frequency_index])
                directory = rawdir/env['id']/f'frequency-{int(frequency):03d}'
                directory.mkdir(parents=True, exist_ok=False)
                envtext, flptext = acoustic_inputs(base_text, env['parameters'], frequency, depths, ranges)
                envpath = directory/'input.env'; flppath = directory/'input.flp'
                envpath.write_text(envtext); flppath.write_text(flptext)
                field = run_kraken_field(env_path=envpath, flp_path=flppath, output_dir=directory/'run',
                                        build_manifest=plan['build_manifest'], build_manifest_sha256=plan['inputs'][plan['build_manifest']],
                                        expected_frequencies_hz=[frequency])
                pressure = checked_pressure(field, frequency, depths, ranges)
                return env_index, frequency_index, pressure, {
                    'environment_id': env['id'], 'frequency_hz': frequency,
                    'env': {'path': str(envpath), 'sha256': sha256_file(envpath)},
                    'flp': {'path': str(flppath), 'sha256': sha256_file(flppath)}, 'run_path': str(directory/'run')}
            tasks = [(e, f) for e in range(len(envs)) for f in range(len(frequencies))]
            with ThreadPoolExecutor(max_workers=plan['workers']) as pool:
                for completed, (e, f, pressure, record) in enumerate(pool.map(solve, tasks), 1):
                    h5['pressure'][e*per_env:(e+1)*per_env, f] = pressure
                    artifact_records.append(record)
                    if completed % 50 == 0 or completed == len(tasks):
                        h5.flush()
                        print(json.dumps({'completed_solver_calls': completed, 'total_solver_calls': len(tasks), 'elapsed_s': time.monotonic()-started}), flush=True)
            for first in range(0, n, 512):
                pressure = h5['pressure'][first:first+512]
                magnitude = np.abs(pressure).astype(np.float32)
                if np.any(np.max(magnitude, axis=1) == 0):
                    raise ValueError('All-zero full-band row; retain failure, never drop/retry coordinate')
                x, stats = normalize_magnitude(magnitude)
                h5['raw_magnitude'][first:first+512] = magnitude; h5['X'][first:first+512] = x
                for key in counters: counters[key] += stats[key]
            h5.attrs['normalization_counters_json'] = json.dumps(counters)
        write_json(output/'solver-manifest.json', artifact_records)
        verify_inputs(plan, inputs)
        if sha256_file(plan_path) != result['plan_sha256'] or implementation_hashes() != result['implementation_sha256']:
            raise ValueError('Source plan or implementation changed during generation')
        result.update(status='PASS', source={'path': str(h5_path), 'sha256': sha256_file(h5_path), 'input_signature': signature,
                                           'train_rows': rows['train'], 'validation_rows': rows['val'], 'simulation_test_rows': rows['test']},
                      sample_counts={key: len(value) for key, value in rows.items()}, total_samples=n,
                      solver_calls=len(artifact_records), normalization_counters=counters,
                      environment_manifest_sha256=sha256_file(output/'environments.json'),
                      solver_manifest_sha256=sha256_file(output/'solver-manifest.json'), elapsed_s=time.monotonic()-started)
    except BaseException as exc:
        result.update(status='FAIL', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(output/'data-result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True); parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    result = generate_niu2019_source(args.plan, args.output_dir)
    print(json.dumps({k: result[k] for k in ('status', 'profile', 'total_samples', 'solver_calls')}))


if __name__ == '__main__': main()
