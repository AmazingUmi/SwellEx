"""Frozen 36-event single-hydrophone MAG holdout; never fits preprocessing.

Events were selected from the complete recording without range labels or model
errors. This module subsequently attaches official ship-range proxy labels.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import h5py
import numpy as np
from scipy.io import loadmat
from scripts.data_processing.kraken import sha256_file
from scripts.data_processing.niu2019_contract import NORMALIZATION, input_signature
from scripts.data_processing.niu2019_frontend import normalize_magnitude, received_magnitude

PHYSICAL_SHA = '4a754f32f13b84297ab3e867ab701f99e83108a5b5475b14e0f7d88a8c9d4a2a'
EVENT_SHA = 'bb536d3834d0df19a00c25abe471bbdcd21a646c28fc1e248bd7ed3a7d72f95c'
RAW_SHA = '67c5011ccc24043abfc556e4973e0039bbbb7da402a38d762c403d72ab4566db'
RANGE_SEMANTICS = 'Sproul-to-VLA ship distance interpolated at receiver capture midpoint; proxy, not underwater source position or emission time'
DEPTH_SEMANTICS = 'Official nominal deep-towed-source depth 54m; not time-resolved measured depth; Feng2018 approximates60m, not used to select a better proxy'
CAPTURE = {'fs_hz': 1500, 'samples': 10500, 'duration_s': 7, 'window': 'rectangular', 'demean': False,
           'zero_padding': False, 'native_bin_spacing_hz': '1/7', 'frequency_sampling_hz': 1,
           'fft_bin_stride': 7, 'temporal_averaging': False, 'scaling': 'abs(rfft)/10500',
           'adaptation': '5s observed S5 chirp plus1s guards; original Niu2019 airgun capture2s',
           'source_envelope_calibrated': False, 'persistent_CW_removed': False}


def write_json(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False); handle.write('\n')


def validate_events(report):
    if report.get('schema') != 'swellex-niu2019-received-events-v3' or report.get('all_labels_and_model_errors_unread') is not True:
        raise ValueError('Unapproved event manifest identity or selection provenance')
    events = report['events']
    if len(events) != 36 or len(report['groups']) != 6:
        raise ValueError('All36events in6groups required')
    windows = []
    expected_ids = [f'chirp-train-{i:02d}' for i in range(1,7)]
    for index, event in enumerate(events):
        if event['group_id'] != expected_ids[index//6] or event['pulse'] != index%6+1:
            raise ValueError('Event group/pulse order changed')
        expected_shape = 'LFM-up' if index%6 < 3 else 'HFM-up'
        if event['shape_hypothesis'] != expected_shape:
            raise ValueError('Frozen waveform-shape hypothesis changed')
        start, stop = event['capture_start_s'], event['capture_stop_s']
        if not np.isfinite([start,stop]).all() or not np.isclose(stop-start,7,rtol=0,atol=1e-9):
            raise ValueError('Capture must preserve7s support')
        a, b = int(round(start*1500)), int(round(stop*1500))
        if abs(a-start*1500) > 1e-6 or abs(b-stop*1500) > 1e-6 or not 0 <= a < b <= 6750000 or b-a != 10500:
            raise ValueError('Capture boundaries do not coincide with valid samples')
        if windows and a < windows[-1][1]:
            raise ValueError('Frozen received event windows overlap or are reordered')
        windows.append((a,b))
    return events, windows


def range_table(path):
    lines = Path(path).read_text().splitlines()[1:]
    records = [line.split() for line in lines if line.strip()]
    if not records or records[0][:3] != ['131','23:15','0']:
        raise ValueError('S5 label origin must match officialJ13123:15 recording start')
    origin = 131*86400+23*3600+15*60
    times=[]; values=[]
    for row in records:
        day=int(row[0]); hour, minute = map(int,row[1].split(':'))
        relative = day*86400+hour*3600+minute*60-origin
        duration = float(row[2])*60
        if relative != duration:
            raise ValueError('Absolute label clock disagrees with declared duration')
        times.append(duration); values.append(float(row[3]))
    times=np.asarray(times,np.float64); values=np.asarray(values,np.float64)
    if not np.isfinite(times).all() or not np.isfinite(values).all() or (np.diff(times)<=0).any() or (values<0).any():
        raise ValueError('Invalid official range table')
    return times, values


def load_plan(path):
    p=json.loads(Path(path).read_text())
    keys={'schema','physical_plan_sha256','event_manifest','event_manifest_sha256','raw_audio','range_table','positions','inputs'}
    if not isinstance(p,dict) or set(p)!=keys or p['schema']!='swellex-niu2019-measured-plan-v1':
        raise ValueError('Unknown or missing measured plan fields')
    if p['physical_plan_sha256']!=PHYSICAL_SHA or p['event_manifest_sha256']!=EVENT_SHA or sha256_file(p['event_manifest'])!=EVENT_SHA:
        raise ValueError('Unapproved physical/event preregistration')
    if set(p['inputs'])!={p['raw_audio'],p['range_table'],p['positions']} or p['inputs'].get(p['raw_audio'])!=RAW_SHA:
        raise ValueError('Measured inputs must be exactly pinned audio, range, geometry')
    if any(not Path(v).is_absolute() for v in p['inputs']): raise ValueError('Inputs must be absolute')
    if not p['raw_audio'].endswith('/events/S5/vla_matfiles/S5_VLA_NO_21.mat') or not p['range_table'].endswith('/events/range/RangeEventS5/SproulToVLA.S5.txt') or not p['positions'].endswith('/positions/positions_vla.txt'):
        raise ValueError('Wrong recording/receiver/label identity')
    for name,digest in p['inputs'].items():
        if sha256_file(name)!=digest: raise ValueError('Measured input SHA mismatch: '+name)
    return p


def generate_niu2019_measured(plan_path, output_dir, *, inputs=None):
    plan_path=Path(plan_path).resolve(); p=load_plan(plan_path)
    if inputs is not None and inputs!=p['inputs']: raise ValueError('Outer input map mismatch')
    events, windows=validate_events(json.loads(Path(p['event_manifest']).read_text()))
    output=Path(output_dir).resolve(); output.mkdir(exist_ok=False)
    report={'schema':'swellex-niu2019-measured-result-v1','status':'RUNNING','physical_plan_sha256':PHYSICAL_SHA,
            'plan_sha256':sha256_file(plan_path),'event_manifest_sha256':EVENT_SHA,'inputs':p['inputs'],
            'implementation_sha256':{name:sha256_file(Path(__file__).parent/name) for name in ('niu2019_measured.py','niu2019_frontend.py','niu2019_contract.py')},
            'event_windows_frozen_before_range_reads':True,'labels_read_for_final_holdout_only':True,
            'no_label_or_model_based_sample_selection':True,'source_envelope_calibrated':False,'capture':CAPTURE}
    try:
        shutil.copyfile(plan_path,output/'data-plan.json');shutil.copyfile(p['event_manifest'],output/'event-manifest.json')
        write_json(output/'partitions.json',{'train_indices':[],'val_indices':[],'test_indices':list(range(36)),
                                          'source_segment_idx':list(range(1,37)),'unit':'complete frozen received event list'})
        geometry=np.loadtxt(p['positions'],ndmin=2)[::-1,1]
        if geometry.shape!=(21,) or float(geometry[20])!=212.25: raise ValueError('Measured hydrophone21 depth mismatch')
        signal=np.asarray(loadmat(p['raw_audio'],variable_names=['x'],simplify_cells=True)['x']).reshape(-1)
        if signal.size!=6750000 or not np.isfinite(signal).all(): raise ValueError('Audio duration/finite contract mismatch')
        frequency=np.arange(200,401,dtype=np.float64)
        raw=np.stack([received_magnitude(signal,fs_hz=1500,start_sample=a,stop_sample=b,frequency_hz=frequency) for a,b in windows])
        x,counters=normalize_magnitude(raw)
        center=np.asarray([(a+b)/3000 for a,b in windows],np.float64)
        times,ranges=range_table(p['range_table'])
        labels=np.interp(center,times,ranges,left=np.nan,right=np.nan)
        if not np.isfinite(labels).all(): raise ValueError('Official range times do not cover every frozen event')
        signature=input_signature(frequency);path=output/'heldout.h5'
        with h5py.File(path,'x') as h5:
            h5.attrs.update(pack='base_pack',schema='swellex-niu2019-mag-v1',method='MAG',model_family='Niu2019',
                            domain='measured',role='heldout',physical_plan_sha256=PHYSICAL_SHA,event_manifest_sha256=EVENT_SHA,
                            input_signature_json=json.dumps(signature,sort_keys=True),normalization_policy_json=json.dumps(NORMALIZATION,sort_keys=True),
                            normalization_counters_json=json.dumps(counters),range_label_semantics=RANGE_SEMANTICS,depth_label_semantics=DEPTH_SEMANTICS,
                            capture_provenance_json=json.dumps(CAPTURE,sort_keys=True),input_files_json=json.dumps(p['inputs'],sort_keys=True),
                            chirp_shape_semantics='Inferred LFM-up/HFM-up track shape; primary literature confirms both kinds, not exact transmitted waveform calibration',
                            recording_start_utc='1996-J131 23:15:00 UTC',nominal_source_depth_m=54.)
            h5.create_dataset('X',data=x);h5.create_dataset('raw_magnitude',data=raw)
            h5.create_dataset('y_range_km',data=labels.astype(np.float32)[:,None])
            h5.create_dataset('nominal_source_depth_m',data=np.full((36,1),54.,np.float32))
            h5.create_dataset('frequency/freq_hz',data=frequency)
            for name,data in [('window_start_s',[a/1500 for a,b in windows]),('window_stop_s',[b/1500 for a,b in windows]),('window_center_s',center)]:
                h5.create_dataset('time/'+name,data=np.asarray(data,np.float64))
            for name,data in [('event_id',[f"{e['group_id']}-pulse-{e['pulse']:02d}" for e in events]),('group_id',[e['group_id'] for e in events]),('chirp_shape',[e['shape_hypothesis'] for e in events])]:
                h5.create_dataset('event/'+name,data=data,dtype=h5py.string_dtype('utf-8'))
            for split,idx in [('train',[]),('val',[]),('test',list(range(36)))]:
                h5.create_dataset('split/'+split+'_indices',data=np.asarray(idx,np.int64))
            h5.create_dataset('split/source_segment_idx',data=np.arange(1,37,dtype=np.int64))
        load_plan(plan_path)
        if sha256_file(plan_path)!=report['plan_sha256']:raise ValueError('Measured plan changed during generation')
        report.update(status='PASS',heldout={'path':str(path),'sha256':sha256_file(path),'input_signature':signature,'rows':list(range(36))},
                      sample_counts={'heldout':36,'groups':6},all_event_rows_retained=True,normalization_counters=counters,
                      range_label_semantics=RANGE_SEMANTICS,depth_label_semantics=DEPTH_SEMANTICS,nominal_source_depth_m=54.)
    except BaseException as exc:
        report.update(status='FAIL',error=f'{type(exc).__name__}: {exc}');raise
    finally:write_json(output/'data-result.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path)
    args=p.parse_args();r=generate_niu2019_measured(args.plan,args.output_dir)
    print(json.dumps({'status':r['status'],'heldout_sha256':r['heldout']['sha256'],'sample_counts':r['sample_counts']}))


if __name__=='__main__':main()
