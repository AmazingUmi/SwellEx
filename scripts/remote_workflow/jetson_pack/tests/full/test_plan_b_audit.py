"""Synthetic F-02 bytes through the V7 probe and the twelve real-file audit paths.

Only the historical CSV binding is replaced. No data, runtime or device is opened.
"""
import csv
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from textwrap import indent
import unittest
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.analysis.plan_b_tables import audit_memory
from scripts.remote_workflow.jetson_pack.dispatch import cli, plan as ep
from scripts.remote_workflow.jetson_pack.tests.unit.test_plan_b_dispatch import formal_plan
from scripts.remote_workflow.jetson_pack.tests.unit.test_plan_b_worker import capture, threads
from scripts.remote_workflow.jetson_pack.verification import haiqin, plan_b_audit as audit

NS = 10**9
BASE = dict(settle_start_ns=0, idle_start_ns=60*NS, end_ns=90*NS, samples=[[60*NS,40],[89*NS,42]], mean_tj_c=41)
VID = "offline-v01"
RUN = "offline-starts"
ASSETS = ("cpk_Q3_full","cpk_Q3_sparse")
ROUTES = [(cid,b) for cid in ASSETS for b in ("cpu1","trt_accel")]
KEYS = [["15W",r,"memory_startup",b,cid] for r in (1,2,3) for cid,b in ROUTES]
DEPS = [(cid,b) for cid in ASSETS for b in ("cpu1","gpu_native_fp32","trt_accel")]


def cool(s):
    return dict(start_ns=s*NS, end_ns=(s+30)*NS, samples=[[s*NS,45],[(s+30)*NS,43]], elapsed_s=30,target_c=44)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))
    return ep.sha256_file(path)


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return ep.sha256_file(path)


def inventory(root):
    return {p.relative_to(root).as_posix():dict(size=p.stat().st_size,sha256=ep.sha256_file(p))
            for p in root.rglob("*") if p.is_file()}


def arrays(root):
    index = [0,1,2,57,698,699,0]
    wrap = dict(sequence=index,steps=[dict(window_idx=i,ulp=0,max_abs_diff=0) for i in index],
                max_abs_diff=0,max_ulp=0,status="PASS",tested_699_to_0_wraparound=True)
    platform = dict(host="test",machine="test",python="test",numpy="test",source_sha256="0"*64,
                    pressure_sha256="1"*64,h5_sha256="2"*64)
    groups = dict(platform=platform)
    for name, seq in (("h5",list(range(700))),("continuous",[*range(50),57]),("wrap",index),("zeros",[0,1,2])):
        n = len(seq)
        group = groups[name] = dict(indices=seq,max_abs=[0]*n)
        if name != "h5":
            group["max_ulp"] = [0]*n
        for i, side in enumerate(("left","right")):
            path = root/f"raw/v3/{name}_{side}.bin"
            path.parent.mkdir(parents=True,exist_ok=True)
            shape = [n,1,2,231,64]
            with path.open("wb") as fp:
                if name == "zeros":
                    fp.write(struct.pack("<III",0 if i else 0x80000000,0x3f800000+i,0xbf800000+i))
                    shape = [3]
                    group.update(max_abs=[0,2**-23,2**-23],max_ulp=[0,1,1])
                else:
                    fp.truncate(n*2*231*64*4)
            group[side] = dict(relpath=path.relative_to(root).as_posix(),shape=shape,dtype="<f4",
                               size_bytes=path.stat().st_size,sha256=ep.sha256_file(path))
    return dict(q3_functional_sequence=wrap,max_ulp=0,sequence_validation=dict(ok=True),v3_arrays=groups)


def fp(gpu):
    precision = dict(api="allow_tf32" if gpu else "cpu_only", cuda_used=gpu,amp_enabled=False,
                     matmul_tf32=False,cudnn_tf32=False,env={})
    return dict(precision_record=precision,torch_num_threads=1,torch_num_interop_threads=1)


def fidelity(root, identity):
    template, configs = audit._configs()
    bundle = template["bundle_files"]
    deps = []
    history = [dict(source_segment_idx=i,window_center_s=3602.5+i,pred_range_km=1.,true_range_km=1.)
               for i in range(700)]
    for cid in ("cpk_Q3_full","cpk_Q3_sparse"):
        cfg = configs[cid]
        cfg["prediction_sha256"] = table(root/f"raw/fidelity/{cid}__historical.csv",history)
    for cid, backend in DEPS:
        cfg = configs[cid]
        name = cid+"__"+backend
        accel = backend == "trt_accel"
        asset = dict(config_id=cid,backend=backend,density=cfg["density"],weight_sha256=bundle[cfg["artifact_relpath"]],
                     engine_sha256=bundle[f"engines/{name}.engine"] if accel else None,
                     build_sha256=bundle[f"fidelity/trt_builds/{cid}__fp16_probe/build_meta.json"] if accel else None)
        csvpath, recpath = f"raw/fidelity/{name}.csv", f"raw/fidelity/{name}.json"
        shift = 2**-14 if accel else 0
        raw = [dict(r,window_idx=i,pred_range_km=1+shift,ref_range_km=1.,abs_err_true_m=shift*1000,
                    abs_diff_ref_m=shift*1000) for i,r in enumerate(history)]
        predsha = table(root/csvpath,raw)
        measured = threads(backend!="cpu1")
        rec = dict(**identity, config_id=cid,backend=backend,asset_identity=asset,status="PASS",is_formal=True,
                   num_windows=700,all_finite=True,fp32_info=fp(backend!="cpu1"),threads_actual=measured,
                   engine_sha256=asset["engine_sha256"],pred_csv_sha256=predsha,
                   bundle_manifest_sha256=ep.canonical_sha256(bundle),mae_m=shift*1000,ref_mae_m=0,rmse_m=shift*1000,
                   abs_delta_mae_m=shift*1000,p99_abs_diff_m=shift*1000,max_abs_diff_m=shift*1000,
                   gate_basis="jetson_gpu_native_fp32" if accel else "historical_csv")
        dep = dict(dep_id=name,config_id=cid,backend=backend,asset_identity=asset,threads_actual=measured,
                   method="execute_r2",status="PASS", prediction_file=csvpath,prediction_sha256=predsha,
                   record_file=recpath,record_sha256=save(root/recpath,rec),discrete=False,
                   reference_sha256=deps[-1]["prediction_sha256"] if accel else cfg["prediction_sha256"],
                   mae_m=shift*1000,delta_mae_m=shift*1000,elapsed_s=4,cooldown=cool(100+40*len(deps)))
        if accel:
            dep["precision_audit_summary"] = dict(status="PASS",requested_mode="fp16",internal_precision="not_fully_known")
        deps.append(dep)
    return deps, (template, configs)


def startup(folder, identity, key, dep, kind):
    folder.mkdir(parents=True)
    _, rnd, _, backend, cid = key
    gpu = backend == "trt_accel"
    loader = "trt_host" if gpu else "legacy_checkpoint"
    child, rows, events, _, ticks, _ = capture(backend)
    i = KEYS.index(key)
    pid, offset = 100+i, (400+i*60)*NS
    route = dict(backend=backend, config_id=cid,loader_variant=loader)
    val = 1+2**-14 if gpu else 1.
    info = child["precision_info"]
    info.update(**fp(gpu),asset_identity=dep["asset_identity"])
    info["process_identity"]["pid"] = pid
    events[0]["detail"].update(route,evidence=dict(kind=kind,host="offline",r2_id=identity["r2_id"],plan_id=identity["plan_id"]))
    events[4]["detail"].update(loader_variant=loader)
    events[7]["detail"].update(pred_range_km=val)
    events[12]["detail"].update(steady_windows=49)
    if gpu:
        for idx, device in ((6,"ready"), (8,"first"), (12,"warm"), (-1,"end"))[::-1]:
            events.insert(idx,dict(phase="x_device_"+device,t_mono_ns=events[idx]["t_mono_ns"]-1,detail={}))
    durations = {}
    for j,event in enumerate(events):
        event["pid"] = pid
        event["t_mono_ns"] += offset
        for field in ("counter_start_ns","counter_end_ns"):
            if field in event["detail"]:
                event["detail"][field] += offset
        if j:
            durations.setdefault(event["phase"]+"_since_prev_ms",(event["t_mono_ns"]-events[j-1]["t_mono_ns"])/1e6)
    spans = dict(first_window_ms=10,startup_to_ready_ms=99,process_start_to_first_scalar_ms=129)
    durations.update(spans)
    phases = folder/"phase_events.jsonl"
    phases.write_text("".join(json.dumps(e)+"\n" for e in events))
    rss = 2**25
    for row in rows:
        row.update(pid=pid,t_mono_ns=row["t_mono_ns"]+offset,pid_ok=1,proc_gone=0,threads=2,
                   final_read=int(row["final_read"]), vm_rss_bytes=rss, vm_hwm_bytes=rss,
                   swap_free_bytes=0,mem_available_bytes=2*rss,requested_interval_ms=20)
    hashes = dict(rss_trace_sha256=table(folder/"rss_trace.csv",rows),phase_events_sha256=ep.sha256_file(phases))
    table(folder/"prediction_check.csv",[dict(seq_idx=j,window_idx=300+j,pred_range_km=val,is_finite=1,**route)
                                         for j in range(50)])
    e = dict(**route,child_pid=pid,start_ticks=ticks,n_rows=660,kind=kind,launch_ns=offset,
             child_exit_code=0,virtual_clock=False,window_start=300,window_count=50,warmup_windows=10,
             warmup_min_seconds=2,sample_interval_ms=20,steady_observe_s=10,post_exit_recheck=True,
             slim_payload_path=None,engine_sha256=dep["asset_identity"]["engine_sha256"],
             engine_path=str(ep.JETSON_ROOT/"bundle/engines"/f"{cid}__trt_accel.engine") if gpu else None)
    same = dict(r2_id=identity["r2_id"],plan_id=identity["plan_id"])
    env = dict(**same,task_id=f"15W__run__plan_b_v01__{i+1:02d}",mode="15W",execution_env="formal",
               effective_parameters=e,status="PASS")
    snapshot = dict(read_ns=10,mem_available_bytes=2*rss,swap_free_bytes=0,tj_c=40,oom_kill=0)
    rec = dict(child_pid=pid,child_exit_code=0,measured_after_child_exit=True,pause_next_round=False,recovered=True,
               details=dict(failure_codes=[]),pre_baseline=dict(snapshot,t_mono_ns=offset-20),
               post_baseline=dict(snapshot,t_mono_ns=offset+14*NS))
    save(folder/"post_exit_recovery.json",dict(**env,**rec))
    thermal = cool(415+i*60)
    save(folder/"thermal.json",thermal)
    packed = dict(**same,**hashes,**route,**spans,kind=kind,host="offline",round=rnd,power_mode="15W",pid=pid,start_ticks=ticks,
                  exit_code=0,status="ok",row_type="asset",attempt=1,threads_max=2,launch_to_first_scalar_ms=130,
                  peak_is_sampling_lower_bound=1,vmhwm_final_bytes=rss,rss_last_bytes=rss,mem_available_min_bytes=2*rss,
                  startup_sampled_rss_max_bytes=rss,sampled_rss_max_bytes=rss,steady_rss_median_bytes=rss,
                  steady_rss_p95_bytes=rss,steady_rss_sampled_peak_bytes=rss,steady_rss_last_bytes=rss)
    def coverage(count):
        return dict(complete=count,partial=0,outside=660-count,invalid=0)
    analysis = dict(ok=True,failures=[],startup_max_is_sampling_lower_bound=True,mem_available_min_bytes=2*rss,
                    startup_sampled_max_bytes=rss,sampled_rss_max_bytes=rss,vmhwm_final_bytes=rss,rss_last_bytes=rss,
                    startup_coverage=coverage(4),steady_coverage=coverage(545),active_coverage=coverage(40),
                    waiting_coverage=coverage(505),steady_state=dict(n_samples=545,rss_median_bytes=rss,
                        rss_p95_bytes=rss,rss_sampled_peak_bytes=rss,rss_last_bytes=rss),
                    active_burst=dict(complete=40,duration_ns=800000000,post_burst_ns=10090000000,
                                      rss_median_bytes=rss,rss_p95_bytes=rss))
    save(folder/"memory_startup_row.json", dict(**env,**hashes,**route,pid=pid,start_ticks=ticks,n_rows=660,
         vm_hwm_bytes=rss,steady_rss_median_bytes=rss,precision_info=info,phase_durations_ms=durations,
         prediction_ok=True,v4_prediction_sha256=dep["prediction_sha256"],memory_startup_row=packed,trace_analysis=analysis))
    return dict(effective_parameters=e,cooldown=thermal,idle_mean_tj_c=41,summary=dict(steady_rss_median_bytes=rss))


def verification_fixture(root, plan):
    identity = dict(mode="15W",verification_id=VID,r2_id=plan["r2_id"],plan_id=plan["plan_id"])
    deps, config = fidelity(root,identity)
    doc = dict(**identity,execution_env="formal",verdict="PASS",failures=[],idle_baseline=BASE)
    save(root/"raw/V4_evidence.json",dict(**doc,step="V4",dependencies=deps))
    return doc,deps,config


def segment(data, verification, plan):
    doc, deps, config = verification_fixture(verification,plan)
    identity = dict(mode="15W",verification_id=VID,r2_id=plan["r2_id"],plan_id=plan["plan_id"],
                    run_id=RUN,job_id=RUN+"-15W-seg001")
    save(data/"job_spec.json",dict(**identity,keys=KEYS,plan=plan,execution_env="formal",fixture_mode=False))
    save(data/"idle_baseline.json",BASE)
    entries = []
    for task in plan["task_manifest"]["tasks"]:
        key = task["key"]
        unit = data/"units"/ep.key_name(key)/"attempt_1"
        dep = next(d for d in deps if d["dep_id"] == key[4]+"__"+key[3])
        observation = startup(unit/"raw",doc,key,dep,"run")
        raw = {k:dict(sha256=v["sha256"],text=(unit/"raw"/k).read_text())
               for k,v in inventory(unit/"raw").items()}
        result = dict(**observation,task=task,run_id=RUN,r2_id=doc["r2_id"],plan_id=doc["plan_id"],
                      verification_id=VID,execution_env="formal",status="PASS",key=key,attempt=1,raw_evidence=raw)
        entries.append(dict(key=key,attempt=1,status="PASS",valid=True,result=result,
                            result_sha256=ep.canonical_sha256(result)))
        save(unit/"result.json",entries[-1])
    save(data/"results.json",dict(**identity,entries=entries,results=entries,completed_keys=12,failed_keys=0,
         budget_exceeded=False,measurement_exit=0,measurement_exit_code=0,sealed_sha256=ep.canonical_sha256(entries)))
    return config


class PlanBAudit(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.plan = formal_plan()
        self.assertEqual((audit.KEYS,audit.ROUTES,audit.DEPS),(KEYS,ROUTES,DEPS))
        self.assertEqual([t["key"] for t in self.plan["task_manifest"]["tasks"]],KEYS)

    def test_twelve_measured_keys_and_resealed_median(self):
        data, verification = self.root/"data", self.root/"verification"
        config = segment(data,verification,self.plan)
        with patch.object(audit,"_configs",return_value=config):
            report = audit_memory([data],verification,self.plan,run_id=RUN,verification_id=VID)
            self.assertEqual((len(report["starts"]),len(report["paths"])), (12,4))
            bundle = audit.document(data/"results.json")
            last = bundle["entries"][-1]
            unit = data/"units"/ep.key_name(last["key"])/"attempt_1"
            name = "memory_startup_row.json"
            path = unit/"raw"/name
            doc = audit.document(path)
            doc["steady_rss_median_bytes"] += 1
            value = last["result"]
            value["raw_evidence"][name] = dict(sha256=save(path,doc),text=path.read_text())
            value["summary"]["steady_rss_median_bytes"] += 1
            last["result_sha256"] = ep.canonical_sha256(value)
            save(unit/"result.json",last)
            bundle.update(results=bundle["entries"],sealed_sha256=ep.canonical_sha256(bundle["entries"]))
            save(data/"results.json",bundle)
            with self.assertRaisesRegex(ValueError,"RSS statistics"):
                audit.audit_segment(data,verification,self.plan)

    def test_v7_probe(self):
        root = self.root
        doc, deps, config = verification_fixture(root,self.plan)
        digests = dict.fromkeys(("plan","params","assets","device","runtime"),"b"*64)
        digests.update({k:ep.canonical_sha256(v) for k,v in ep.plan_b_groups(self.plan).items()})
        digests.update(code=dict.fromkeys((*ep.CODE_IDENTITY,"snapshot"),"c"*64),engine=digests["engines"])
        for i in (1,2,3,5,6):
            extra = dict(cooldown=cool(100))
            if i == 1:
                extra.update(observed_digests={k:digests[k] for k in ("code","plan","assets","params","weights","references")})
            if i == 2:
                extra.update(observed_digests={k:digests[k] for k in ("inputs","weights","references","engine","engines","device","runtime")},
                             probe=dict(mode="15W",cuda_sm_count=4,status="PASS",failures=[],
                                        observed_digests=dict(bundle_files=self.plan["bundle_files"])))
            if i == 3:
                extra.update(arrays(root))
                platform = extra["v3_arrays"]["platform"]
                platform.update(pressure_sha256=config[0]["bundle_files"]["supplementary/s5_pressure_3598_4306_f64.npy"],
                                h5_sha256=next(v for k,v in config[0]["bundle_files"].items() if k.endswith(".h5")))
            if i == 5:
                extra = dict(power_exclusion=self.plan["power_exclusion"],memory=[])
                for key in KEYS[:4]:
                    stem = key[4]+"__"+key[3]
                    dep = next(d for d in deps if d["dep_id"] == stem)
                    prefix = "raw/memory/"+stem+"/"
                    startup(root/prefix,doc,key,dep,"verification")
                    extra["memory"].append(dict(config_id=key[4],backend=key[3],path=prefix,
                          files={k:v["sha256"] for k,v in inventory(root/prefix).items()},
                          threads_actual=dep["threads_actual"],asset_identity=dep["asset_identity"]))
            if i == 6:
                extra.update(drills={name:dict(rejected=True) for name in cli.FAILURE_DRILLS})
            save(root/f"raw/V{i}_evidence.json",dict(**doc,step=f"V{i}",**extra))
        contract = dict(**doc,branch=audit.BRANCH,digests=digests,bundle_files=config[0]["bundle_files"],
                        dependencies={d["dep_id"]:d["binding"] for d in self.plan["dependencies"]},
                        drills=cli.FAILURE_DRILLS)
        scope = {}
        exec("def verify():\n"+indent(haiqin._REMOTE_VERIFY_SCRIPT,"    "),scope)
        argv = ["probe",str(root),json.dumps(list(inventory(root))),json.dumps(contract)]
        with patch.object(audit,"_configs",return_value=config), patch.object(sys,"argv",argv):
            out,rc = scope["verify"]()
            self.assertEqual(rc,0,out["errors"])
            self.assertEqual(len(out["recomputed"]["fidelity"]),6)
            self.assertEqual(len(out["recomputed"]["memory"]),4)
            self.assertEqual(out["recomputed"]["v3"]["h5"]["windows"],700)
            argv[-1] = json.dumps(dict(contract,digests={}))
            out,rc = scope["verify"]()
            self.assertEqual(rc,2)
            self.assertIn("digest categories",str(out["errors"]))
            argv[-1] = json.dumps(contract)
            meta = root/"raw/V3_evidence.json"
            obj = audit.document(meta)
            group = obj["v3_arrays"]["continuous"]
            path = root/group["left"]["relpath"]
            with path.open("r+b") as f:
                f.seek(50*2*231*64*4)
                f.write(struct.pack("<I",2))
            group["left"]["sha256"] = ep.sha256_file(path)
            group["max_abs"][50] = 2**-148
            save(meta,obj)
            out,rc = scope["verify"]()
            self.assertEqual(rc,2)
            self.assertIn("max_ulp 57",str(out["errors"]))

    def test_array_controls(self):
        ev = arrays(self.root)
        files = inventory(self.root)
        bundle = {"supplementary/s5_pressure_3598_4306_f64.npy":"1"*64,"test.h5":"2"*64}
        groups = ev["v3_arrays"]
        for name,field,value in (("h5","indices",list(range(699))),("wrap","indices",[0,1,2,57,698,699]),
                                 ("zeros","max_ulp",[1,1,1]),("h5","max_abs",[1e-7]+[0]*699)):
            with self.subTest(group=name,field=field), patch.dict(groups[name],{field:value}):
                with self.assertRaises(ValueError):
                    audit.audit_v3(self.root,ev,bundle,files)
        for name,offset,bits in (("h5",300*231*64*2,0x3f800000),("wrap",6*231*64*2,2),("zeros",0,0)):
            left = groups[name]["left"]
            path = self.root/left["relpath"]
            with self.subTest(group=name), path.open("r+b") as f:
                f.seek(4*offset)
                previous = f.read(4)
                f.seek(4*offset)
                f.write(struct.pack("<I",bits))
                f.flush()
                with patch.dict(left,sha256=ep.sha256_file(path)), self.assertRaises(ValueError):
                    audit.audit_v3(self.root,ev,bundle,inventory(self.root))
                f.seek(4*offset)
                f.write(previous)

    def test_dependency_controls(self):
        _,_,config = verification_fixture(self.root,self.plan)
        ctx = dict(self.plan,verification_id=VID,mode="15W",dependencies={d["dep_id"]:d["binding"]
                   for d in self.plan["dependencies"]})
        v4 = audit.document(self.root/"raw/V4_evidence.json")
        cpu,gpu,trt = v4["dependencies"][:3]
        with patch.object(audit,"_configs",return_value=config):
            def check():
                return audit.audit_v4(self.root,ctx,v4,inventory(self.root))
            self.assertEqual(len(check()[1]),6)
            for target, change in ((cpu,dict(method="recheck_r1")), (gpu,dict(status="FAIL")),
                                   (trt["asset_identity"],dict(engine_sha256="0"*64)),
                                   (ctx["dependencies"],dict(power=dict(method="execute_r2")))):
                with self.subTest(change=change), patch.dict(target,change), self.assertRaises(ValueError):
                    check()
            recpath = self.root/trt["record_file"]
            rec = audit.document(recpath)
            path = self.root/trt["prediction_file"]
            rows = audit._rows(path)
            for r in rows:
                r.update(ref_range_km=r["pred_range_km"],abs_diff_ref_m=0)
            trt["prediction_sha256"] = rec["pred_csv_sha256"] = table(path,rows)
            rec.update(abs_delta_mae_m=0,ref_mae_m=rec["mae_m"],max_abs_diff_m=0,p99_abs_diff_m=0)
            trt.update(record_sha256=save(recpath,rec),delta_mae_m=0)
            with self.assertRaisesRegex(ValueError,"reference window"):
                check()

    def test_startup_controls(self):
        doc, deps, config = verification_fixture(self.root,self.plan)
        ctx = dict(self.plan,verification_id=VID,mode="15W",dependencies={d["dep_id"]:d["binding"]
                   for d in self.plan["dependencies"]})
        with patch.object(audit,"_configs",return_value=config):
            refs,_ = audit.audit_v4(self.root,ctx,audit.document(self.root/"raw/V4_evidence.json"),inventory(self.root))
        def check():
            audit._startup(self.root/"startup",KEYS[0],doc,refs,41,"run",set())
        base = self.root/"startup"
        startup(base,doc,KEYS[0],deps[0],"run")
        check()
        path = base/"memory_startup_row.json"
        row = audit.document(path)
        for target, change in ((row,dict(execution_env="pilot")), (row,dict(start_ticks=123)),
                               (row,dict(loader_variant="slim_deploy")), (row["precision_info"]["threads_actual"],dict(inter=4)),
                               (row["phase_durations_ms"],dict(first_window_ms=1)),
                               (row["trace_analysis"]["active_burst"],dict(post_burst_ns=0))):
            with self.subTest(change=change), patch.dict(target,change):
                save(path,row)
                with self.assertRaises(ValueError):
                    check()
        save(path,row)
        for key, name in (("phase_events_sha256","phase_events.jsonl"),("rss_trace_sha256","rss_trace.csv")):
            raw = base/name
            original = raw.read_bytes()
            if name.endswith("jsonl"):
                events = [json.loads(s) for s in original.splitlines()]
                events.pop(5)
                raw.write_text("".join(json.dumps(e)+"\n" for e in events))
            else:
                rows = audit._rows(raw)
                rows[-2]["pid"] = "99"
                table(raw,rows)
            with patch.dict(row,{key:ep.sha256_file(raw)}), patch.dict(row["memory_startup_row"],{key:ep.sha256_file(raw)}):
                save(path,row)
                with self.assertRaises(ValueError):
                    check()
            raw.write_bytes(original)
            save(path,row)
        pred = base/"prediction_check.csv"
        values = audit._rows(pred)
        values[-1]["pred_range_km"] = 1.000002
        table(pred,values)
        with self.assertRaisesRegex(ValueError,"prediction mismatch"):
            check()
