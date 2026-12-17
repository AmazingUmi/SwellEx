"""F-05 offline controls. No project launcher, measurement code or device."""
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from textwrap import indent
import unittest
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.verification import haiqin, plan_b_audit as audit


class AuditControls(unittest.TestCase):
    def test_float32_order_and_nonfinite(self):
        for a,b,ulp in ((0x80000000,0,0),(0xbf800000,0xbf800001,1),(0x80000001,1,2),(0x3f800002,0x3f800000,2)):
            self.assertEqual(audit._window([struct.pack("<I",i) for i in (a,b)],True)[1],ulp)
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            audit._window([struct.pack("<I",i) for i in (0,0x7fc00000)],False)

    def test_frozen_command_and_legacy(self):
        verifier = haiqin.SshHaiqinVerifier()
        old = verifier.build_verify_command("verify",["raw/a.json"])[-1]
        new = verifier.build_verify_command("verify",["raw/a.json"],dict(branch="plan_b_v01"))[-1]
        self.assertIn("python3 -B -c",old)
        self.assertIn("uv run --frozen --offline python -B -c",new)
        self.assertIn("sha256sum -c --status",new)
        self.assertIn("verification/plan_b_audit.py",new)

    def test_legacy_requires_idle_pre(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root/"raw"
            (raw/"power").mkdir(parents=True)
            (raw/"latency").mkdir()
            identity = dict(plan_id="p",verification_id="v",r2_id="old",mode="15W",execution_env="formal")
            def write(step, **kwargs):
                (raw/f"{step}_evidence.json").write_text(json.dumps(dict(identity,step=step,**kwargs)))
            write("V1",observed_digests={})
            write("V2",observed_digests={},probe=dict(mode="15W",cuda_sm_count=4,status="PASS",failures=[]))
            seq = [0,1,2,57,698,699,0]
            write("V3",max_ulp=0,sequence_validation=dict(ok=True),
                  q3_functional_sequence=dict(sequence=seq,steps=[dict(window_idx=i,ulp=0) for i in seq]))
            f = raw/"example.csv"
            f.write_text("window_idx,true_range_km,pred_range_km,ref_range_km\n"+"".join(f"{i},1,1,1\n" for i in range(700)))
            binding = dict(method="execute_r2",backend="cpu1",config_id="test")
            from scripts.remote_workflow.jetson_pack.dispatch import plan as ep
            write("V4",dependencies=[dict(**binding,dep_id="x",status="PASS",prediction_file="raw/example.csv",
                                          prediction_sha256=ep.sha256_file(f),mae_m=0,delta_mae_m=0,discrete=False)])
            write("V5",latency_check=dict(n_win=1),power_check=dict(n_win=1),idle_vdd_in_w=1,latency_mean_ms=5,
                  energy=dict(total_mj_per_window=20,increment_mj_per_window=15))
            write("V6",drills=dict(x=dict(rejected=True)))
            for k in ("power","latency"):
                (raw/k/"per_window.csv").write_text(
                    "t_mono_begin_ns,t_mono_end_ns,wall_ms,stage_a_ms,stage_b_ms,stage_c_ms,gap_ms\n1000000,6000000,5,1,1,2,1\n")
            (raw/"power/power_samples.csv").write_text("t_mono_ns,vdd_in_w\n0,4\n7000000,4\n")
            (raw/"power/idle_pre.csv").write_text("t_mono_ns,vdd_in_w\n11,1\n12,1\n")
            contract = dict(identity,digests={},dependencies={"x":binding},drills=["x"])
            scope = {}
            exec("def verify():\n"+indent(haiqin._REMOTE_VERIFY_SCRIPT,"    "),scope)
            names = [p.relative_to(root).as_posix() for p in raw.rglob("*") if p.is_file()]
            def verify():
                with patch.object(sys,"argv",["probe",str(root),json.dumps(names),json.dumps(contract)]):
                    return scope["verify"]()
            result, rc = verify()
            self.assertEqual(rc,0,result["errors"])
            names.remove("raw/power/idle_pre.csv")
            (raw/"power/idle_pre.csv").unlink()
            result, rc = verify()
            self.assertEqual(rc,2)
            self.assertIn("missing raw/power/idle_pre.csv",str(result["errors"]))
