"""Exercise F-03 → F-05 with real V4 and startup audits on synthetic disk trees."""
import json
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.dispatch import cli, plan as ep
from scripts.remote_workflow.jetson_pack.tests.full import test_plan_b_audit as samples
from scripts.remote_workflow.jetson_pack.tests.unit.test_plan_b_collection import CollectionTransport, read
from scripts.remote_workflow.jetson_pack.tests.unit.test_plan_b_dispatch import formal_plan
from scripts.remote_workflow.jetson_pack.verification import plan_b_audit


class TransferAndStartup(CollectionTransport):
    def make_plan(self):
        plan = formal_plan()
        self.ctx = dict(mode="15W", verification_id="verify", r2_id=plan["r2_id"], plan_id=plan["plan_id"])
        self.deps, config = samples.fidelity(self.v4.parents[1], self.ctx)
        # Only substitute the two synthetic history digests. All V4 files,
        # counts, prediction joins, phases and RSS are read by the actual audit.
        self.assertEqual(plan["bundle_files"], config[0]["bundle_files"])
        source = patch.object(plan_b_audit, "_configs", return_value=config)
        source.start()
        self.addCleanup(source.stop)
        samples.save(self.v4, dict(self.ctx, execution_env="formal", verdict="PASS", failures=[],
                                   idle_baseline=samples.BASE, step="V4", dependencies=self.deps))
        return plan

    def make_startup(self, raw, key, i):
        if not i:
            samples.save(self.source / "idle_baseline.json", samples.BASE)
        dep = next(d for d in self.deps if d["dep_id"] == key[4]+"__"+key[3])
        result = samples.startup(raw, self.ctx, key, dep, "run")
        # F-03 additionally reads the acquisition wall clock on every event.
        phases = raw / "phase_events.jsonl"
        phases.write_text("".join(json.dumps(dict(json.loads(line), t_wall_utc="2026-01-01T00:00:00Z"))+"\n"
                                  for line in phases.read_text().splitlines()))
        row = raw / "memory_startup_row.json"
        doc = read(row)
        doc["phase_events_sha256"] = doc["memory_startup_row"]["phase_events_sha256"] = ep.sha256_file(phases)
        samples.save(row, doc)
        result["summary"]["n_rows"] = doc["n_rows"]
        result["task"] = self.binding["plan"]["task_manifest"]["tasks"][self.keys.index(key)]
        return result

    def test_all_keys_with_audited_pause(self):
        self.prepare()
        first = self.segment
        self.assertEqual(self.finish(), 1)
        self.assertEqual(read(first/"recompute.json")["verdict"], "PASS")
        self.assertEqual(cli._prior_seconds(self.record), 90)
        self.prepare(4, 12, 0)
        self.assertEqual(self.finish(), 0)
        self.assertTrue(self.record.is_sealed())
        both = [read(s/"recompute.json") for s in (first, self.segment)]
        self.assertEqual([r["measurement_exit"] for r in both], [75, 0])
        self.assertEqual([k for r in both for k in r["keys"]], [ep.key_name(k) for k in self.keys])

    def test_resigned_wrong_median_blocks_delivery(self):
        self.prepare(stop=1)
        entry = self.results["entries"][0]
        entry["result"]["summary"]["steady_rss_median_bytes"] += 1
        entry["result_sha256"] = ep.canonical_sha256(entry["result"])
        self.save_unit(entry)
        self.seal()
        self.refused()
        audit = read(self.segment/"recompute.json")
        self.assertIn("sealed summary", audit["error"])
        self.assertEqual((audit["verdict"], audit["measurement_exit"], read(self.receipt)["exit_code"]),
                         ("FAIL", 75, 0))
