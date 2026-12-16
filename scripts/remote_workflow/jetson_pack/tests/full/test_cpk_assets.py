"""L3. Real S5 features and read-only checkpoint, no Jetson dependency."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import tempfile

from scripts.remote_workflow.jetson_pack.benchmark import deploy_loader as dl, load_asset_plan, sha256_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import numpy as np
    import torch
    from scripts.remote_workflow.jetson_pack.benchmark import export_wrappers as ew
    from scripts.remote_workflow.jetson_pack.benchmark.streaming_frontends import make_frontend
    from scripts.remote_workflow.jetson_pack.benchmark.runner import _fixed_retrieval_queries

    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    row = next(r for r in load_asset_plan(Path("scripts/remote_workflow/jetson_pack/configs/asset-plan.csv")) if r["config_id"] == "cpk_Q3_sparse")
    src = args.workspace / row["artifact_relpath"]
    pressure_path = args.bundle / "supplementary/s5_pressure_3598_4306_f64.npy"
    manifest = json.loads((args.bundle / "bundle_manifest.json").read_text())
    hashes = {r["relpath"]: r["sha256"] for r in manifest["initial_files"] + manifest["supplementary_files"]}
    for path, rel in ((src, row["artifact_relpath"]), (pressure_path, pressure_path.relative_to(args.bundle).as_posix())):
        if sha256_file(path) != hashes[rel]:
            raise ValueError(f"drift: {rel}")
    pressure = np.load(pressure_path, mmap_mode="r")
    full = ew.load_frozen_asset(row, src)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "cpk.slim.pt"
        dl.export_slim_payload(src, path, config_row=row)
        slim = ew.load_slim_asset(row, path, expected_input_signature=full.input_signature)
        # Corruption of a prototype must fail even with all flat model weights intact.
        raw = torch.load(path, weights_only=False, map_location="cpu")
        raw["extra_state"]["_extra_state"]["support_state"]["embeds"][0, 0] += 1
        torch.save(raw, path)
        try:
            dl.load_slim_payload(path)
        except dl.DeployLoaderError as exc:
            if "inference state" not in str(exc):
                raise
        else:
            raise AssertionError("altered support table accepted")
    frontend = make_frontend("q3_scm")
    static = ew.build_static_wrapper(full)
    errors = []
    with torch.inference_mode(), (args.out / "slim_700.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "full_km", "slim_km", "static_km", "abs_delta_m"])
        for index in range(700):
            x = torch.from_numpy(frontend.process_buffer_window(pressure, index))
            a, b = (float(asset.model(x).item()) * asset.target_std_km + asset.target_mean_km for asset in (full, slim))
            c = float(static(x).item())
            if not np.isfinite([a, b, c]).all() or a != b:
                raise AssertionError((index, a, b, c))
            errors.append(abs(a - b) * 1000)
            writer.writerow([index, a, b, c, errors[-1]])
        ctx = dict(asset=full, device="cpu", frontend=frontend, frontend_kind="q3_scm")
        get_query, sha = _fixed_retrieval_queries(ctx, pressure, 0, 64)
        if not all(torch.equal(x, y) for x, y in zip(get_query(0), get_query(0)) if x is not None):
            raise AssertionError("inconsistent repeated reads")
    print(json.dumps(dict(config=row["config_id"], windows=len(errors), max_abs_delta_m=max(errors),
                          query_sha256=sha, corruption_rejected=True, checkpoint_sha256=sha256_file(src))))


if __name__ == "__main__":
    main()
