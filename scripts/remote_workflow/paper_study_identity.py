"""Run identities reserved for explicitly native paper-study inputs."""
from __future__ import annotations

from datetime import datetime, timezone
import re
import uuid

from scripts.remote_workflow.packs import DEFAULT_PACK, get_pack
from scripts.remote_workflow.run_identity import identity_fields, make_run_id, parse_run_id, validate_run_identity


NATIVE_STUDY_ROUTES = {"niu2019": ("MAG", "Niu2019")}
_ROUTES = {pair: study for study, pair in NATIVE_STUDY_ROUTES.items()}
_NATIVE_RUN = re.compile(
    rf"(?P<time>[0-9]{{8}}T[0-9]{{6}}Z)-(?P<pack>{re.escape(get_pack(DEFAULT_PACK).tag)})-"
    r"(?P<split>full)-(?P<method>[A-Z][A-Z0-9]*)-(?P<network>[A-Za-z0-9_]+)-(?P<token>[a-f0-9]{8})"
)


def native_study_selection(study: str) -> dict | None:
    route = NATIVE_STUDY_ROUTES.get(study)
    if route is None:
        return None
    method, network = route
    return {"methods": [method], "networks": [network]}


def parse_native_study_run_id(run_id: str) -> dict | None:
    match = _NATIVE_RUN.fullmatch(run_id) if isinstance(run_id, str) else None
    if match is None:
        return None
    fields = match.groupdict()
    study = _ROUTES.get((fields["method"], fields["network"]))
    if study is None:
        return None
    datetime.strptime(fields["time"], "%Y%m%dT%H%M%SZ")
    return {**fields, "study": study}


def parse_study_run_id(run_id: str) -> dict:
    return parse_native_study_run_id(run_id) or parse_run_id(run_id, DEFAULT_PACK)


def make_study_run_id(config: dict, study: str, selection: dict) -> str:
    route = native_study_selection(study)
    if route is None:
        return make_run_id(DEFAULT_PACK, config, selection)
    if selection != route or identity_fields(DEFAULT_PACK, config)["split"] != "full":
        raise ValueError("The native MAG study has its own fixed full-recording split contract")
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    method, network = NATIVE_STUDY_ROUTES[study]
    run_id = f"{now}-{get_pack(DEFAULT_PACK).tag}-full-{method}-{network}-{uuid.uuid4().hex[:8]}"
    validate_study_run_id(run_id, config, study, selection)
    return run_id


def validate_study_run_id(run_id: str, config: dict, study: str, selection: dict) -> None:
    route = native_study_selection(study)
    if route is None:
        validate_run_identity(run_id, DEFAULT_PACK, config, selection)
        return
    fields = parse_native_study_run_id(run_id)
    if (fields is None or fields["study"] != study or route != selection
            or identity_fields(DEFAULT_PACK, config)["split"] != fields["split"]):
        raise ValueError("Native paper-study run ID differs from the frozen request")


def verify_study_report_route(run_id: str, report: dict) -> None:
    native = parse_native_study_run_id(run_id)
    if native is not None and (report.get("suite") != "paper-study" or report.get("study") != native["study"]):
        raise ValueError("Native run ID does not identify its declared paper study")
