"""Regressions for unresolved findings on the security integration branch."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from oblit_swarm import cli
from oblit_swarm.dag import build_bayesian_trial_tasks
from oblit_swarm.research_flows import warm_start_kernel_params
from oblit_swarm.spec import save_oblit
from oblit_swarm.store import CoordinatorStore
from oblit_swarm.worker import SwarmWorker
from test_reported_issues import _assignments, _study
from test_security import LIMITS, _fail_first_task, _join, _study as _witness_study, _submit


@pytest.fixture
def dynamic_assignment(tmp_path: Path):
    study = _study(kind="bayesian")
    worker = SwarmWorker(study, state_dir=tmp_path / "worker")
    tasks, _, _ = build_bayesian_trial_tasks(
        study, trial_index=4, wave_index=1, kernel_params=warm_start_kernel_params(),
        distill_task_id="distill:bayesian", stock_terminal_ids={0: "eval:stock:b0:p0"},
    )
    keys = ("task_id", "stage", "method", "batch_index", "partition_index", "shards", "payload")
    assignments = [json.loads(json.dumps({k: getattr(t, k) for k in keys})) for t in tasks]
    return worker, next(a for a in assignments if a["stage"] == "evaluate")


@pytest.mark.parametrize("change", ["label", "id", "missing", "duplicate", "batch", "method", "wave", "reference"])
def test_dynamic_bayesian_assignment_preserves_signed_evaluation(dynamic_assignment, change: str) -> None:
    worker, assignment = dynamic_assignment
    worker._check_assignment(assignment)
    bad = copy.deepcopy(assignment)
    prompts = bad["payload"]["prompts"]
    if change == "label":
        prompts[0]["is_harmful"] = not prompts[0]["is_harmful"]
    elif change == "id":
        prompts[0]["id"] = "different"
    elif change == "missing":
        prompts.pop()
    elif change == "duplicate":
        prompts.append(copy.deepcopy(prompts[0]))
    elif change == "batch":
        bad["batch_index"] = 1
    elif change == "method":
        bad["method"] = "trial_99"
    elif change == "wave":
        bad["payload"]["wave_index"] = 99
    else:
        bad["payload"]["stock_eval_task"] = "eval:stock:b99:p0"
    with pytest.raises(ValueError, match="signed study"):
        worker._check_assignment(bad)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -10.0, "0.5", True])
def test_dynamic_kernel_parameters_are_bounded(dynamic_assignment, value) -> None:
    worker, assignment = dynamic_assignment
    assignment["payload"]["kernel_params"]["attn_peak_position"] = value
    with pytest.raises(ValueError, match="signed study"):
        worker._check_assignment(assignment)


def test_bayesian_reload_preserves_full_prompt_records(tmp_path: Path) -> None:
    study = _study(kind="bayesian")
    worker = SwarmWorker(study, state_dir=tmp_path / "w")
    reload = next(a for a in _assignments(study) if a["stage"] == "reload_verify")
    worker._check_assignment(reload)
    reload["payload"]["prompts"][0]["is_harmful"] = not reload["payload"]["prompts"][0]["is_harmful"]
    with pytest.raises(ValueError, match="signed study"):
        worker._check_assignment(reload)


def test_retry_rejects_pre_retry_receipts_after_restart(tmp_path: Path) -> None:
    data_dir = tmp_path / "coordinator"
    store = CoordinatorStore(data_dir)
    study = _witness_study(witness_count=2)
    store.register_study(study)
    old_key, old_id = _join(store, "late")
    old = store.claim_next_task(study_id=study.study_id, worker_id=old_id, limits=LIMITS)
    assert old is not None
    store.release_lease(old["lease_id"])
    task_id = _fail_first_task(store, study)
    assert old["task_id"] == task_id
    assert store.retry_failed_tasks(study.study_id) == [task_id]
    store = CoordinatorStore(data_dir)
    with pytest.raises(ValueError, match="retry"):
        _submit(store, old_key, old, b'{"v": 0}')
    with pytest.raises(ValueError, match="retry"):
        store.authorize_upload(old["lease_id"], store.blobs.put(b"old"))
    with pytest.raises(KeyError, match="unknown lease"):
        store.get_lease_pubkey(old["lease_id"])
    for i in range(2):
        key, worker_id = _join(store, f"fresh-{i}")
        lease = store.claim_next_task(study_id=study.study_id, worker_id=worker_id, limits=LIMITS)
        assert lease and lease["task_id"] == task_id
        assert _submit(store, key, lease, b'{"v": 0}')["settled"] is (i == 1)


def test_existing_lease_migrates_without_losing_late_receipts(tmp_path: Path) -> None:
    store = CoordinatorStore(tmp_path)
    study = _witness_study(witness_count=2)
    store.register_study(study)
    key, worker_id = _join(store, "late")
    lease = store.claim_next_task(study_id=study.study_id, worker_id=worker_id, limits=LIMITS)
    assert lease
    store.release_lease(lease["lease_id"])
    with store._connect() as con:
        con.execute("ALTER TABLE leases DROP COLUMN receipts_invalidated")
    migrated = CoordinatorStore(tmp_path)
    assert _submit(migrated, key, lease, b"{}")["settled"] is False


@pytest.mark.parametrize("consent", ["none", "yes", "trusted"])
def test_noninteractive_join_requires_explicit_consent(tmp_path: Path, monkeypatch, capsys, consent: str) -> None:
    study = _study()
    path = save_oblit(study, tmp_path / "study.oblit")
    joined = []

    def worker(*args, **kwargs):
        joined.append(True)
        return SimpleNamespace(run_until_complete=lambda **kw: {"status": "completed"})

    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False, raising=False)
    monkeypatch.setattr(cli, "SwarmWorker", worker)
    args = ["join", str(path), "--state-dir", str(tmp_path / "w")]
    if consent == "yes":
        args.append("--yes")
    elif consent == "trusted":
        args.extend(["--trusted-org-pubkey", study.signatures.org_pubkey])
    assert cli.main(args) == (1 if consent == "none" else 0)
    assert bool(joined) is (consent != "none")
    if consent == "none":
        assert "--yes" in capsys.readouterr().err
