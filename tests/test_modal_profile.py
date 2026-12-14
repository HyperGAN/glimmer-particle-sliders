"""A profile identifies both the optimizer and sampling from the saved text slider."""
import hashlib
import json
from pathlib import Path

import pytest

MODELS = ["glimmer-30b"]
ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    payload = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


@pytest.mark.parametrize("model", MODELS)
def test_paired_text_measurement(model):
    record = json.loads((ROOT / "docs/modal-boxes.json").read_text())
    assert record["schema"] == "particle-slider-modal-boxes-v1"
    assert set(record["profiles"]) == set(MODELS)
    entry = record["profiles"][model]
    job, box, measured = (entry[k] for k in ("workload", "box", "measurement"))
    panel = json.loads((ROOT / "docs/modal-prompts.json").read_text())[model]
    assert job["panel_sha256"] == digest(panel)
    assert len(panel["train"]) == job["training_prompts"] == 4
    assert not set(panel["train"]).intersection(panel["held"])
    assert job["formulation"] == "particle-joint2-r16-v1"
    assert job["batch_size"] == 2
    assert box == {"gpu": "A10", "cpu": 1, "memory": 3584}
    assert measured["schema"] == "particle-slider-paired-measurement-v1"
    assert measured["profile_sha256"] == digest(dict(model=model, box=box, workload=job))
    assert len(bytes.fromhex(measured["adapter_sha256"])) == 32
    assert 0 < measured["first_update_seconds"] < measured["worker_seconds"]
    assert measured["launcher_to_first_seconds"] == pytest.approx(
        measured["app_setup_seconds"] + measured["first_update_seconds"], abs=.0011
    )
    assert 0 < measured["app_usd"] < 1
    assert measured["backprop_timer"] == "optimizer"
    assert measured["worker_hour_usd"] == 1.0653
    replay = job["sampling"]
    assert len(panel["held"]) == replay["pairs"] == 8
    assert replay["adapter"] == "particle" and replay["strength"] == 2.0
    assert replay["max_new_tokens"] == job["sampling_steps"] == 28
    assert replay["unloaded_controls"] == 1
    assert replay["schedule"] == "first-token-neutral-prefill"
    assert replay["repeated_prompts"] == 1
    sampler = ROOT / "vibe/glimmer_first_token.py"
    assert replay["sampler_sha256"] == hashlib.sha256(sampler.read_bytes()).hexdigest()
    phases = measured["phases"]
    assert set(phases) == {"training", "setup", "control", "attached"}
    assert 0 < measured["backprop_seconds"] < phases["training"]["seconds"]
    assert all(p["seconds"] > 0 and p["device_peak_mib"] > 0 for p in phases.values())
    assert sum(p["seconds"] for p in phases.values()) <= measured["worker_seconds"] + .01
    assert job["checkpoint_sha256"] == digest(job["shard_sha256"])
    assert len(job["shard_sha256"]) == 2
    assert job["storage"] == "nf4" and job["targets"] == 208
    assert job["updates"] == 32 and job["horizon"] == 128
    evidence = entry["evidence"]
    assert evidence["active_exact"] == 6 and evidence["control_exact"] == 0
    assert evidence["fresh"] == 7
    replay_s = sum(phases[k]["seconds"] for k in ("attached", "control"))
    usd = (measured["backprop_seconds"] + replay_s) * measured["worker_hour_usd"] / 3600
    assert abs(usd - evidence["fit_replay_worker_usd"]) < .000001
    assert 0 < usd <= measured["app_usd"]
