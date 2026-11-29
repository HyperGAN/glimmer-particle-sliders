import hashlib
import torch
from glimmer_modern.lifecycle import cpu_config
from glimmer_modern_merge import merge
from particle_sliders.response import open_response
from particle_sliders.inference import open_inference
from test_modern import config


def test_two_native_raw_checkpoints_replay_signed_on_one_host(config, tmp_path):
    ids = [1, 10, 12]
    files = []
    for seed in (19, 83):
        path = tmp_path / f"{seed}.pt"
        with open_response(cpu_config(config.options["data_file"], seed=seed)) as run:
            run.step()
            run.export_inference(path)
        files.append(path)
    out = tmp_path / "mix.safetensors"
    weights = [1.0, -0.25]
    merge(
        {
            "model": "glimmer-modern",
            "sources": [
                {
                    "path": str(p),
                    "weight": w,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }
                for p, w in zip(files, weights)
            ],
            "output": str(out),
            "options": {},
        }
    )
    query = dict(operation="response", native_request={"ids": ids})
    features = torch.linspace(-1, 1, 24).reshape(2, 1, 12)
    residuals = []
    for path in files:
        with open_inference(path, **query) as native:
            off = native.response(ids=ids, strength=0.0)
            network = native.binding.network
            branch = next(iter(network._scale_context.__self__.branches.values()))
            base = branch.org_forward(features)
            with network.scaled(1.0):
                residuals.append(branch(features) - base)
    with merge.open_inference(out, **query) as rack:
        assert torch.equal(rack.response(ids=ids, strength=0.0), off)
        assert not torch.equal(rack.response(ids=ids, strength=1.0), off)
        assert torch.isfinite(rack.response(ids=ids, strength=0.5)).all()
        network = rack.binding.network
        branch = next(iter(network._scale_context.__self__.branches.values()))
        for alpha in (0.0, 0.5, 1.0):
            with network.scaled(alpha):
                expected = base + alpha * sum(
                    delta * weight for delta, weight in zip(residuals, weights)
                )
                torch.testing.assert_close(
                    branch(features), expected, atol=2e-7, rtol=2e-6
                )
