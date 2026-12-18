"""Torch checks for the Glimmer sampler against the installed Vibe runtime (CPU fixture)."""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from safetensors.torch import save_file

from particle_sliders.calibration import calibrate
from particle_sliders.joint2 import PROFILE
from particle_sliders.sampling import merging
from particle_sliders.sampling.rack import item
from particle_sliders_vibe import text_merge, text_model

import glimmer_sampler
from glimmer_sampler import GlimmerSampler
from test_paired_training import make_host


def test_header_vocabulary_matches_vibe():
    assert glimmer_sampler.JOINT2_FORMAT == text_model.JOINT2_FORMAT
    assert glimmer_sampler.PAIRED_FORMAT == text_model.PAIRED_FORMAT
    assert glimmer_sampler.ROUTED_FORMAT == text_model.FORMAT
    assert glimmer_sampler.LEGACY_FORMAT == text_model.LEGACY_FORMAT
    assert glimmer_sampler.UNION_FORMAT == text_merge.UNION_FORMAT
    assert glimmer_sampler.FORMULATIONS[text_model.JOINT2_FORMAT] == text_model.PROFILE
    assert glimmer_sampler.FORMULATIONS[text_model.PAIRED_FORMAT] == text_model.CYCLE28_PROFILE
    assert GlimmerSampler.revision == text_model.MODELS["glimmer"][1]


class FixtureSampler(GlimmerSampler):
    revision = None  # the CPU fixture's identity carries no pinned snapshot revision


def export(host, path, key, fill, alpha):
    adapter = host.new_adapter(key, formulation=PROFILE)
    with torch.no_grad():
        for branch in adapter.branches:
            branch.up.weight.fill_(fill)
    meta = dict(format=text_model.JOINT2_FORMAT, formulation=PROFILE, geometry=text_model.geometry(PROFILE),
                identity=host.identity, targets=adapter.names, weights="raw", ema_decay=None,
                particlegan="0.17.0", **calibrate(alpha, method="fit-sweep+ranking"))
    save_file(adapter.state_dict(), str(path), metadata={"text_vibe": json.dumps(meta)})
    return path


def test_native_merge_applies_each_alpha_once(tmp_path):
    host = make_host()
    a = export(host, tmp_path / "a.safetensors", "a", 0.05, alpha=2.0)
    b = export(host, tmp_path / "b.safetensors", "b", -0.03, alpha=0.5)
    host.mixer.close()
    sampler = FixtureSampler()
    items = [item(a, 1.0), item(b, -0.5)]
    receipt = merging.merge("glimmer-30b", items, tmp_path / "merged.safetensors", mode="native",
                            provider=sampler.merge_provider())
    meta = glimmer_sampler.read_text_record(receipt["output"])
    assert sorted(block["weight"] for block in meta["blocks"]) == pytest.approx([-0.25, 2.0])
    assert sampler.validate_adapter(receipt["output"], "glimmer-30b")["alpha"] == 1.0

    tokens = torch.tensor([[3, 4, 5]])
    with torch.no_grad():
        host.load_adapter("union", receipt["output"], calibrated=False)
        with host.mixer.scales({"union": 1.0}):
            merged = host.response(tokens)
        host.mixer.close()
        # The site's rack: each source attached calibrated, served at strength x alpha.
        host.load_adapter("a", a)
        host.load_adapter("b", b)
        with host.mixer.scales({"a": 1.0 * 2.0, "b": -0.5 * 0.5}):
            rack = host.response(tokens)
    torch.testing.assert_close(merged, rack)
