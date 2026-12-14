from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from glimmer_first_token import reply


class Host:
    identity = {"model": "glimmer"}
    adapters = {"style": object()}
    scale = 0.25

    def __init__(self, first=17):
        self.first = first
        self.model = torch.nn.Identity()
        self.model.config = SimpleNamespace(max_position_embeddings=8)
        self.model.generation_config = SimpleNamespace(eos_token_id=[2, 99])
        self.tokenizer = SimpleNamespace(
            pad_token_id=0, decode=lambda ids, **kwargs: str(ids),
        )
        self.mixer = self
        self.calls = []

    @contextmanager
    def scales(self, values):
        old = self.scale
        self.scale = values["style"]
        try:
            yield
        finally:
            self.scale = old

    def encode(self, prompt):
        assert prompt == "topic"
        return torch.tensor([[42, 71, 8]])

    def reply(self, prompt, *, strengths, max_tokens):
        self.calls.append((prompt, strengths["style"], max_tokens))
        return {"tokens": [self.first]}


def test_model_chooses_the_token_then_rebuilds_the_prompt_at_zero():
    host = Host()

    def generate(input_ids, attention_mask, **kwargs):
        assert not torch.is_grad_enabled()
        assert host.scale == 0
        assert input_ids.tolist() == [[42, 71, 8, 17]]
        assert torch.equal(attention_mask, torch.ones_like(input_ids))
        assert kwargs == dict(do_sample=False, use_cache=True, max_new_tokens=4, pad_token_id=0)
        return torch.tensor([[42, 71, 8, 17, 5, 2]])

    host.model.generate = generate
    answer = reply(host, "topic", key="style", strength=2.0, max_tokens=28)
    assert answer["tokens"] == [17, 5, 2]
    assert host.calls == [("topic", 2.0, 1)]
    assert host.scale == 0.25 and not host.model._forward_pre_hooks


@pytest.mark.parametrize("first,limit", [(99, 20), (2, 4), (27, 1)])
def test_no_second_call_on_eos_or_spent_budget(first, limit):
    host = Host(first)
    assert reply(host, "topic", key="style", strength=0, max_tokens=limit)["tokens"] == [first]


def test_inference_failure_restores_strength_and_hook():
    host = Host()

    def fail(**kwargs):
        assert host.scale == 0
        raise RuntimeError("interrupted")

    host.model.generate = fail
    with pytest.raises(RuntimeError, match="interrupted"):
        reply(host, "topic", key="style", strength=2)
    assert host.scale == 0.25 and not host.model._forward_pre_hooks


@pytest.mark.parametrize("key,weight,limit", [
    ("style", True, 5), ("style", float("nan"), 5), ("style", 1, False),
    ("style", 1, 0), ("absent", 2, 5),
])
def test_invalid_inputs_stop_before_sampling(key, weight, limit):
    host = Host()
    with pytest.raises(ValueError):
        reply(host, "topic", key=key, strength=weight, max_tokens=limit)
    assert not host.calls
