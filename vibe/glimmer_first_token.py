"""Opt-in first-token steering on a loaded Glimmer text worker."""

import math

import torch

from particle_sliders_vibe.text_device import check_resources
from particle_sliders_vibe.text_replies import LEGACY_REPLY_TOKENS, reply_budget


@torch.no_grad()
def reply(host, prompt, *, key, strength, max_tokens=28):
    """Use a loaded slider for one greedy decision, then rebuild the neutral cache.

    No token is supplied by the caller. The first token can be anything the
    model chooses, including EOS. The budget includes that first decision.
    The adapter stays attached, at scale zero, for the rest of the answer.
    """
    if host.identity.get("model") != "glimmer" or key not in host.mixer.adapters:
        raise ValueError("Expected a loaded Glimmer text slider")
    if type(strength) not in (int, float) or not math.isfinite(strength):
        raise ValueError("Expected a finite slider strength")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("Expected a positive token budget")

    model, tokenizer = host.model, host.tokenizer
    ids = host.encode(prompt)
    length = ids.shape[1]
    budget = reply_budget(model, tokenizer, length, max_tokens)
    first = host.reply(prompt, strengths={key: strength}, max_tokens=1)["tokens"]
    if len(first) != 1:
        raise ValueError("Expected exactly one first token")
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", None)
    stops = eos if isinstance(eos, (list, tuple)) else [eos]
    suffix = first
    if first[0] not in stops and budget > 1:
        # Turning off the mixer alone leaves the steered prompt in past_key_values.
        # Prefill again from the original input IDs and the sampled continuation.
        prefix = torch.cat([ids, ids.new_tensor([first])], dim=1)
        with host.mixer.scales({key: 0.0}):
            guard = model.register_forward_pre_hook(lambda *_: check_resources())
            try:
                output = model.generate(
                    input_ids=prefix, attention_mask=torch.ones_like(prefix),
                    do_sample=False, max_new_tokens=budget - 1, use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            finally:
                guard.remove()
        suffix = output[0, length:].tolist()
        if suffix[:1] != first or len(suffix) > budget:
            raise ValueError("Unexpected Glimmer continuation")

    result = dict(text=tokenizer.decode(suffix, skip_special_tokens=True).strip(), tokens=suffix)
    if max_tokens > LEGACY_REPLY_TOKENS:
        stopped = len(suffix) < budget or suffix[-1] in stops
        result["finish_reason"] = "stop" if stopped else "length"
    return result
