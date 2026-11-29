"""Replay independently seeded CPU-protocol Glimmer HNDL adapters on one base."""

from copy import deepcopy
import json

from particle_slider_merging.native import open_raw_union, raw_identity
from particle_slider_merging.projections import install_routed_union
from particle_slider_merging.union import write_union

from glimmer_modern import BACKEND_NAME


def _cohort(packet):
    spec = deepcopy(packet["specification"])
    seed = spec["configuration"].pop("seed")
    tree = spec["identity"]["architectures"]["backend.slider"]["tree"]
    for entry in tree:
        if entry[1] == "glimmer_modern.fibo_hndl.HNDLParticleProjection":
            source = json.loads(entry[2])
            if source.pop("initialization_seed") != seed:
                raise ValueError(
                    "Glimmer projection initialization receipt disagrees with its source"
                )
            entry[2] = json.dumps(source, sort_keys=True)
    return spec


def merge(request):
    if request["model"] != BACKEND_NAME:
        raise ValueError("Expected the Glimmer CPU protocol")
    return write_union(
        request,
        validate=lambda path, _: raw_identity(path, (BACKEND_NAME,), identity=_cohort),
    )


def open_inference(artifact, **kwargs):
    return open_raw_union(
        artifact,
        model=BACKEND_NAME,
        backend_names=(BACKEND_NAME,),
        install=install_routed_union,
        identity=_cohort,
        **kwargs,
    )


merge.open_inference = open_inference
