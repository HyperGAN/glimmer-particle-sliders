"""Replay independent signed HNDL particle branches on the same Glimmer base."""

from particle_slider_merging.projections import routed_raw_provider

from glimmer_native import BACKEND_NAME

merge = routed_raw_provider(
    BACKEND_NAME, (BACKEND_NAME,), initialization_keys=("seed",)
)
