"""Isolated MapUNet v3 research pipeline (zero impact on v2 TAXONOMY_HASH)."""

from .taxonomy import TAXONOMY_HASH_V3, get_shard_spec_v3

__all__ = ["TAXONOMY_HASH_V3", "get_shard_spec_v3"]
