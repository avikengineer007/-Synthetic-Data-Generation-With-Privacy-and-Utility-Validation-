"""Generator registry for instantiating plugins by type name."""

from __future__ import annotations

from synth_eval.generators.base import BaseGenerator
from synth_eval.generators.baselines import (
    GaussianCopulaGenerator,
    IndependentSampler,
    LeakyCopyGenerator,
)
from synth_eval.generators.deep import CTGANGenerator, TVAEGenerator
from synth_eval.generators.dp import AIMGenerator, DPCTGANGenerator, MSTGenerator

GENERATOR_REGISTRY: dict[str, type[BaseGenerator]] = {
    "independent": IndependentSampler,
    "gaussian_copula": GaussianCopulaGenerator,
    "leaky_copy": LeakyCopyGenerator,
    "ctgan": CTGANGenerator,
    "tvae": TVAEGenerator,
    "mst": MSTGenerator,
    "aim": AIMGenerator,
    "dpctgan": DPCTGANGenerator,
}


def get_generator_class(gen_type: str) -> type[BaseGenerator]:
    """Look up a generator class by its registered type name."""
    key = gen_type.strip().lower()
    if key not in GENERATOR_REGISTRY:
        raise ValueError(
            f"Unknown generator type '{gen_type}'. Available: {sorted(GENERATOR_REGISTRY.keys())}"
        )
    return GENERATOR_REGISTRY[key]
