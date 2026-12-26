"""Differentially Private (DP) generators via SmartNoise-Synth (MIT license)."""

from __future__ import annotations

import pandas as pd

from synth_eval.generators.base import BaseGenerator, DPGuarantee


class _SmartNoiseDPGenerator(BaseGenerator):
    """Base wrapper for SmartNoise-Synth DP generators with end-to-end DP accounting."""

    _sn_name: str = ""

    def __init__(
        self,
        seed: int = 42,
        epsilon: float = 1.0,
        delta: float | None = 1e-5,
        preprocessor_eps: float = 0.0,
        **kwargs: object,
    ) -> None:
        super().__init__(seed=seed, epsilon=epsilon, delta=delta, preprocessor_eps=preprocessor_eps, **kwargs)
        self.epsilon = float(epsilon)
        self.delta = delta
        self.preprocessor_eps = float(preprocessor_eps)
        self._model = None

    @property
    def dp_guarantee(self) -> DPGuarantee:
        total_eps = self.epsilon + self.preprocessor_eps
        return DPGuarantee(
            is_dp=True,
            epsilon=total_eps,
            delta=self.delta,
            notes=f"SmartNoise {self._sn_name} end-to-end DP (model_eps={self.epsilon}, preprocessor_eps={self.preprocessor_eps}).",
        )

    def fit(self, train_df: pd.DataFrame) -> "_SmartNoiseDPGenerator":
        try:
            from snsynth import Synthesizer
        except ImportError as exc:
            raise ImportError(
                "smartnoise-synth is required for DP generators. Install with: pip install smartnoise-synth"
            ) from exc

        self._model = Synthesizer.create(self._sn_name, epsilon=self.epsilon, verbose=False)
        if self.preprocessor_eps > 0.0:
            self._model.fit(train_df, preprocessor_eps=self.preprocessor_eps)
        else:
            self._model.fit(train_df)
        self._is_fitted = True
        return self

    def sample(self, n_rows: int) -> pd.DataFrame:
        if not self._is_fitted or self._model is None:
            raise RuntimeError("Generator must be fitted before sampling.")
        return self._model.sample(n_rows)


class MSTGenerator(_SmartNoiseDPGenerator):
    """Maximum Spanning Tree (MST) DP generator."""

    name = "mst"
    _sn_name = "mst"


class AIMGenerator(_SmartNoiseDPGenerator):
    """Adaptive Information Mechanism (AIM) DP generator."""

    name = "aim"
    _sn_name = "aim"


class DPCTGANGenerator(_SmartNoiseDPGenerator):
    """Differentially Private CTGAN generator."""

    name = "dpctgan"
    _sn_name = "dpctgan"
