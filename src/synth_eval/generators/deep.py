"""Deep generative models (CTGAN, TVAE) via SDV (BSL 1.1 license)."""

from __future__ import annotations

import pandas as pd

from synth_eval.generators.base import BaseGenerator


def _build_sdv_metadata(df: pd.DataFrame):
    try:
        from sdv.metadata import SingleTableMetadata
    except ImportError as exc:
        raise ImportError("sdv is required for CTGAN/TVAE. Install with: pip install sdv") from exc

    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df)
    return metadata


class CTGANGenerator(BaseGenerator):
    """CTGAN generator wrapping SDV CTGANSynthesizer."""

    name = "ctgan"

    def __init__(self, seed: int = 42, epochs: int = 100, **kwargs: object) -> None:
        super().__init__(seed=seed, epochs=epochs, **kwargs)
        self.epochs = int(epochs)
        self._model = None

    def fit(self, train_df: pd.DataFrame) -> "CTGANGenerator":
        from sdv.single_table import CTGANSynthesizer

        metadata = _build_sdv_metadata(train_df)
        self._model = CTGANSynthesizer(metadata, epochs=self.epochs, verbose=False)
        self._model.fit(train_df)
        self._is_fitted = True
        return self

    def sample(self, n_rows: int) -> pd.DataFrame:
        if not self._is_fitted or self._model is None:
            raise RuntimeError("Generator must be fitted before sampling.")
        return self._model.sample(num_rows=n_rows)


class TVAEGenerator(BaseGenerator):
    """TVAE generator wrapping SDV TVAESynthesizer."""

    name = "tvae"

    def __init__(self, seed: int = 42, epochs: int = 100, **kwargs: object) -> None:
        super().__init__(seed=seed, epochs=epochs, **kwargs)
        self.epochs = int(epochs)
        self._model = None

    def fit(self, train_df: pd.DataFrame) -> "TVAEGenerator":
        from sdv.single_table import TVAESynthesizer

        metadata = _build_sdv_metadata(train_df)
        self._model = TVAESynthesizer(metadata, epochs=self.epochs)
        self._model.fit(train_df)
        self._is_fitted = True
        return self

    def sample(self, n_rows: int) -> pd.DataFrame:
        if not self._is_fitted or self._model is None:
            raise RuntimeError("Generator must be fitted before sampling.")
        return self._model.sample(num_rows=n_rows)
