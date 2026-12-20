from __future__ import annotations

import os

import pandas as pd
import pytest

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from fdm.data.generator import GeneratedData, GeneratorConfig, generate  # noqa: E402
from fdm.features.definitions import FEATURE_NAMES, FEATURE_VERSION  # noqa: E402
from fdm.features.offline import compute_features  # noqa: E402
from fdm.training.split import mature_window  # noqa: E402
from fdm.training.train import TrainConfig, TrainResult, train_on_frame  # noqa: E402

SMALL = GeneratorConfig(seed=7, n_customers=700, n_merchants=200, n_days=90, drift_start_day=None)


@pytest.fixture(scope="session")
def small_data() -> GeneratedData:
    return generate(SMALL)


@pytest.fixture(scope="session")
def small_features(small_data: GeneratedData) -> pd.DataFrame:
    return compute_features(small_data.transactions, small_data.labels)


@pytest.fixture(scope="session")
def trained(small_data: GeneratedData, small_features: pd.DataFrame) -> TrainResult:
    as_of = pd.Timestamp(SMALL.start) + pd.Timedelta(days=SMALL.n_days)
    frame = mature_window(small_features, small_data.transactions, FEATURE_NAMES, None, as_of, 14)
    return train_on_frame(frame, FEATURE_NAMES, FEATURE_VERSION, TrainConfig(n_trials=2, seed=7),
                          name_prefix="test", data_meta={"generator": SMALL.to_dict()},
                          window={"as_of": str(as_of)})
