"""The registry must only promote a model that is clearly better."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from noshow import tracking


@pytest.fixture
def save(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "ROOT", tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    tracking.start()
    x = pd.DataFrame({"lead_days": np.arange(20.0)})
    model = LogisticRegression().fit(x, x["lead_days"] > 9)
    return lambda pr_auc: tracking.log_final("test", model, x, {}, {"pr_auc": pr_auc}, {"pr_auc": 0.3}, {})


def test_only_a_better_model_becomes_champion(save):
    assert save(0.350) == (1, True)
    assert save(0.340) == (2, False)
    assert save(0.350) == (3, False)
    assert save(0.360) == (4, True)
    assert tracking.champion_score() == pytest.approx(0.360)
