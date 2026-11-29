"""The slate notebook loads these Layer 2 entry points by module name."""

from __future__ import annotations

import inspect

from minutes_gbm.predict import predict_slate
from minutes_gbm.retarget import retarget_rotation
from src.backtest import load_store
from src.simulate import simulate_rotation


def test_slate_notebook_can_import_layer2():
    assert callable(simulate_rotation)
    assert callable(load_store)
    assert callable(retarget_rotation)
    assert "through" in inspect.signature(predict_slate).parameters
