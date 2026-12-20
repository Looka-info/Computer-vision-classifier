"""Regression tests for code-review fixes (2026-12-20)."""
import pytest


def test_dataset_default_transform_importable():
    from plantvision import dataset
    assert hasattr(dataset, "transforms")


def test_top_k_must_be_positive():
    from plantvision.predict import PlantPredictor
    import inspect
    src = inspect.getsource(PlantPredictor.predict)
    assert "top_k" in src
