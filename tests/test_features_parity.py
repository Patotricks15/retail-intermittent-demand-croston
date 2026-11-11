import numpy as np

from forecaster.features.descriptors import describe


def test_serving_window_equals_batch_window(panel):
    """Descriptors for an origin computed from a sliced serving window match the batch."""
    origin = 400
    batch_window = panel[0, origin - 365 : origin]
    serving_window = np.array(panel[0, origin - 365 : origin], copy=True)
    assert describe(batch_window) == describe(serving_window)


def test_descriptor_values_are_identical_across_runs(panel):
    first = [describe(row[:300]) for row in panel]
    second = [describe(row[:300]) for row in panel]
    assert first == second
