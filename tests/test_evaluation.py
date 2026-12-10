import pytest
from scripts.evaluate import iou


@pytest.mark.parametrize("a,b,expected", [
    ([0, 0, 10, 10], [0, 0, 10, 10], 1.),
    ([0, 0, 10, 10], [10, 10, 20, 20], 0.),
    ([0, 0, 10, 10], [5, 5, 15, 15], 25/175),
])
def test_localization_iou(a, b, expected):
    assert iou(a, b) == pytest.approx(expected)
