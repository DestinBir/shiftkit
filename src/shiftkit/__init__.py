"""Simulate and measure domain shift in images.

`Shift` degrades images reproducibly, `compare` measures how two groups of images differ, and
`stress_test` scores a predictor under each degradation.
"""

from shiftkit._compare import ComparisonReport, StatisticComparison, compare
from shiftkit._shift import Shift
from shiftkit._stress import StressReport, stress_test

__all__ = [
    "ComparisonReport",
    "Shift",
    "StatisticComparison",
    "StressReport",
    "compare",
    "stress_test",
]
