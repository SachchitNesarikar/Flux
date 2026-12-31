from pathlib import Path

from benchmark.canary import greedy_argmax_lowest, run_canary


def test_tie_breaks_to_lowest_id():
    assert greedy_argmax_lowest([0, 4, 4, 1]) == 1


def test_supplied_adapter_canary():
    path = Path(__file__).resolve().parents[1] / "adapter-canary.json"
    assert run_canary(path) == [5, 2, 0, 7]
