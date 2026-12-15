import time

from timing import best_time


def test_best_time_ignores_a_slow_first_run():
    calls = []

    def work():
        calls.append(1)
        if len(calls) == 1:
            time.sleep(0.3)  # a hiccup: the suite's load, a cold cache
        return 42

    result, took = best_time(work)
    assert result == 42 and len(calls) == 3 and took < 0.1
