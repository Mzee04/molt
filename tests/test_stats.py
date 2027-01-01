import random

import pytest

from molt.stats import SPRT, binom_two_sided, format_p, mcnemar_exact, wilson


def test_mcnemar_exact_known_values():
    # values checked against scipy.stats.binomtest(min(b,c), b+c, 0.5).pvalue
    assert mcnemar_exact(10, 2) == pytest.approx(0.03857421875)
    assert mcnemar_exact(2, 10) == mcnemar_exact(10, 2)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert binom_two_sided(0, 5) == pytest.approx(0.0625)
    assert mcnemar_exact(12, 0) == pytest.approx(2 / 4096)


def test_format_p_is_readable():
    assert format_p(2.0876568218419767e-05) == "2.09e-05"
    assert format_p(0.0625) == "0.0625"
    assert format_p(1.0) == "1"
    assert format_p(None) == "unknown"


def test_wilson_known_values():
    lo, hi = wilson(7, 10)
    assert lo == pytest.approx(0.3968, abs=1e-4) and hi == pytest.approx(0.8922, abs=1e-4)
    assert wilson(0, 0) == (0.0, 1.0)
    lo, hi = wilson(0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1611, abs=1e-4)


def test_sprt_rejects_bad_arguments():
    with pytest.raises(ValueError):
        SPRT(0.3, 0.2)


def test_sprt_rolls_back_when_failures_climb():
    rng = random.Random(1)
    t = SPRT(0.10, 0.25)
    state = None
    for _ in range(400):
        state = t.update(rng.random() < 0.40)
        if state == "rollback":
            break
    assert state == "rollback" and t.n < 120


def test_sprt_false_alarm_rate_is_low_at_the_promised_rate():
    alarms = 0
    for seed in range(300):
        rng = random.Random(seed)
        t = SPRT(0.10, 0.25, alpha=0.02, beta=0.10)
        for _ in range(150):
            if t.update(rng.random() < 0.10) == "rollback":
                alarms += 1
                break
    assert alarms / 300 < 0.08
