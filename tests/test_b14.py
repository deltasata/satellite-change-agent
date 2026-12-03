"""B14: the snow test is applied only if the air was cold enough for snow (docs/METHODS.md section 15)."""
from datetime import date

import core.temperature as T


def test_snow_possible(monkeypatch):
    d0, d1 = date(2023, 11, 12), date(2023, 11, 18)
    monkeypatch.setattr(T, "daily_mean", lambda *a: [12.0, 8.5, None, 3.1])
    assert T.snow_possible(0, 0, d0, d1, 0.0) == (False, 3.1)       # warm month: no snow test
    assert T.snow_possible(0, 0, d0, d1, 6.0) == (True, 3.1)
    monkeypatch.setattr(T, "daily_mean", lambda *a: [5.0, -0.4, 7.0])
    assert T.snow_possible(0, 0, d0, d1, 0.0) == (True, -0.4)       # one cold day is enough
    monkeypatch.setattr(T, "daily_mean", lambda *a: None)
    assert T.snow_possible(0, 0, d0, d1, 0.0) == (True, None)       # unknown temperature: the test is applied
