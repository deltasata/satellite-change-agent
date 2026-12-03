"""Air temperature near the ground, to decide whether snow is possible (docs/METHODS.md section 15).

Source: Open-Meteo's historical weather service (free, no key). Its values come from ECMWF's ERA5 reanalysis
(a weather model held close to all observations, on a grid of about 9 to 25 km), corrected by Open-Meteo to the
height of the requested point. We use the daily mean temperature 2 m above the ground.

T_cold = the lowest daily mean temperature from 30 days before the start of the after period to its end.
Snow that fell up to a month before an image can still lie on the ground; if no day in that time was cold,
bright pixels in the image cannot be snow.
"""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import date, timedelta
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / "data_cache" / "temperature"
URL = "https://archive-api.open-meteo.com/v1/archive"
DAYS_BEFORE = 30


def daily_mean(lat: float, lon: float, start: date, end: date) -> list[float | None] | None:
    """Daily mean temperature (deg C) from start to end, both included; None if the service gives nothing."""
    key = f"{lat:.4f}_{lon:.4f}_{start}_{end}.json"
    f = CACHE / key
    if f.exists():
        return json.loads(f.read_text())
    url = (f"{URL}?latitude={lat:.4f}&longitude={lon:.4f}&start_date={start}&end_date={end}"
           f"&daily=temperature_2m_mean&timezone=GMT")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "eo-temperature"}), timeout=60) as r:
                d = json.loads(r.read())
            vals = d.get("daily", {}).get("temperature_2m_mean")
            if vals is not None and None not in vals:     # recent days may still be empty: read again next time
                CACHE.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(vals))
            return vals
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


def t_cold(lat: float, lon: float, after_start: date, after_end: date) -> float | None:
    """The lowest daily mean temperature from DAYS_BEFORE days before after_start to after_end; None if unknown."""
    vals = daily_mean(lat, lon, after_start - timedelta(days=DAYS_BEFORE), after_end)
    vals = [v for v in (vals or []) if v is not None]
    return min(vals) if vals else None


def snow_possible(lat: float, lon: float, after_start: date, after_end: date, t0: float) -> tuple[bool, float | None]:
    """(snow possible?, T_cold). Unknown temperature counts as possible, so a missing value never removes the snow test."""
    t = t_cold(lat, lon, after_start, after_end)
    return (t is None or t <= t0), t
