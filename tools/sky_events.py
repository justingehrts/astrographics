"""Sky-watching windows for the Weather Desk (justingehrts/project-manager).

For each of the next DAYS days at one place (Columbus by default), lists the Moon
and planets worth showing in two windows, using the app's own highlight rules
(astro/highlights.py):
  evening: sunset to midnight
  morning: 4 AM to sunrise
and writes them as JSON. The desk reads the file, checks its cloud-cover forecast
for each window and suggests a story when the sky should be less than half covered.

Run: python tools/sky_events.py --out sky_events.json
(.github/workflows/sky-events.yml runs it daily and publishes to the sky-data branch.)
"""
import argparse
import json
import pathlib
import sys
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from skyfield import almanac
from skyfield.api import Loader, wgs84

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from astro import highlights, location  # noqa: E402

DAYS = 10
STANDARD_TEMPERATURE_C = 10.0   # same fixed values as streamlit_app.py
STANDARD_PRESSURE_MBAR = 1010.0


def sun_times(ts, eph, lat, lon, day, zone):
    """(sunrise, sunset) as local datetimes for `day`; None when there is none."""
    z = ZoneInfo(zone)
    t0 = ts.from_datetime(datetime.combine(day, time(0), z))
    t1 = ts.from_datetime(datetime.combine(day + timedelta(days=1), time(0), z))
    t, up = almanac.find_discrete(t0, t1, almanac.sunrise_sunset(eph, wgs84.latlon(lat, lon)))
    rise = next((x.astimezone(z) for x, u in zip(t, up) if u), None)
    sset = next((x.astimezone(z) for x, u in zip(t, up) if not u), None)
    return rise, sset


def build(ts, eph, lat, lon, zone, place, start, days=DAYS, turbidity=location.SUBURBAN_DEFAULT[0]):
    z = ZoneInfo(zone)
    out = []
    for i in range(days):
        day = start + timedelta(days=i)
        rise, sset = sun_times(ts, eph, lat, lon, day, zone)
        bounds = {"evening": (sset, datetime.combine(day + timedelta(days=1), time(0), z)),
                  "morning": (datetime.combine(day, time(4), z), rise)}
        for window, (w0, w1) in bounds.items():
            if not w0 or not w1:
                continue
            found = highlights.find_highlights(ts, eph, lat, lon, day, zone, turbidity,
                                               STANDARD_TEMPERATURE_C, STANDARD_PRESSURE_MBAR, window=window)
            out.append({
                "date": day.isoformat(), "window": window,
                "start": w0.isoformat(timespec="minutes"), "end": w1.isoformat(timespec="minutes"),
                "objects": [{"name": h.name, "detail": h.detail, "time": h.when.strftime("%H:%M"),
                             "direction": h.direction, "az": round(h.az_deg), "alt": round(h.alt_deg),
                             "magnitude": None if h.name == "Moon" else round(h.magnitude, 1)} for h in found],
            })
    return {"place": place, "lat": lat, "lon": lon, "tz": zone,
            "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "windows": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="sky_events.json")
    ap.add_argument("--lat", type=float, default=39.96)
    ap.add_argument("--lon", type=float, default=-83.00)
    ap.add_argument("--tz", default="America/New_York")
    ap.add_argument("--place", default="Columbus, OH")
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--start", help="first day, YYYY-MM-DD (default: today in --tz)")
    a = ap.parse_args()
    ts = Loader(str(ROOT / "data")).timescale()
    eph = Loader(str(ROOT / "data"))("de421.bsp")
    start = date.fromisoformat(a.start) if a.start else datetime.now(ZoneInfo(a.tz)).date()
    data = build(ts, eph, a.lat, a.lon, a.tz, a.place, start, a.days)
    pathlib.Path(a.out).write_text(json.dumps(data, indent=1))
    print(f"{len(data['windows'])} windows, {sum(len(w['objects']) for w in data['windows'])} objects -> {a.out}")


if __name__ == "__main__":
    main()
