#!/usr/bin/env python3
"""wx.py: wind, gust and rain at kickoff for outdoor games (NWS forecastGridData).

Rule (skill_startsit.md): under 12 mph ignore. 12-15 mph trim QB/WR/TE 3-5%. 16+ mph sustained trim
passing ~10% and nudge that game's RBs up. Rain over 0.1 in counts; cold alone is nothing.

Run:
  python3 -I wx.py --data data --week 15 [--teams BUF,PIT] [--wx-dir data/wx]
Data: games.csv from usage_card.py --fetch (kickoff ET, roof). NWS needs a User-Agent; the sandbox
proxy blocks api.weather.gov, so when the live fetch fails the script reads --wx-dir/<HOME>.json,
the forecastGridData JSON Claude saved with WebFetch (the URL is printed for each game).
"""
import argparse, datetime as dt, json, os, subprocess
import pandas as pd

UA = "the-league-ff (contact: shazan, fantasy use)"
# Outdoor and retractable-roof stadiums, 2026 season. Domes are left out on purpose.
# retract = roof may be closed on game day: check the roof note before trusting the wind.
STADIUMS = {
    "BUF": ("Highmark Stadium, Orchard Park NY", 42.7738, -78.7870, "outdoor"),
    "MIA": ("Hard Rock Stadium, Miami Gardens FL", 25.9580, -80.2389, "outdoor"),
    "NE":  ("Gillette Stadium, Foxborough MA", 42.0909, -71.2643, "outdoor"),
    "NYJ": ("MetLife Stadium, East Rutherford NJ", 40.8135, -74.0745, "outdoor"),
    "NYG": ("MetLife Stadium, East Rutherford NJ", 40.8135, -74.0745, "outdoor"),
    "BAL": ("M&T Bank Stadium, Baltimore MD", 39.2780, -76.6227, "outdoor"),
    "CIN": ("Paycor Stadium, Cincinnati OH", 39.0954, -84.5160, "outdoor"),
    "CLE": ("Huntington Bank Field, Cleveland OH", 41.5061, -81.6995, "outdoor"),
    "PIT": ("Acrisure Stadium, Pittsburgh PA", 40.4468, -80.0158, "outdoor"),
    "JAX": ("EverBank Stadium, Jacksonville FL", 30.3239, -81.6373, "outdoor"),
    "TEN": ("Nissan Stadium, Nashville TN", 36.1665, -86.7713, "outdoor"),
    "DEN": ("Empower Field, Denver CO", 39.7439, -105.0201, "outdoor"),
    "KC":  ("GEHA Field at Arrowhead, Kansas City MO", 39.0489, -94.4839, "outdoor"),
    "GB":  ("Lambeau Field, Green Bay WI", 44.5013, -88.0622, "outdoor"),
    "CHI": ("Soldier Field, Chicago IL", 41.8623, -87.6167, "outdoor"),
    "PHI": ("Lincoln Financial Field, Philadelphia PA", 39.9008, -75.1675, "outdoor"),
    "WAS": ("Northwest Stadium, Landover MD", 38.9076, -76.8645, "outdoor"),
    "CAR": ("Bank of America Stadium, Charlotte NC", 35.2258, -80.8528, "outdoor"),
    "TB":  ("Raymond James Stadium, Tampa FL", 27.9759, -82.5033, "outdoor"),
    "SEA": ("Lumen Field, Seattle WA", 47.5952, -122.3316, "outdoor"),
    "SF":  ("Levi's Stadium, Santa Clara CA", 37.4033, -121.9694, "outdoor"),
    "DAL": ("AT&T Stadium, Arlington TX", 32.7473, -97.0945, "retract"),
    "ATL": ("Mercedes-Benz Stadium, Atlanta GA", 33.7554, -84.4010, "retract"),
    "ARI": ("State Farm Stadium, Glendale AZ", 33.5276, -112.2626, "retract"),
    "HOU": ("NRG Stadium, Houston TX", 29.6847, -95.4107, "retract"),
    "IND": ("Lucas Oil Stadium, Indianapolis IN", 39.7601, -86.1639, "retract"),
}
# nflverse team codes that differ from the table keys
ALIAS = {"LA": "LAR", "LAR": "LAR", "LAC": "LAC", "LV": "LV", "JAC": "JAX"}


def kickoff_utc(gameday, gametime):
    # games.csv gametime is Eastern; December = UTC-5
    t = dt.datetime.strptime("%s %s" % (gameday, gametime), "%Y-%m-%d %H:%M")
    return t + dt.timedelta(hours=5)


def fetch_json(url):
    r = subprocess.run(["curl", "-s", "-m", "30", "-A", UA, "-H", "Accept: application/geo+json", url],
                       capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip().startswith("{"):
        return json.loads(r.stdout)
    return None


def grid_for(home, wx_dir):
    name, lat, lon, kind = STADIUMS[home]
    pts_url = "https://api.weather.gov/points/%.4f,%.4f" % (lat, lon)
    pts = fetch_json(pts_url)
    grid = None
    if pts and "properties" in pts:
        grid_url = pts["properties"].get("forecastGridData")
        grid = fetch_json(grid_url) if grid_url else None
        if grid:
            return grid, "live"
    f = os.path.join(wx_dir, "%s.json" % home) if wx_dir else None
    if f and os.path.exists(f):
        return json.load(open(f)), "file"
    return None, pts_url


def series_at(grid, key, when, hours=3):
    """Max value of a forecastGridData series over [when, when+hours). Values are km/h (wind) or mm (precip)."""
    vals = grid.get("properties", {}).get(key, {}).get("values", [])
    out = []
    for v in vals:
        start, _, dur = v["validTime"].partition("/")
        t0 = dt.datetime.fromisoformat(start.replace("Z", "+00:00")).replace(tzinfo=None)
        h = 1
        if dur.startswith("PT") and dur.endswith("H"):
            h = int(dur[2:-1])
        elif dur.startswith("P") and dur.endswith("D"):
            h = 24 * int(dur[1:-1])
        t1 = t0 + dt.timedelta(hours=h)
        if t1 > when and t0 < when + dt.timedelta(hours=hours) and v.get("value") is not None:
            out.append(float(v["value"]))
    return max(out) if out else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--teams", default="", help="only games involving these teams (comma list)")
    ap.add_argument("--wx-dir", default=None, help="folder of saved forecastGridData JSON named <HOME>.json")
    a = ap.parse_args()
    g = pd.read_csv(os.path.join(a.data, "games.csv"), low_memory=False)
    g = g[(g.season == 2026) & (g.week == a.week)]
    want = {ALIAS.get(t.strip().upper(), t.strip().upper()) for t in a.teams.split(",") if t.strip()}
    print("Week %d weather at kickoff (NWS, max over kickoff..+3h). Rule: <12 mph ignore; 12-15 trim QB/WR/TE 3-5%%; 16+ trim passing ~10%%, RBs up; rain >0.1 in counts." % a.week)
    for _, r in g.sort_values(["gameday", "gametime"]).iterrows():
        home, away = ALIAS.get(r.home_team, r.home_team), ALIAS.get(r.away_team, r.away_team)
        if want and not ({home, away} & want):
            continue
        tag = "%s @ %s  %s %s ET" % (away, home, r.gameday, r.gametime)
        if home not in STADIUMS:
            print("  %-34s dome: no weather" % tag)
            continue
        name, lat, lon, kind = STADIUMS[home]
        if kind == "retract" and str(r.roof) in ("closed", "dome"):
            print("  %-34s roof closed per schedule file: no weather" % tag)
            continue
        grid, how = grid_for(home, a.wx_dir)
        when = kickoff_utc(r.gameday, r.gametime)
        if grid is None:
            print("  %-34s %s: NWS not reachable from the sandbox; WebFetch %s -> properties.forecastGridData, save to %s/%s.json" % (
                tag, name, how, a.wx_dir or "data/wx", home))
            continue
        ws = series_at(grid, "windSpeed", when)
        wg = series_at(grid, "windGust", when)
        qp = series_at(grid, "quantitativePrecipitation", when)
        tmp = series_at(grid, "temperature", when, 1)
        ws_mph = ws * 0.621371 if ws is not None else None
        wg_mph = wg * 0.621371 if wg is not None else None
        qp_in = qp / 25.4 if qp is not None else None
        call = "ignore"
        if ws_mph is not None:
            if ws_mph >= 16:
                call = "TRIM passing ~10%, RBs up"
            elif ws_mph >= 12:
                call = "trim QB/WR/TE 3-5%"
        if qp_in is not None and qp_in > 0.1:
            call += "; RAIN counts"
        print("  %-34s wind %s mph, gust %s, precip %s in, temp %s | %s (%s)%s" % (
            tag, "%.0f" % ws_mph if ws_mph is not None else "n/a", "%.0f" % wg_mph if wg_mph is not None else "n/a",
            "%.2f" % qp_in if qp_in is not None else "n/a", "%.0fC" % tmp if tmp is not None else "n/a",
            call, how, "  roof: %s (retractable, may close)" % kind if kind == "retract" else ""))


if __name__ == "__main__":
    main()
