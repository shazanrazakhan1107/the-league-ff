#!/usr/bin/env python3
"""usage_card.py: second-opinion data for The League (Sleeper, 12-team, full PPR).

Built from free nflverse / ffverse files on GitHub. Everything is scored with THIS
league's rules (5-pt pass TD, -2 INT, yardage bonuses, +2 for 50+ yd TDs), which
FantasyPros does not do.

Run (script and data live in different folders; -I keeps Python isolated):
  python3 -I usage_card.py --data DIR --fetch                 # download / refresh files
  python3 -I usage_card.py --data DIR "Jaylen Warren" "Mike Evans"   # usage cards
  python3 -I usage_card.py --data DIR --weeks 5 "Jared Goff"
  python3 -I usage_card.py --data DIR --lines 13              # implied team totals
  python3 -I usage_card.py --data DIR --sched PIT,TB --from-week 13   # schedule + roof/implied (DvP = tiebreak only)
  python3 -I usage_card.py --data DIR --risers                # role changes, last 2 wks
  python3 -I usage_card.py --data DIR --ids 13322,13285       # Sleeper ids -> names
  python3 -I usage_card.py --data DIR --inj "Jahmyr Gibbs"    # weekly practice/designation trail
  python3 -I usage_card.py --data DIR --lsp 15 --fp fp_qb.json --fp fp_rb.json [--sleeper slp.json] [--out lsp.csv] [names...]
                                                             # League-Scored Projections

LSP inputs:
  --fp FILE      FantasyPros get_projections output (the raw MCP JSON with a "projections"
                 list, or a list of {name, team, position, stats{...}}). Repeatable.
  --sleeper FILE Sleeper api.sleeper.com projection objects ({player_id, first_name,
                 last_name, position, team, stats{...}}), one JSON array or one object per
                 line. Optional: the script first tries to fetch Sleeper itself; the sandbox
                 proxy usually blocks api.sleeper.com, so pass the file when it does.
  Per stat: average FP and Sleeper where both exist, else whichever exists. Source marked.
  Bonus expectation comes from a Normal(mean, SD) on each yardage category (SD from the
  player's 2026 weekly history, floored at 25 rush/rec and 60 pass), never from the mean.
"""
import argparse, difflib, json, math, os, subprocess, sys, warnings

warnings.simplefilter("ignore")

import pandas as pd

SEASON = 2026
REL = "https://github.com/nflverse/nflverse-data/releases/download"
FILES = {
    "stats_player_week_%d.csv" % SEASON: REL + "/stats_player/stats_player_week_%d.csv" % SEASON,
    "snap_counts_%d.csv" % SEASON: REL + "/snap_counts/snap_counts_%d.csv" % SEASON,
    "play_by_play_%d.csv.gz" % SEASON: REL + "/pbp/play_by_play_%d.csv.gz" % SEASON,
    "injuries_%d.csv" % SEASON: REL + "/injuries/injuries_%d.csv" % SEASON,
    "games.csv": REL + "/schedules/games.csv",
    "ep_weekly_%d.csv" % SEASON: "https://github.com/ffverse/ffopportunity/releases/download/latest-data/ep_weekly_%d.csv" % SEASON,
    "db_playerids.csv": "https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv",
}
SKILL = ["QB", "RB", "WR", "TE", "FB"]
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"

# League scoring (Sleeper settings, checked Dec 1 2026)
SC = dict(pass_yd=0.04, pass_td=5, pass_int=-2, pass_2pt=1,
          rush_yd=0.1, rush_td=6, rush_2pt=2,
          rec=1.0, rec_yd=0.1, rec_td=6, rec_2pt=2,
          fum_lost=-2)
# what FantasyPros' plain-PPR preset scores (for the contrast column)
SC_FP = dict(SC, pass_td=4, pass_int=-1, pass_2pt=2)
SD_FLOOR = dict(pass_yd=60.0, rush_yd=25.0, rec_yd=25.0)


def fetch(data):
    os.makedirs(data, exist_ok=True)
    for name, url in FILES.items():
        out = os.path.join(data, name)
        r = subprocess.run(["curl", "-sL", "-m", "300", "--retry", "2", "-o", out, "-w", "%{http_code}", url],
                           capture_output=True, text=True)
        size = os.path.getsize(out) if os.path.exists(out) else 0
        print("%-32s http %s  %8.1f KB" % (name, r.stdout.strip(), size / 1024))


def num(df, cols):
    for c in cols:
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df


def load(data):
    p = lambda n: os.path.join(data, n)
    st = pd.read_csv(p("stats_player_week_%d.csv" % SEASON), low_memory=False)
    st = st[(st.season_type == "REG") & (st.position.isin(SKILL))].copy()
    ncols = ["passing_yards", "passing_tds", "passing_interceptions", "passing_2pt_conversions",
             "attempts", "completions", "carries", "rushing_yards", "rushing_tds",
             "rushing_2pt_conversions", "receptions", "targets", "receiving_yards", "receiving_tds",
             "receiving_2pt_conversions", "receiving_air_yards", "target_share", "air_yards_share",
             "wopr", "special_teams_tds", "fumble_recovery_tds", "fumbles_lost_total",
             "sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost"]
    st = num(st, ncols)
    if st.fumbles_lost_total.sum() == 0:
        st["fumbles_lost_total"] = st.sack_fumbles_lost + st.rushing_fumbles_lost + st.receiving_fumbles_lost

    pbp = pd.read_csv(p("play_by_play_%d.csv.gz" % SEASON), low_memory=False,
                      usecols=["week", "season_type", "play_type", "posteam", "yardline_100",
                               "rusher_player_id", "receiver_player_id", "passer_player_id",
                               "pass_touchdown", "rush_touchdown", "yards_gained", "air_yards",
                               "two_point_attempt"])
    pbp = pbp[pbp.season_type == "REG"]
    pbp = num(pbp, ["yardline_100", "pass_touchdown", "rush_touchdown", "yards_gained",
                    "air_yards", "two_point_attempt"])
    live = pbp[pbp.two_point_attempt == 0]

    # +2 bonus for TDs of 50+ yards (passer and receiver each get it; rusher gets it)
    long_p = live[(live.pass_touchdown == 1) & (live.yards_gained >= 50)]
    long_r = live[(live.rush_touchdown == 1) & (live.yards_gained >= 50)]
    bonus = pd.concat([
        long_p.rename(columns={"passer_player_id": "player_id"})[["player_id", "week"]],
        long_p.rename(columns={"receiver_player_id": "player_id"})[["player_id", "week"]],
        long_r.rename(columns={"rusher_player_id": "player_id"})[["player_id", "week"]],
    ]).dropna().groupby(["player_id", "week"]).size().rename("long_td").reset_index()
    st = st.merge(bonus, on=["player_id", "week"], how="left")
    st["long_td"] = st.long_td.fillna(0)

    # high-value touches from play-by-play
    runs = live[(live.play_type == "run") & live.rusher_player_id.notna()]
    tg = live[(live.play_type == "pass") & live.receiver_player_id.notna()]
    def cnt(df, col, name):
        return df.groupby([col, "week"]).size().rename(name).reset_index().rename(columns={col: "player_id"})
    for d in (cnt(runs[runs.yardline_100 <= 10], "rusher_player_id", "i10_car"),
              cnt(runs[runs.yardline_100 <= 5], "rusher_player_id", "i5_car"),
              cnt(tg[tg.yardline_100 <= 20], "receiver_player_id", "rz_tgt"),
              cnt(tg[tg.air_yards >= tg.yardline_100], "receiver_player_id", "ez_tgt")):
        st = st.merge(d, on=["player_id", "week"], how="left")
    st = num(st, ["i10_car", "i5_car", "rz_tgt", "ez_tgt"])
    tm_i10 = runs[runs.yardline_100 <= 10].groupby(["posteam", "week"]).size().rename("tm_i10").reset_index()
    st = st.merge(tm_i10, left_on=["team", "week"], right_on=["posteam", "week"], how="left").drop(columns="posteam")
    st["tm_i10"] = st.tm_i10.fillna(0)
    st["tm_car"] = st.groupby(["team", "week"]).carries.transform("sum")
    st["car_share"] = (st.carries / st.tm_car.where(st.tm_car > 0)).fillna(0)

    # league scoring
    y = st
    st["lg_pts"] = (
        0.04 * y.passing_yards + 5 * y.passing_tds - 2 * y.passing_interceptions + 1 * y.passing_2pt_conversions
        + 0.1 * y.rushing_yards + 6 * y.rushing_tds + 2 * y.rushing_2pt_conversions
        + 1.0 * y.receptions + 0.1 * y.receiving_yards + 6 * y.receiving_tds + 2 * y.receiving_2pt_conversions
        - 2 * y.fumbles_lost_total + 6 * y.special_teams_tds + 6 * y.fumble_recovery_tds + 2 * y.long_td
        + ((y.passing_yards >= 300) & (y.passing_yards < 400)) * 1 + (y.passing_yards >= 400) * 5
        + ((y.rushing_yards >= 100) & (y.rushing_yards < 200)) * 1 + (y.rushing_yards >= 200) * 5
        + ((y.receiving_yards >= 100) & (y.receiving_yards < 200)) * 1 + (y.receiving_yards >= 200) * 5
    )
    # what a plain-PPR preset scores for the same game (4-pt pass TD, no bonuses)
    st["ppr_pts"] = (
        0.04 * y.passing_yards + 4 * y.passing_tds - 2 * y.passing_interceptions + 2 * y.passing_2pt_conversions
        + 0.1 * y.rushing_yards + 6 * y.rushing_tds + 2 * y.rushing_2pt_conversions
        + 1.0 * y.receptions + 0.1 * y.receiving_yards + 6 * y.receiving_tds + 2 * y.receiving_2pt_conversions
        - 2 * y.fumbles_lost_total + 6 * y.special_teams_tds + 6 * y.fumble_recovery_tds
    )

    # expected points from opportunity (ffopportunity), re-scored for this league (no bonuses)
    try:
        ep = pd.read_csv(p("ep_weekly_%d.csv" % SEASON), low_memory=False)
        ec = ["receptions_exp", "rec_yards_gained_exp", "rec_touchdown_exp", "rec_two_point_conv_exp",
              "rush_yards_gained_exp", "rush_touchdown_exp", "rush_two_point_conv_exp",
              "pass_yards_gained_exp", "pass_touchdown_exp", "pass_interception_exp",
              "pass_two_point_conv_exp"]
        ep = num(ep[['player_id', 'week'] + [c for c in ec if c in ep.columns]].copy(), ec)
        ep["xp"] = (ep.receptions_exp + 0.1 * ep.rec_yards_gained_exp + 6 * ep.rec_touchdown_exp
                    + 2 * ep.rec_two_point_conv_exp + 0.1 * ep.rush_yards_gained_exp
                    + 6 * ep.rush_touchdown_exp + 2 * ep.rush_two_point_conv_exp
                    + 0.04 * ep.pass_yards_gained_exp + 5 * ep.pass_touchdown_exp
                    - 2 * ep.pass_interception_exp + 1 * ep.pass_two_point_conv_exp)
        ep = ep.groupby(["player_id", "week"]).xp.sum().reset_index()
        st = st.merge(ep, on=["player_id", "week"], how="left")
    except Exception as e:  # file missing or changed: cards still work without xp
        print("note: expected-points file not usable (%s)" % e, file=sys.stderr)
        st["xp"] = float("nan")

    # snap share: PFR ids -> gsis ids
    ids = pd.read_csv(p("db_playerids.csv"), low_memory=False)
    sn = pd.read_csv(p("snap_counts_%d.csv" % SEASON), low_memory=False)
    sn = sn[sn.game_type == "REG"]
    m = ids.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    sn["player_id"] = sn.pfr_player_id.map(m)
    byname = st.drop_duplicates("player_id").set_index(st.drop_duplicates("player_id").player_display_name.str.lower()).player_id
    miss = sn.player_id.isna()
    sn.loc[miss, "player_id"] = sn.loc[miss, "player"].str.lower().map(byname[~byname.index.duplicated()])
    sn = sn.dropna(subset=["player_id"]).groupby(["player_id", "week"]).offense_pct.max().rename("snap").reset_index()
    st = st.merge(sn, on=["player_id", "week"], how="left")
    return st, ids


def _norm(s):
    s = s.lower().strip().replace(".", "").replace("'", "")
    for suf in (" jr", " sr", " ii", " iii", " iv", " v"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return " ".join(s.split())


def find(st, name):
    names = st.drop_duplicates("player_id")[["player_id", "player_display_name"]]
    low = {_norm(n): i for i, n in zip(names.player_id, names.player_display_name)}
    key = _norm(name)
    if key in low:
        return low[key]
    sub = [n for n in low if key in n]
    if len(sub) == 1:
        return low[sub[0]]
    hit = difflib.get_close_matches(key, list(low), n=1, cutoff=0.75)
    return low[hit[0]] if hit else None


def roof(x):
    return "retract." if pd.isna(x) else str(x)   # blank in the file = retractable roof, set on game day


def pct(x):
    return "  - " if pd.isna(x) else "%3.0f%%" % (100 * x)


def card(st, name, weeks):
    pid = find(st, name)
    if pid is None:
        print("\n%s: NOT FOUND in the 2026 stats file (check spelling; a player with no 2026 stats has no card)" % name)
        return
    d = st[st.player_id == pid].sort_values("week")
    last = d.tail(weeks)
    r0 = d.iloc[-1]
    print("\n=== %s  %s %s | games %d | data through Week %d ===" % (
        r0.player_display_name, r0.position, r0.team, len(d), int(st.week.max())))
    if int(r0.week) < int(st.week.max()):
        print("  (no stats since Week %d: injured, bye or inactive)" % int(r0.week))
    qb = r0.position == "QB"
    if qb:
        print(" wk opp  snap  att  pYd pTD INT  car rYd rTD | LG pts  PPRpre   xPts")
    else:
        print(" wk opp  snap  tgt tgt%  AY% WOPR rec scYd TD rzT ezT | car car% i10(tm) | LG pts   xPts")
    for _, r in last.iterrows():
        if qb:
            print(" %2d %-4s %s  %3d %4d  %2d  %2d  %3d %3d  %2d | %6.1f  %6.1f  %s" % (
                r.week, r.opponent_team, pct(r.snap), r.attempts, r.passing_yards, r.passing_tds,
                r.passing_interceptions, r.carries, r.rushing_yards, r.rushing_tds, r.lg_pts,
                r.ppr_pts, "   - " if pd.isna(r.xp) else "%5.1f" % r.xp))
        else:
            print(" %2d %-4s %s  %3d %s %s %4.2f %3d %4d %2d %3d %3d | %3d %s %2d(%2d)  | %6.1f  %s" % (
                r.week, r.opponent_team, pct(r.snap), r.targets, pct(r.target_share),
                pct(r.air_yards_share), r.wopr, r.receptions, r.receiving_yards + r.rushing_yards,
                r.receiving_tds + r.rushing_tds, r.rz_tgt, r.ez_tgt, r.carries, pct(r.car_share),
                r.i10_car, r.tm_i10, r.lg_pts, "   - " if pd.isna(r.xp) else "%5.1f" % r.xp))
    def avg(x, c):
        return x[c].mean()
    for label, x in (("last %d" % len(last), last), ("season", d)):
        if qb:
            print("  %-7s LG %.1f/gm | plain-PPR preset %.1f/gm (gap %+.1f) | xPts %.1f | snap %s" % (
                label, avg(x, "lg_pts"), avg(x, "ppr_pts"), avg(x, "lg_pts") - avg(x, "ppr_pts"),
                avg(x, "xp"), pct(avg(x, "snap"))))
        else:
            print("  %-7s LG %.1f/gm | xPts %.1f (actual-minus-expected %+.1f) | snap %s | tgt%% %s | car%% %s | i10 %.1f/gm" % (
                label, avg(x, "lg_pts"), avg(x, "xp"), avg(x, "lg_pts") - avg(x, "xp"), pct(avg(x, "snap")),
                pct(avg(x, "target_share")), pct(avg(x, "car_share")), avg(x, "i10_car")))
    if len(d) >= 4 and not qb:
        l2, prev = d.tail(2), d.iloc[:-2].tail(4)
        flags = []
        ds = l2.snap.mean() - prev.snap.mean()
        dx = l2.xp.mean() - prev.xp.mean()
        if abs(ds) >= 0.10:
            flags.append("ROLE CHANGE: snap share %+.0f pts over his last 2 games vs the 4 before" % (100 * ds))
        if abs(dx) >= 3:
            flags.append("expected points %+.1f/gm over his last 2 games vs the 4 before" % dx)
        gap = last.lg_pts.mean() - last.xp.mean()
        if gap >= 4:
            flags.append("scoring %.1f/gm ABOVE his opportunity (TD or efficiency luck: expect less)" % gap)
        if gap <= -4:
            flags.append("scoring %.1f/gm BELOW his opportunity (buy-low shape)" % -gap)
        print("  FLAGS: " + ("; ".join(flags) if flags else "role steady, production in line with opportunity"))


def lines(data, week):
    g = pd.read_csv(os.path.join(data, "games.csv"), low_memory=False)
    g = g[(g.season == SEASON) & (g.week == week)]
    print("Week %d implied team totals (nflverse snapshot of the betting line; confirm live on ESPN)" % week)
    rows = []
    for _, r in g.iterrows():
        if pd.isna(r.total_line) or pd.isna(r.spread_line):
            rows.append((0, "%s @ %s  no line posted yet   roof: %s" % (r.away_team, r.home_team, roof(r.roof))))
            continue
        h = r.total_line / 2 + r.spread_line / 2  # nflverse: positive spread_line = home favored
        a = r.total_line / 2 - r.spread_line / 2
        rows.append((max(h, a), "%-3s %4.1f @ %-3s %4.1f   total %.1f  %s %s  roof: %s" % (
            r.away_team, a, r.home_team, h, r.total_line, r.gameday, r.gametime, roof(r.roof))))
    for _, t in sorted(rows, reverse=True):
        print("  " + t)


def adj_dvp(st):
    """Points allowed to each position, minus what those same offenses usually score.
    Positive = defense gives up MORE than its opponents normally get. TIEBREAK ONLY (RB at most)."""
    grp = st[st.position.isin(["QB", "RB", "WR", "TE"])].groupby(
        ["team", "opponent_team", "week", "position"]).lg_pts.sum().reset_index()
    tot = grp.groupby(["team", "position"]).lg_pts.agg(["sum", "count"]).reset_index()
    grp = grp.merge(tot, on=["team", "position"])
    grp["base"] = (grp["sum"] - grp.lg_pts) / (grp["count"] - 1).where(grp["count"] > 1)
    grp["over"] = grp.lg_pts - grp.base
    out = grp.groupby(["opponent_team", "position"]).over.mean().unstack()
    rank = out.rank(ascending=False).astype("Int64")
    return out, rank


def sched(st, data, teams, from_week):
    g = pd.read_csv(os.path.join(data, "games.csv"), low_memory=False)
    g = g[(g.season == SEASON) & (g.week >= from_week) & (g.week <= 17)]
    out, rank = adj_dvp(st)
    print("Schedule: roof, bye and implied total are the decision inputs. DvP columns are a tiebreak only")
    print("(points-allowed correlation under 0.10; consensus projections already price the matchup).")
    print("Rank 1 = softest matchup for that position, 32 = toughest. Built on Weeks 1-%d." % int(st.week.max()))
    for t in teams:
        t = t.strip().upper()
        print("\n%s" % t)
        print("  wk  opp      roof      implied |   QB        RB        WR        TE   (tiebreak only)")
        for _, r in g[(g.home_team == t) | (g.away_team == t)].sort_values("week").iterrows():
            home = r.home_team == t
            opp = r.away_team if home else r.home_team
            imp = "  -  "
            if not pd.isna(r.total_line) and not pd.isna(r.spread_line):
                imp = "%5.1f" % (r.total_line / 2 + (1 if home else -1) * r.spread_line / 2)
            cells = []
            for pos in ["QB", "RB", "WR", "TE"]:
                if opp in out.index and not pd.isna(out.loc[opp, pos]):
                    cells.append("%+5.1f(%2d)" % (out.loc[opp, pos], rank.loc[opp, pos]))
                else:
                    cells.append("    -    ")
            print("  %2d  %s%-4s  %-9s %s  | %s" % (r.week, "vs " if home else "@  ", opp,
                                                    roof(r.roof), imp, " ".join(cells)))
        played = set(g[(g.home_team == t) | (g.away_team == t)].week)
        byes = [w for w in range(from_week, 18) if w not in played]
        if byes:
            print("  BYE: Week %s" % ", ".join(str(b) for b in byes))


def risers(st):
    wk = int(st.week.max())
    d = st[st.position.isin(["RB", "WR", "TE"])]
    recent = d[d.week >= wk - 1].groupby("player_id").agg(
        name=("player_display_name", "last"), pos=("position", "last"), team=("team", "last"),
        g=("week", "count"), snap=("snap", "mean"), xp=("xp", "mean"), tgt=("target_share", "mean"),
        car=("car_share", "mean"), pts=("lg_pts", "mean"))
    prior = d[(d.week < wk - 1) & (d.week >= wk - 5)].groupby("player_id").agg(
        snap0=("snap", "mean"), xp0=("xp", "mean"), g0=("week", "count"))
    x = recent.join(prior, how="left").fillna({"snap0": 0, "xp0": 0, "g0": 0})
    x["dxp"] = x.xp - x.xp0
    x["dsnap"] = x.snap - x.snap0
    x = x[(x.xp >= 8) & (x.dxp >= 3)].sort_values("dxp", ascending=False).head(30)
    print("Role risers: expected points (league scoring) over Weeks %d-%d vs the four weeks before." % (wk - 1, wk))
    print("Opportunity moved first; check who is on waivers in Sleeper before acting.")
    print("  player                 pos tm   xPts  was   chg | snap  was | tgt%  car% | LG pts")
    for _, r in x.iterrows():
        print("  %-22s %-3s %-3s %5.1f %5.1f %+5.1f | %s %s | %s %s | %5.1f%s" % (
            r["name"][:22], r.pos, r.team, r.xp, r.xp0, r.dxp, pct(r.snap), pct(r.snap0),
            pct(r.tgt), pct(r.car), r.pts,
            "  <- back from absence, not a new role" if r.g0 == 0 else ""))


def ids_lookup(ids, raw):
    m = ids.dropna(subset=["sleeper_id"]).copy()
    m["sid"] = m.sleeper_id.astype(float).astype(int).astype(str)
    m = m.drop_duplicates("sid").set_index("sid")
    for s in [x.strip() for x in raw.split(",") if x.strip()]:
        if s in m.index:
            print("%-6s %s (%s, %s)" % (s, m.loc[s, "name"], m.loc[s, "position"], m.loc[s, "team"]))
        else:
            print("%-6s not in the id map (team defense, or a very recent signing: look him up by search)" % s)


# ---------------------------------------------------------------- injuries (--inj)

def inj(data, st, names):
    """Weekly trail of practice status + game designation from nflverse injuries_2026.
    nflverse carries ONE practice status per week (the last one filed), not a per-day log:
    the Wed/Thu/Fri pattern comes from FantasyPros injury_status -> practice_details."""
    d = pd.read_csv(os.path.join(data, "injuries_%d.csv" % SEASON), low_memory=False)
    d = d[d.season_type == "REG"]
    abbr = {"Full Participation in Practice": "FP", "Limited Participation in Practice": "LP",
            "Did Not Participate In Practice": "DNP"}
    cur = int(d.week.max())
    print("Injury trail (nflverse injuries_%d, through Week %d). One practice status per week; day-by-day = FantasyPros practice_details." % (SEASON, cur))
    for nm in names:
        pid = find(st, nm)
        rows = d[d.gsis_id == pid] if pid else d[d.full_name.str.lower() == nm.lower()]
        if rows.empty:
            print("\n  %s: no injury-report rows in 2026 (never listed = healthy, or name not matched)" % nm)
            continue
        r0 = rows.iloc[-1]
        print("\n  %s (%s %s)" % (r0.full_name, r0.position, r0.team))
        for _, r in rows.sort_values("week").iterrows():
            inj_ = r.report_primary_injury if isinstance(r.report_primary_injury, str) else r.practice_primary_injury
            des = r.report_status if isinstance(r.report_status, str) else "(no designation)"
            print("    wk %2d  practice %-4s  %-16s %s" % (r.week, abbr.get(r.practice_status, str(r.practice_status)[:4]),
                                                        des, inj_ if isinstance(inj_, str) else ""))
        if int(rows.week.max()) < cur:
            print("    not on the Week %d report (healthy, or report not yet filed)" % cur)


# ---------------------------------------------------------------- LSP (--lsp)

FP_MAP = {"pass_yds": "pass_yd", "pass_tds": "pass_td", "pass_ints": "pass_int",
          "rush_yds": "rush_yd", "rush_tds": "rush_td",
          "rec_rec": "rec", "rec_yds": "rec_yd", "rec_tds": "rec_td",
          "fumbles": "fum_lost"}          # FP's 'fumbles' is what it scores at -2, i.e. lost
SLP_MAP = {"pass_yd": "pass_yd", "pass_td": "pass_td", "pass_int": "pass_int", "pass_2pt": "pass_2pt",
           "rush_yd": "rush_yd", "rush_td": "rush_td", "rush_2pt": "rush_2pt",
           "rec": "rec", "rec_yd": "rec_yd", "rec_td": "rec_td", "rec_2pt": "rec_2pt",
           "fum_lost": "fum_lost"}
STATS = ["pass_yd", "pass_td", "pass_int", "pass_2pt", "rush_yd", "rush_td", "rush_2pt",
         "rec", "rec_yd", "rec_td", "rec_2pt", "fum_lost"]


def _read_json_any(path):
    txt = open(path).read().strip()
    try:
        obj = json.loads(txt)
        return obj
    except json.JSONDecodeError:
        out = []
        for line in txt.splitlines():       # one JSON object per line
            line = line.strip().rstrip(",")
            if line.startswith("{"):
                out.append(json.loads(line))
        return out


def load_fp(paths):
    rows = {}
    for path in paths:
        obj = _read_json_any(path)
        lst = obj.get("projections", []) if isinstance(obj, dict) else obj
        for r in lst:
            s = r.get("stats", r)
            key = _norm(r["name"])
            rows[key] = dict(name=r["name"], team=r.get("team"), pos=r.get("position"),
                             fp_points=float(s.get("points_ppr", s.get("points", float("nan")))),
                             stats={v: float(s[k]) for k, v in FP_MAP.items() if k in s and s[k] is not None})
    return rows


def load_sleeper(path, week):
    """Sleeper projections: try the live endpoint first, then the file. None if neither."""
    rows = {}
    objs = []
    url = ("https://api.sleeper.com/projections/nfl/%d/%d?season_type=regular"
           "&position[]=QB&position[]=RB&position[]=WR&position[]=TE" % (SEASON, week))
    try:
        r = subprocess.run(["curl", "-s", "-m", "60", "-A", UA, url], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip().startswith("["):
            objs = json.loads(r.stdout)
            print("Sleeper projections: fetched live (%d players)" % len(objs))
    except Exception:
        objs = []
    if not objs and path:
        obj = _read_json_any(path)
        objs = obj if isinstance(obj, list) else [obj]
        print("Sleeper projections: from file %s (%d players; live fetch blocked by the sandbox proxy)" % (path, len(objs)))
    if not objs:
        print("Sleeper projections: not available (no live fetch, no --sleeper file). LSP uses FantasyPros only.")
        return None
    for r in objs:
        s = r.get("stats") or {}
        pl = r.get("player") or {}          # live feed nests the name/position under "player"
        nm = "%s %s" % (r.get("first_name") or pl.get("first_name", ""), r.get("last_name") or pl.get("last_name", ""))
        if not nm.strip() or not s:
            continue
        rows[_norm(nm)] = dict(name=nm.strip(), team=r.get("team") or pl.get("team"), pos=r.get("position") or pl.get("position"),
                               slp_points=float(s.get("pts_ppr") or float("nan")),
                               stats={v: float(s[k]) for k, v in SLP_MAP.items() if k in s and s[k] is not None})
    return rows


def _phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def p_range(mean, sd, lo, hi=None):
    """P(lo <= yards < hi) under Normal(mean, sd)."""
    if sd <= 0:
        return float(lo <= mean < (hi if hi is not None else 1e9))
    p = 1 - _phi((lo - mean) / sd)
    if hi is not None:
        p -= 1 - _phi((hi - mean) / sd)
    return max(p, 0.0)


def long_td_shares(st):
    """Share of 2026 TDs that went 50+ yds: per player (TDs involved) and per position."""
    g = st.groupby("player_id").agg(pos=("position", "last"), long=("long_td", "sum"),
                                    ptd=("passing_tds", "sum"), rtd=("rushing_tds", "sum"),
                                    ctd=("receiving_tds", "sum"))
    g["tds"] = g.ptd + g.rtd + g.ctd
    pos = g.groupby("pos").agg(long=("long", "sum"), tds=("tds", "sum"))
    pos_share = (pos.long / pos.tds.where(pos.tds > 0)).fillna(0).to_dict()
    return g, pos_share


def lsp(st, week, fp_paths, sleeper_path, names, out=None):
    rows_out = []
    fp = load_fp(fp_paths) if fp_paths else {}
    slp = load_sleeper(sleeper_path, week)
    if not fp and not slp:
        print("LSP: nothing to score (pass --fp and/or --sleeper).")
        return
    keys = [_norm(n) for n in names] if names else sorted(set(fp) | set(slp or {}))
    shares, pos_share = long_td_shares(st)
    print("\nLeague-Scored Projections, Week %d  (5-pt pass TD, -2 INT, full PPR, -2 fum lost, yardage + 50-yd TD bonuses)" % week)
    print("  bonus = E[yardage bonus] from Normal(mean, SD of 2026 weekly yds; floors 60 pass / 25 rush, rec) + E[50+ yd TD] x2")
    print("  %-24s %-3s %-3s | %6s = %6s + %5s | %7s %7s | %s" % ("player", "pos", "tm", "LSP", "base", "bonus", "FP pts", "SLP pts", "src"))
    for key in keys:
        a, b = fp.get(key), (slp or {}).get(key)
        if a is None and b is None:
            # try fuzzy on both
            pool = list(fp) + list(slp or {})
            hit = difflib.get_close_matches(key, pool, n=1, cutoff=0.8)
            if hit:
                a, b = fp.get(hit[0]), (slp or {}).get(hit[0])
        if a is None and b is None:
            print("  %-24s no projection in either source" % key)
            continue
        meta = a or b
        stats, src = {}, []
        for s_ in STATS:
            va = (a or {}).get("stats", {}).get(s_)
            vb = (b or {}).get("stats", {}).get(s_)
            if va is not None and vb is not None:
                stats[s_] = (va + vb) / 2
            elif va is not None:
                stats[s_] = va
            elif vb is not None:
                stats[s_] = vb
            else:
                stats[s_] = 0.0
        if a: src.append("FP")
        if b: src.append("SLP")
        base = sum(SC[k] * stats[k] for k in STATS)
        # yardage-bonus expectation from the player's own 2026 variance
        pid = find(st, meta["name"])
        hist = st[st.player_id == pid].sort_values("week") if pid else st.iloc[0:0]
        def sd_of(col, floor):
            v = hist[col]
            v = v[hist[["attempts", "carries", "targets"]].sum(axis=1) > 0]  # games he actually played
            s = float(v.std(ddof=1)) if len(v) >= 3 else float("nan")
            return max(s, floor) if not math.isnan(s) else floor
        bonus = 0.0
        notes = []
        if stats["pass_yd"] > 50:
            sd = sd_of("passing_yards", SD_FLOOR["pass_yd"])
            p3, p4 = p_range(stats["pass_yd"], sd, 300, 400), p_range(stats["pass_yd"], sd, 400)
            bonus += p3 * 1 + p4 * 5
            notes.append("P(300+)=%.0f%%" % (100 * (p3 + p4)))
        if stats["rush_yd"] > 20:
            sd = sd_of("rushing_yards", SD_FLOOR["rush_yd"])
            p1, p2 = p_range(stats["rush_yd"], sd, 100, 200), p_range(stats["rush_yd"], sd, 200)
            bonus += p1 * 1 + p2 * 5
            notes.append("P(100+ ru)=%.0f%%" % (100 * (p1 + p2)))
        if stats["rec_yd"] > 20:
            sd = sd_of("receiving_yards", SD_FLOOR["rec_yd"])
            p1, p2 = p_range(stats["rec_yd"], sd, 100, 200), p_range(stats["rec_yd"], sd, 200)
            bonus += p1 * 1 + p2 * 5
            notes.append("P(100+ rec)=%.0f%%" % (100 * (p1 + p2)))
        # 50+ yd TD bonus: projected TDs x share of 2026 TDs that went 50+ (player if >=5 TDs, else position)
        tds = stats["pass_td"] + stats["rush_td"] + stats["rec_td"]
        posn = meta.get("pos") or (hist.position.iloc[-1] if len(hist) else "WR")
        share = pos_share.get(posn, 0.0)
        if pid in shares.index and shares.loc[pid, "tds"] >= 5:
            share = shares.loc[pid, "long"] / shares.loc[pid, "tds"]
        ltd = tds * share * 2
        bonus += ltd
        total = base + bonus
        fpp = meta.get("fp_points", (a or {}).get("fp_points", float("nan"))) if a else float("nan")
        spp = (b or {}).get("slp_points", float("nan")) if b else float("nan")
        print("  %-24s %-3s %-3s | %6.2f = %6.2f + %5.2f | %7s %7s | %-6s %s; 50+TD %.2f" % (
            meta["name"][:24], posn, meta.get("team") or "", total, base, bonus,
            "%.2f" % fpp if not math.isnan(fpp) else "-", "%.2f" % spp if not math.isnan(spp) else "-",
            "+".join(src), ", ".join(notes), ltd))
        rows_out.append(dict(name=meta["name"], pos=posn, team=meta.get("team") or "", week=week,
                             lsp=round(total, 2), base=round(base, 2), bonus=round(bonus, 2),
                             fp_pts=None if math.isnan(fpp) else fpp, slp_pts=None if math.isnan(spp) else spp,
                             src="+".join(src)))
    if out and rows_out:
        df = pd.DataFrame(rows_out)
        if os.path.exists(out):   # merge: replace rows for the same name+week, keep the rest
            old = pd.read_csv(out)
            old = old[~(old.name.isin(df.name) & (old.week == week))]
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(out, index=False)
        print("  wrote %d rows to %s" % (len(rows_out), out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("players", nargs="*")
    ap.add_argument("--data", required=True)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--weeks", type=int, default=4)
    ap.add_argument("--lines", type=int)
    ap.add_argument("--sched")
    ap.add_argument("--from-week", type=int, default=13)
    ap.add_argument("--risers", action="store_true")
    ap.add_argument("--ids")
    ap.add_argument("--inj", action="store_true", help="injury trail for the named players")
    ap.add_argument("--lsp", type=int, metavar="WEEK", help="league-scored projections for WEEK")
    ap.add_argument("--fp", action="append", default=[], help="FantasyPros get_projections JSON (repeatable)")
    ap.add_argument("--sleeper", help="Sleeper projections JSON (fallback when the live fetch is blocked)")
    ap.add_argument("--out", help="with --lsp: append/replace rows in this CSV (name,pos,team,week,lsp,...) for sim_playoffs.py")
    a = ap.parse_args()
    if a.fetch:
        fetch(a.data)
    if a.lines:
        lines(a.data, a.lines)
    if a.players or a.sched or a.risers or a.ids or a.lsp or a.inj:
        st, ids = load(a.data)
        if a.ids:
            ids_lookup(ids, a.ids)
        if a.lsp:
            lsp(st, a.lsp, a.fp, a.sleeper, a.players, a.out)
        elif a.inj:
            inj(a.data, st, a.players)
        else:
            for nm in a.players:
                card(st, nm, a.weeks)
        if a.sched:
            sched(st, a.data, a.sched.split(","), a.from_week)
        if a.risers:
            risers(st)


if __name__ == "__main__":
    main()
