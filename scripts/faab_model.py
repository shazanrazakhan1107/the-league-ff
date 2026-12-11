#!/usr/bin/env python3
"""faab_model.py: who needs a waiver target, what rivals can pay, and the bid that wins.

The League (Sleeper): FAAB $250, $0 bids allowed, claims Wed 3:00 AM ET, ties by rolling
waiver priority. FAAB is worthless after Week 17.

Inputs (all JSON/CSV files Claude writes from Sleeper, since the sandbox proxy blocks api.sleeper.app):
  --rosters   Sleeper /league/{id}/rosters            (array)
  --users     Sleeper /league/{id}/users               (array of {user_id, display_name, team_name})
  --waivers   CSV week,status,roster_id,bid,player_id  (every waiver claim, Weeks 1-N, complete and failed)
  --faab-trades CSV week,sender_roster,receiver_roster,amount   (FAAB moved in trades)
  --trending  Sleeper /players/nfl/trending/add JSON   (optional)
  --data DIR  nflverse files from usage_card.py --fetch (db_playerids.csv + stats for the strength proxy)
Targets: "Name=LSP" where LSP is this week's league-scored projection from usage_card.py --lsp;
without =LSP the model uses his last-4 league points per game as a proxy and says so.

Run:
  python3 -I faab_model.py --data data --rosters data/sleeper_rosters.json --users data/sleeper_users.json \
      --waivers data/waivers_2026.csv --faab-trades data/faab_trades.csv --trending data/trending_add.json \
      --me 12 "Jaylen Warren=12.4" "Tre Tucker"
"""
import argparse, importlib.util, json, os, sys
import pandas as pd

BUDGET = 250
SLOTS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1}
FLEX = 2


def load_usage_card(path):
    spec = importlib.util.spec_from_file_location("usage_card", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def strength(st, weeks=4):
    """Proxy value per gsis id: mean league pts over his last `weeks` games played (0 if none)."""
    d = st.sort_values("week").groupby("player_id").tail(weeks)
    g = d.groupby("player_id").agg(val=("lg_pts", "mean"), last_wk=("week", "max"), pos=("position", "last"))
    return g


def inj_out(data):
    """gsis ids whose latest nflverse injury row says Out / Doubtful / IR this week."""
    p = os.path.join(data, "injuries_2026.csv")
    if not os.path.exists(p):
        return set(), 0
    d = pd.read_csv(p, low_memory=False)
    wk = int(d.week.max())
    d = d[d.week == wk]
    bad = d[d.report_status.isin(["Out", "Doubtful"])]
    return set(bad.gsis_id.dropna()), wk


def best_lineup(players, val, pos):
    """players: list of sleeper ids. Returns (starters dict slot->[(sid,val)], marginal value per position)."""
    pool = sorted([(val.get(s, 0.0), s) for s in players if pos.get(s) in SLOTS], reverse=True)
    used, lineup = set(), {}
    for P, n in SLOTS.items():
        picks = [(v, s) for v, s in pool if pos[s] == P and s not in used][:n]
        lineup[P] = picks
        used.update(s for _, s in picks)
    flex = [(v, s) for v, s in pool if pos[s] in ("RB", "WR", "TE") and s not in used][:FLEX]
    lineup["FLEX"] = flex
    used.update(s for _, s in flex)
    # marginal value a new player at position P must beat to start: the weakest of P's starters
    # or the weakest FLEX (for RB/WR/TE); QB only its own slot.
    marg = {}
    for P in SLOTS:
        own = [v for v, _ in lineup[P]] or [0.0]
        if P == "QB":
            marg[P] = min(own)
        else:
            fl = [v for v, _ in lineup["FLEX"]] or [0.0]
            marg[P] = min(min(own), min(fl))
    return lineup, marg


def bid_style(w, trades):
    """Per roster: budget at the time of each claim, win bids as % of budget then, aggressiveness."""
    w = w.sort_values(["week", "roster_id"]).copy()
    out = {}
    for rid, g in w.groupby("roster_id"):
        spent, rows = 0, []
        for wk, gw in g.groupby("week"):
            tr = trades[(trades.week <= wk) & (trades.sender_roster == rid)].amount.sum() - \
                 trades[(trades.week <= wk) & (trades.receiver_roster == rid)].amount.sum()
            left = BUDGET - spent - tr
            for _, r in gw.iterrows():
                rows.append(dict(week=wk, status=r.status, bid=r.bid, left=left,
                                 pct=(r.bid / left) if left > 0 else float("nan")))
            spent += gw[gw.status == "complete"].bid.sum()
        df = pd.DataFrame(rows)
        wins = df[df.status == "complete"]
        nz = wins[wins.bid > 0]
        out[rid] = dict(claims=len(df), wins=len(wins), zero_wins=int((wins.bid == 0).sum()),
                        med_win=float(nz.bid.median()) if len(nz) else 0.0,
                        max_win=float(wins.bid.max()) if len(wins) else 0.0,
                        med_pct=float(nz.pct.median()) if len(nz) else 0.0,
                        max_pct=float(nz.pct.max()) if len(nz) else 0.0,
                        last_wk=int(df.week.max()))
    return out


def round_up_bid(b):
    b = int(round(b))
    if b % 5 == 0:
        b += 1
    return max(b, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+", help='"Name" or "Name=LSP"')
    ap.add_argument("--data", required=True)
    ap.add_argument("--rosters", required=True)
    ap.add_argument("--users", required=True)
    ap.add_argument("--waivers", required=True)
    ap.add_argument("--faab-trades", default=None)
    ap.add_argument("--trending", default=None)
    ap.add_argument("--me", type=int, default=12)
    ap.add_argument("--cap", type=int, default=None, help="most I will pay (default: my whole balance if he starts for me)")
    ap.add_argument("--playoff-ids", default=None, help="comma list of roster_ids still alive; others are labeled eliminated and left out of the winning bid")
    ap.add_argument("--usage-card", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "usage_card.py"))
    a = ap.parse_args()

    uc = load_usage_card(a.usage_card)
    st, ids = uc.load(a.data)
    R = json.load(open(a.rosters))
    U = {u["user_id"]: u for u in json.load(open(a.users))}
    w = pd.read_csv(a.waivers)
    trades = pd.read_csv(a.faab_trades) if a.faab_trades and os.path.exists(a.faab_trades) else \
        pd.DataFrame(columns=["week", "sender_roster", "receiver_roster", "amount"])
    trending = json.load(open(a.trending)) if a.trending and os.path.exists(a.trending) else []

    # id maps
    m = ids.dropna(subset=["sleeper_id"]).copy()
    m["sid"] = m.sleeper_id.astype(float).astype(int).astype(str)
    m = m.drop_duplicates("sid").set_index("sid")
    sid2gsis = m.gsis_id.to_dict()
    sid2name = m.name.to_dict()
    sid2pos = m.position.to_dict()
    name2sid = {str(n).lower(): s for s, n in sid2name.items()}
    gsis2sid = {g: s for s, g in sid2gsis.items() if isinstance(g, str)}

    S = strength(st)
    out_ids, inj_wk = inj_out(a.data)
    cur_wk = int(st.week.max())
    val = {}
    for sid, g in sid2gsis.items():
        if g in S.index:
            v = float(S.loc[g, "val"])
            if g in out_ids or int(S.loc[g, "last_wk"]) < cur_wk - 2:   # out, or no stats in 3 weeks
                v = 0.0
            val[sid] = v
    styles = bid_style(w, trades)
    teams = {r["roster_id"]: U[r["owner_id"]]["team_name"] for r in R}
    left = {r["roster_id"]: BUDGET - r["waiver_budget_used"] for r in R}
    prio = {r["roster_id"]: r["waiver_position"] for r in R}
    rostered = {s for r in R for s in r["players"]}
    trend_rank = {t["player_id"]: i + 1 for i, t in enumerate(trending)}
    alive = set(int(x) for x in a.playoff_ids.split(",")) if a.playoff_ids else set(teams)

    print("FAAB model | nflverse stats through Week %d | injuries through Week %d | strength proxy = last-4 league pts/gm (0 if Out/Doubtful or no stats in 3 wks)"
          % (cur_wk, inj_wk))
    print("Balances: " + ", ".join("%s $%d (prio %d)" % (teams[r], left[r], prio[r]) for r in sorted(left, key=lambda k: -left[k])))
    print("\nBid style (winning bids, % of the budget they had at the time):")
    print("  %-26s claims wins $0wins  med$  max$  med%%  max%%" % "team")
    for rid in sorted(styles):
        s = styles[rid]
        print("  %-26s %5d %4d %5d %5.0f %5.0f %5.0f %5.0f" % (teams.get(rid, rid)[:26], s["claims"], s["wins"], s["zero_wins"],
                                                           s["med_win"], s["max_win"], 100 * s["med_pct"], 100 * s["max_pct"]))

    lineups = {r["roster_id"]: best_lineup(r["players"], val, sid2pos) for r in R}

    for tgt in a.targets:
        name, _, lsp = tgt.partition("=")
        key = name.strip().lower()
        sid = name2sid.get(key)
        if sid is None:
            hits = [k for k in name2sid if key in k]
            sid = name2sid[hits[0]] if len(hits) == 1 else None
        if sid is None:
            print("\n== %s: not in the id map (check spelling)" % name)
            continue
        pos = sid2pos.get(sid)
        if lsp:
            tv, src = float(lsp), "LSP (given)"
        else:
            tv, src = val.get(sid, 0.0), "last-4 league pts/gm proxy (no LSP given)"
        print("\n== %s  %s %s | value %.1f (%s) | %s | trending add rank %s" % (
            sid2name[sid], pos, m.loc[sid, "team"], tv, src,
            "ROSTERED by %s" % teams.get(next((r["roster_id"] for r in R if sid in r["players"]), None)) if sid in rostered else "free agent",
            trend_rank.get(sid, "not top 25")))
        my_lu, my_marg = lineups[a.me]
        my_gap = tv - my_marg[pos]
        print("  me: he %s for me (beats my weakest %s/FLEX starter by %+.1f)" % ("STARTS" if my_gap > 0 else "does not start", pos, my_gap))
        needy = []
        for r in R:
            rid = r["roster_id"]
            if rid == a.me:
                continue
            lu, marg = lineups[rid]
            gap = tv - marg[pos]
            if gap > 0:
                needy.append((gap, rid))
        needy.sort(reverse=True)
        print("  rivals who would start him (gap over their weakest eligible starter):")
        if not needy:
            print("    none: uncontested unless someone stashes him; a $1 bid beats every $0 claim")
        for gap, rid in needy:
            s = styles.get(rid, dict(med_pct=0, max_pct=0, med_win=0, wins=0))
            typical = s["med_pct"] * left[rid]
            tag = "  <- ELIMINATED, left out of the winning bid" if rid not in alive else (
                "  <- $0: wins only if uncontested / by priority" if left[rid] == 0 else "")
            print("    %-26s $%3d left (prio %2d)  gap %+5.1f  typical bid $%.0f (%.0f%% of budget), max $%d%s" % (
                teams[rid][:26], left[rid], prio[rid], gap, typical, 100 * s["med_pct"], left[rid], tag))
        max_needy = max([left[rid] for _, rid in needy if rid in alive], default=0)
        cap = a.cap if a.cap is not None else (left[a.me] if my_gap > 0 else max(1, int(left[a.me] * 0.25)))
        win = min(cap, max_needy + 1)
        win = round_up_bid(win) if win > 0 else 1
        if win > left[a.me]:
            win = left[a.me]
        print("  BID THAT WINS: $%d  (= min(cap $%d, max needy balance $%d + 1), $1 above a round number; my balance $%d)" % (
            win, cap, max_needy, left[a.me]))
        if needy and max_needy + 1 > cap:
            print("  note: %s can outbid my cap; if he is a Weeks 15-17 starter for me, raise the cap (FAAB is worthless after Week 17)"
                  % teams[[rid for _, rid in needy if rid in alive and left[rid] == max_needy][0]])


if __name__ == "__main__":
    main()
