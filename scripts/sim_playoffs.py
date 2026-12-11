#!/usr/bin/env python3
"""sim_playoffs.py: Monte Carlo playoff simulator for The League (Sleeper, 7 teams, Weeks 15-17).

Bracket (Sleeper default, no reseeding): Week 15: 2v7, 3v6, 4v5; seed 1 byes.
Week 16: 1 vs winner(4v5), winner(2v7) vs winner(3v6). Week 17: final.
Pass --bracket winners_bracket.json once Sleeper posts it (after the last Week 14 game) to use the real one.

Per player per week: score ~ Normal(mean, SD). mean = LSP for that week from --lsp CSV(s)
(usage_card.py --lsp ... --out lsp.csv); if a week has no LSP for him, the latest LSP week is
reused (flagged), else his last-4 league pts/gm proxy from nflverse. SD = SD of his 2026 weekly
league points (floor 5). QB and his WR/TE share a team factor (pairwise correlation 0.2).
Out/Doubtful on the latest nflverse injury report -> 0. Lineups: best legal lineup by mean
(1 QB, 2 RB, 2 WR, 1 TE, 2 FLEX) for every team, each week.

Run:
  python3 -I sim_playoffs.py --data data --rosters data/sleeper_rosters.json --users data/sleeper_users.json \
      --lsp data/lsp.csv --me 12 [--bracket data/winners_bracket.json] [--sims 10000] \
      [--swap "Josh Jacobs>Devin Singletary"] [--add "Devin Singletary"] [--out-week 15]
--swap / --add build an alternative version of MY roster and report both.
"""
import argparse, importlib.util, json, os, sys
import numpy as np
import pandas as pd

SLOTS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1}
FLEX = 2
RHO = 0.2
SD_FLOOR = 5.0
WEEKS = [15, 16, 17]


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def best_lineup(players, pos, mean):
    """Greedy best legal lineup; returns list of player ids."""
    by = {}
    for p in players:
        by.setdefault(pos.get(p, "WR"), []).append(p)
    for k in by:
        by[k].sort(key=lambda p: -mean.get(p, 0.0))
    picked, rest = [], []
    for k, n in SLOTS.items():
        picked += by.get(k, [])[:n]
        if k != "QB":
            rest += by.get(k, [])[n:]
    rest.sort(key=lambda p: -mean.get(p, 0.0))
    return picked + rest[:FLEX]


def seeds_from_rosters(R):
    order = sorted(R, key=lambda r: (-r["wins"], -(r["fpts"] + r["fpts_decimal"] / 100)))
    return [r["roster_id"] for r in order[:7]]


def default_bracket(seeds):
    """Returns rounds: list of lists of (slot_a, slot_b) where slot is ('seed', i) or ('w', round, match)."""
    s = {i + 1: seeds[i] for i in range(7)}
    r1 = [(("t", s[2]), ("t", s[7])), (("t", s[3]), ("t", s[6])), (("t", s[4]), ("t", s[5]))]
    r2 = [(("t", s[1]), ("w", 1, 2)), (("w", 1, 0), ("w", 1, 1))]
    r3 = [(("w", 2, 0), ("w", 2, 1))]
    return [r1, r2, r3]


def bracket_from_sleeper(B):
    """Sleeper winners_bracket: [{r, m, t1, t2, t1_from:{w:m}, t2_from:{w:m}, ...}]. Only winners' paths (w) matter."""
    rounds = {}
    for g in B:
        if g.get("p") not in (None, 1):   # placement games other than the final (p=1 is the championship)
            continue
        def side(t, frm):
            if t is not None:
                return ("t", t)
            if frm and "w" in frm:
                m = frm["w"]
                src = next(x for x in B if x["m"] == m)
                return ("w", src["r"], [x["m"] for x in B if x["r"] == src["r"] and x.get("p") in (None, 1)].index(m))
            return None
        a, b = side(g.get("t1"), g.get("t1_from")), side(g.get("t2"), g.get("t2_from"))
        rounds.setdefault(g["r"], []).append((a, b))
    return [rounds[r] for r in sorted(rounds)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--rosters", required=True)
    ap.add_argument("--users", required=True)
    ap.add_argument("--lsp", action="append", default=[], help="CSV from usage_card.py --lsp --out (repeatable)")
    ap.add_argument("--bracket", default=None, help="Sleeper winners_bracket JSON")
    ap.add_argument("--me", type=int, default=12)
    ap.add_argument("--sims", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--swap", action="append", default=[], help='"Out>In" on my roster (In may be a free agent)')
    ap.add_argument("--add", action="append", default=[], help="add a free agent to my roster (drops nobody; lineup picks the best)")
    ap.add_argument("--drop", action="append", default=[], help="remove a player from my roster in the alternative scenario")
    ap.add_argument("--set", action="append", default=[], help='"Name=value": override a player\'s LSP mean in BOTH scenarios (e.g. an IR player)')
    ap.add_argument("--usage-card", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "usage_card.py"))
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    uc = load_mod("usage_card", a.usage_card)
    st, ids = uc.load(a.data)
    R = json.load(open(a.rosters))
    U = {u["user_id"]: u for u in json.load(open(a.users))}
    teams = {r["roster_id"]: U[r["owner_id"]]["team_name"] for r in R}

    m = ids.dropna(subset=["sleeper_id"]).copy()
    m["sid"] = m.sleeper_id.astype(float).astype(int).astype(str)
    m = m.drop_duplicates("sid").set_index("sid")
    sid2name, sid2pos, sid2team, sid2gsis = m.name.to_dict(), m.position.to_dict(), m.team.to_dict(), m.gsis_id.to_dict()
    name2sid = {uc._norm(str(n)): s for s, n in sid2name.items()}

    # per-player history: SD and proxy mean
    hist = st.sort_values("week").groupby("player_id")
    sd_g = hist.lg_pts.std(ddof=1).fillna(SD_FLOOR).clip(lower=SD_FLOOR).to_dict()
    last4 = hist.tail(4).groupby("player_id").lg_pts.mean().to_dict()
    lastwk = hist.week.max().to_dict()
    cur_wk = int(st.week.max())
    out_ids = set()
    ip = os.path.join(a.data, "injuries_2026.csv")
    if os.path.exists(ip):
        inj = pd.read_csv(ip, low_memory=False)
        inj = inj[inj.week == inj.week.max()]
        out_ids = set(inj[inj.report_status.isin(["Out", "Doubtful"])].gsis_id.dropna())

    # LSP by (name, week)
    lsp = {}
    for f in a.lsp:
        d = pd.read_csv(f)
        for _, r in d.iterrows():
            lsp[(uc._norm(str(r["name"])), int(r.week))] = float(r.lsp)
    lsp_weeks = sorted({w for _, w in lsp})

    def mean_for(sid, week):
        key = uc._norm(str(sid2name.get(sid, "")))
        if key in overrides:
            return overrides[key], "set"
        if (key, week) in lsp:
            return lsp[(key, week)], "LSP"
        prior = [w for w in lsp_weeks if w < week and (key, w) in lsp]
        if prior:
            return lsp[(key, prior[-1])], "LSP wk%d" % prior[-1]
        g = sid2gsis.get(sid)
        if g in out_ids:
            return 0.0, "OUT"
        if g in last4 and lastwk.get(g, 0) >= cur_wk - 2:
            return float(last4[g]), "proxy"
        return 0.0, "none"

    rosters = {r["roster_id"]: list(r["players"]) for r in R}
    # alternative roster for me
    alt = list(rosters[a.me])
    for sw in a.swap:
        o, _, i = sw.partition(">")
        so, si = name2sid.get(uc._norm(o)), name2sid.get(uc._norm(i))
        if so is None or si is None:
            print("swap not resolved: %s" % sw); continue
        alt = [p for p in alt if p != so] + [si]
    for ad in a.add:
        si = name2sid.get(uc._norm(ad))
        if si is None:
            print("add not resolved: %s" % ad); continue
        alt.append(si)
    for dr in a.drop:
        si = name2sid.get(uc._norm(dr))
        if si is None:
            print("drop not resolved: %s" % dr); continue
        alt = [p for p in alt if p != si]
    overrides = {}
    for st_ in a.set:
        n_, _, v_ = st_.partition("=")
        overrides[uc._norm(n_)] = float(v_)
    scenarios = {"current": rosters}
    if alt != rosters[a.me]:
        r2 = dict(rosters); r2[a.me] = alt
        scenarios["alternative"] = r2

    seeds = seeds_from_rosters(R)
    if a.bracket and os.path.exists(a.bracket):
        rounds = bracket_from_sleeper(json.load(open(a.bracket)))
        print("Bracket: Sleeper winners_bracket")
    else:
        rounds = default_bracket(seeds)
        print("Bracket: default (record, then points for): seeds " + ", ".join("%d %s" % (i + 1, teams[s]) for i, s in enumerate(seeds)))
    alive = set(seeds)
    if a.me not in alive:
        print("NOTE: my roster is not in the top 7 by the current standings; sim still runs for the bracket shown.")

    for label, rost in scenarios.items():
        print("\n=== %s ===" % label)
        # lineups and draws per week
        week_scores = {}
        for w in WEEKS:
            pids = sorted({p for t in alive for p in rost[t]})
            idx = {p: i for i, p in enumerate(pids)}
            mu = np.zeros(len(pids)); sd = np.zeros(len(pids)); src = {}
            for p in pids:
                mu[idx[p]], src[p] = mean_for(p, w)
                sd[idx[p]] = float(sd_g.get(sid2gsis.get(p), SD_FLOOR)) if mu[idx[p]] > 0 else 0.0
            # correlated draws, common random numbers: each player's noise is keyed to his id and the
            # week, each team factor to the team and the week, so scenarios differ only by the lineup.
            z = np.zeros((a.sims, len(pids)))
            for p in pids:
                z[:, idx[p]] = np.random.default_rng([a.seed, w, int(p) if p.isdigit() else abs(hash(p)) % 10**9]).standard_normal(a.sims)
            tm = {}
            for p in pids:
                if sid2pos.get(p) in ("QB", "WR", "TE"):
                    tm.setdefault(str(sid2team.get(p)), []).append(idx[p])
            for t, cols in tm.items():
                f = np.random.default_rng([a.seed, w, abs(hash(t)) % 10**9 + 7]).standard_normal((a.sims, 1))
                z[:, cols] = np.sqrt(RHO) * f + np.sqrt(1 - RHO) * z[:, cols]
            scores = mu + sd * z
            means = {p: mu[idx[p]] for p in pids}
            lineups = {t: best_lineup(rost[t], sid2pos, means) for t in alive}
            week_scores[w] = {t: scores[:, [idx[p] for p in lineups[t]]].sum(axis=1) for t in alive}
            if w == WEEKS[0]:
                for t in sorted(alive, key=lambda t: seeds.index(t)):
                    lu = lineups[t]
                    print("  Week %d %-24s proj %6.1f | %s" % (w, teams[t][:24], sum(means[p] for p in lu),
                          ", ".join("%s %.1f%s" % (sid2name.get(p, p), means[p], "" if src[p] == "LSP" else "(%s)" % src[p]) for p in lu)))
        # simulate bracket
        adv = {t: np.zeros(len(rounds) + 1, dtype=int) for t in alive}   # adv[t][r] = times t won round r (1-based)
        rng = np.random.default_rng(a.seed)
        for s in range(a.sims):
            winners = {}
            for ri, rnd in enumerate(rounds):
                w = WEEKS[ri]
                for mi, (sa, sb) in enumerate(rnd):
                    def res(x):
                        return x[1] if x[0] == "t" else winners[(x[1], x[2])]
                    ta, tb = res(sa), res(sb)
                    pa, pb = week_scores[w][ta][s], week_scores[w][tb][s]
                    win = ta if pa > pb or (pa == pb and rng.random() < 0.5) else tb
                    winners[(ri + 1, mi)] = win
                    adv[win][ri + 1] += 1
        print("  %-24s %8s %8s %8s" % ("team", "P(R1 win)", "P(final)", "P(title)"))
        for t in sorted(alive, key=lambda t: -adv[t][len(rounds)]):
            r1 = adv[t][1] / a.sims if t != seeds[0] else float("nan")
            print("  %-24s %8s %8.1f%% %8.1f%%%s" % (teams[t][:24], "bye" if np.isnan(r1) else "%.1f%%" % (100 * r1),
                  100 * adv[t][2] / a.sims, 100 * adv[t][3] / a.sims, "  <- me" if t == a.me else ""))


if __name__ == "__main__":
    main()
