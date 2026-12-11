# ARCHIVED Dec 11, 2026 for the 2027 season. The 2026 trade deadline is the end of Week 14 (Mon Dec 14, 2026);
# nothing here runs in-season after that. sim_playoffs.py has its own lineup builder; lineup_value() below is the
# reference implementation of the same greedy best-lineup math (1 QB, 2 RB, 2 WR, 1 TE, 2 FLEX) and can be imported
# with importlib from claude/archive_2027/trade_cycles.py. Inputs still expect FantasyPros projections in
# league_<date>.json; in 2027 swap in LSP (usage_card.py --lsp --out) so loops are graded in league scoring.
#!/usr/bin/env python3
"""trade_cycles.py: multi-team (3+) trade finder for The League (Sleeper, 12 teams).

FantasyPros' Trade Analyzer only grades two-team trades. This script grades loops:
A sends to B, B sends to C, C sends back to A (and longer loops with --k 4).

How it scores (same yardstick for every team):
  * Each team's best legal lineup: 1 QB, 2 RB, 2 WR, 1 TE, 2 FLEX (RB/WR/TE).
  * Points = FantasyPros rest-of-season projections (PPR), QBs +1 per projected
    passing TD (this league pays 5, FantasyPros' preset pays 4).
  * Second opinion: the same lineup math on usage data (last-4-game league points
    from nflverse via usage_card.py). A trade is flagged "Agree" when both
    yardsticks say every team improves, "Split" when only FantasyPros does.
  * A team that receives more players than it sends drops its lowest-projected
    bench player; that cost is counted.

A loop is kept only if EVERY team's starting lineup improves by at least --min-gain
projected points (default 2.0 over the projection window), so each manager has a
reason to say yes. Loops are ranked by your own gain.

Inputs (all in --data):
  league_<date>.json  rosters, positions, QB/RB/TE projections (from FantasyPros)
  proj_wr.json        WR projections (from FantasyPros)
  nflverse files      fetched by usage_card.py --fetch (optional; enables usage check)

Run:
  python3 -I trade_cycles.py --data DIR --league league_dec9.json \
      --me "is it becuz im brown" --lock "Tetairoa McMillan,Jared Goff,Dalton Kincaid" \
      [--k 3] [--pool 9] [--max-give 2] [--min-gain 2] [--top 15]
"""
import argparse, itertools, json, os, sys
from collections import defaultdict

SLOTS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1}
FLEX = 2


def lineup_value(players, pos, score):
    """Best legal lineup total. Greedy is optimal for this slot structure."""
    by = defaultdict(list)
    for p in players:
        by[pos.get(p, "WR")].append(score.get(p, 0.0))
    for k in by:
        by[k].sort(reverse=True)
    total, left = 0.0, []
    for k, n in SLOTS.items():
        vals = by.get(k, [])
        total += sum(vals[:n])
        if k != "QB":
            left += vals[n:]
    left.sort(reverse=True)
    return total + sum(left[:FLEX])


def after(roster, gives, gets, pos, score):
    """Roster after a leg, dropping lowest-projected players if it grows."""
    new = [p for p in roster if p not in gives] + list(gets)
    extra = len(new) - len(roster)
    if extra > 0:
        drop = sorted([p for p in new if p not in gets], key=lambda p: score.get(p, 0))[:extra]
        new = [p for p in new if p not in drop]
    return new


def usage_scores(data, names, weeks=4):
    """Last-N-game league points x4 (projection-window scale). Players with no game
    in the last two data weeks (injured/inactive) are left out -> caller falls back."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import usage_card as uc
        st, _ = uc.load(data)
    except Exception as e:
        print("usage data not available (%s); FantasyPros only" % e, file=sys.stderr)
        return {}, None
    last_wk = int(st.week.max())
    out = {}
    for n in names:
        pid = uc.find(st, n.replace(" II", "").replace(" III", "").replace(" Jr.", "").replace(" Sr.", ""))
        if pid is None:
            continue
        d = st[st.player_id == pid].sort_values("week")
        if d.empty or int(d.week.iloc[-1]) < last_wk - 1:
            continue
        out[n] = float(d.tail(weeks).lg_pts.mean()) * 4
    return out, last_wk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--league", required=True)
    ap.add_argument("--me", required=True)
    ap.add_argument("--lock", default="", help="comma-separated players nobody may trade")
    ap.add_argument("--k", type=int, default=3, help="teams in the loop (3 or 4)")
    ap.add_argument("--pool", type=int, default=9, help="top-N players per team considered")
    ap.add_argument("--max-give", type=int, default=2)
    ap.add_argument("--min-gain", type=float, default=2.0)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--no-usage", action="store_true")
    ap.add_argument("--agree-only", action="store_true", help="show only loops where usage also says every team gains")
    ap.add_argument("--pending", default="", help="apply a pending 2-team deal first: 'Partner|my,players|their,players'")
    ap.add_argument("--my-cap", type=int, default=100000, help="max of my legs to expand (speed)")
    a = ap.parse_args()

    L = json.load(open(os.path.join(a.data, a.league)))
    rost = L["rosters"]
    pos = {}
    for k, names in L["pos"].items():
        for n in names:
            pos[n] = k
    fp = dict(L["proj"])
    wr = json.load(open(os.path.join(a.data, "proj_wr.json")))
    missing = []
    for team, ps in rost.items():
        for p in ps:
            if p not in pos:
                pos[p] = "WR"
            if p not in fp:
                if pos[p] == "WR" and p in wr:
                    fp[p] = wr[p]
                else:
                    fp[p] = 0.0
                    missing.append(p)
    if missing:
        print("No FantasyPros projection (scored 0, i.e. never a starter): " + ", ".join(sorted(missing)))
    lock = {x.strip() for x in a.lock.split(",") if x.strip()}
    if a.pending:
        partner, mine_out, theirs_out = [x.strip() for x in a.pending.split("|")]
        mo = [x.strip() for x in mine_out.split(",")]
        to = [x.strip() for x in theirs_out.split(",")]
        rost[a.me] = [p for p in rost[a.me] if p not in mo] + to
        rost[partner] = [p for p in rost[partner] if p not in to] + mo
        print("Pending deal applied first: %s sends %s; %s sends %s" % (a.me, ", ".join(mo), partner, ", ".join(to)))

    allp = [p for ps in rost.values() for p in ps]
    us, last_wk = ({}, None) if a.no_usage else usage_scores(a.data, allp)
    usage = {p: us.get(p, fp[p]) for p in allp}   # fallback to FantasyPros when no recent games

    base_fp = {t: lineup_value(ps, pos, fp) for t, ps in rost.items()}
    base_us = {t: lineup_value(ps, pos, usage) for t, ps in rost.items()}

    def packages(team):
        cand = sorted([p for p in rost[team] if p not in lock and fp[p] > 0], key=lambda p: -fp[p])[:a.pool]
        out = []
        for n in range(1, a.max_give + 1):
            out += list(itertools.combinations(cand, n))
        return out

    pk = {t: packages(t) for t in rost}
    teams = [t for t in rost if t != a.me]
    results = []

    def delta(team, gives, gets, score, base):
        return lineup_value(after(rost[team], gives, gets, pos, score), pos, score) - base[team]

    # loop: me -> T1 -> T2 (-> T3) -> me.  me receives from the last team.
    for chain in itertools.permutations(teams, a.k - 1):
        last = chain[-1]
        # prune on my own leg first: what I give x what I get
        mine = []
        for g in pk[a.me]:
            for r in pk[last]:
                d = delta(a.me, g, r, fp, base_fp)
                if d >= a.min_gain:
                    mine.append((d, g, r))
        if not mine:
            continue
        mine.sort(key=lambda x: -x[0])
        mine = mine[:a.my_cap]
        first = chain[0]
        for dme, g_me, g_last in mine:
            if a.k == 3:
                mid = chain[0]
                for g_mid in pk[mid]:
                    d_mid = delta(mid, g_mid, g_me, fp, base_fp)
                    if d_mid < a.min_gain:
                        continue
                    d_last = delta(last, g_last, g_mid, fp, base_fp)
                    if d_last < a.min_gain:
                        continue
                    legs = [(a.me, g_me, g_last), (mid, g_mid, g_me), (last, g_last, g_mid)]
                    results.append((dme, d_mid, d_last, legs))
            else:  # k == 4: me -> first -> second -> last -> me
                second = chain[1]
                for g_first in pk[first]:
                    d1 = delta(first, g_first, g_me, fp, base_fp)
                    if d1 < a.min_gain:
                        continue
                    for g_second in pk[second]:
                        d2 = delta(second, g_second, g_first, fp, base_fp)
                        if d2 < a.min_gain:
                            continue
                        d3 = delta(last, g_last, g_second, fp, base_fp)
                        if d3 < a.min_gain:
                            continue
                        legs = [(a.me, g_me, g_last), (first, g_first, g_me),
                                (second, g_second, g_first), (last, g_last, g_second)]
                        results.append((dme, d1, d2, legs, d3))

    def gains_ok(legs):
        n = len(legs)
        for i, (t, gives, gets) in enumerate(legs):
            if delta(t, gives, gets, fp, base_fp) < a.min_gain:
                return False
        return True

    def minimal(legs):
        """Drop loops padded with throw-ins: if removing one player from any package
        still leaves every team gaining, the smaller loop is the one to send."""
        n = len(legs)
        for i, (t, gives, _) in enumerate(legs):
            if len(gives) < 2:
                continue
            for p in gives:
                ng = tuple(x for x in gives if x != p)
                new = [list(l) for l in legs]
                new[i][1] = ng
                new[(i + 1) % n][2] = ng   # the next team in the loop receives this package
                if gains_ok([tuple(l) for l in new]):
                    return False
        return True

    # rank: my gain first, then the weakest partner's gain
    def key(r):
        return (-r[0], -min(r[1:-1] if a.k == 3 else (r[1], r[2], r[4])))
    results.sort(key=key)
    seen, shown = set(), 0
    print("\nBaseline lineup points (FantasyPros, projection window): %s %.1f" % (a.me, base_fp[a.me]))
    if last_wk:
        print("Usage second opinion: last-4-game league points through Week %d (x4)" % last_wk)
    print("Kept: every team's lineup gains >= %.1f FantasyPros points. %d loops found.\n" % (a.min_gain, len(results)))
    for r in results:
        legs = r[3]
        sig = tuple(sorted((t, tuple(sorted(g))) for t, g, _ in legs))
        if sig in seen:
            continue
        seen.add(sig)
        if not minimal(legs):
            continue
        rows, agree = [], True
        for t, gives, gets in legs:
            dfp = delta(t, gives, gets, fp, base_fp)
            dus = delta(t, gives, gets, usage, base_us)
            if dus <= 0:
                agree = False
            rows.append("   %-24s gives %-40s gets %-40s | FP %+5.1f  usage %+5.1f" % (
                t[:24], " + ".join(gives)[:40], " + ".join(gets)[:40], dfp, dus))
        if a.agree_only and not agree:
            continue
        shown += 1
        print("#%d  %s" % (shown, "Agree (usage says all gain)" if agree else "Split (usage says someone loses)"))
        print("\n".join(rows))
        print()
        if shown >= a.top:
            break


if __name__ == "__main__":
    main()
