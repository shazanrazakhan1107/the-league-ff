# The League (Sleeper FF): scripts and data

Tools Claude runs for Shazan's fantasy league. Public so any Claude session (chat or scheduled task) can fetch them with one command instead of retyping them from the project docs.

    curl -sL https://raw.githubusercontent.com/shazanrazakhan1107/the-league-ff/main/bootstrap.sh | bash

- `scripts/usage_card.py`: usage cards, `--lsp` (league-scored projections), `--inj`, `--risers`, `--lines`, `--sched`, `--ids`
- `scripts/faab_model.py`: who needs a waiver target, rivals' balances and bid style, the bid that wins
- `scripts/sim_playoffs.py`: 10,000-run playoff bracket simulator (`--swap`, `--add`, `--drop`, `--set` for alternatives)
- `scripts/wx.py`: NWS wind, gust and rain at kickoff for outdoor games
- `scripts/trade_cycles_2027.py`: 3-team trade loop search (archived until the 2027 season)
- `data/waivers_2026.csv`, `data/faab_trades.csv`: every FAAB claim and FAAB trade in the league, Weeks 1-14 (public Sleeper data)

The rules and method live in the Claude project docs (skill_startsit.md, skill_faab.md, skill_playoffs.md, skill_trades.md, data_sources.md). This repo is only the code and the data snapshots. Nothing here is private: the league id and transaction log are public on Sleeper's API.
