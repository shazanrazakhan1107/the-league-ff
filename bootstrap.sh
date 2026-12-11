#!/usr/bin/env bash
# One-call setup for a Claude session working on The League (Sleeper FF).
# Usage:  curl -sL https://raw.githubusercontent.com/shazanrazakhan1107/the-league-ff/main/bootstrap.sh | bash
# Result: ./scripts (the four tools), ./data (nflverse files + waiver history). About 30 MB, ~1 minute.
set -e
BASE="${BASE:-https://raw.githubusercontent.com/shazanrazakhan1107/the-league-ff/main}"
mkdir -p scripts data
for f in usage_card.py faab_model.py sim_playoffs.py wx.py; do
  curl -sL -m 60 -o "scripts/$f" "$BASE/scripts/$f"
done
for f in waivers_2026.csv faab_trades.csv; do
  curl -sL -m 60 -o "data/$f" "$BASE/data/$f"
done
python3 -I scripts/usage_card.py --data data --fetch
echo "ready: scripts/ and data/ in $(pwd)"
