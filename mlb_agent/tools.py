"""Tools the agent can call. Each tool wraps the existing model in app.py.

The model code is reached through a `backend` object (app.py imported via
_backtest_harness, which stubs out Streamlit). Tests pass a fake backend, so
they need no network and no API keys.
"""

from __future__ import annotations

import csv
import math
from datetime import date as _date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
BACKTEST_CSV = ROOT / "backtest_compare_heat_2025.csv"


def load_backend():
    """Import app.py without starting the Streamlit UI."""
    from _backtest_harness import app  # noqa: WPS433 (import inside function on purpose)
    return app


# ---------------------------------------------------------------------------
# JSON schemas the LLM sees
# ---------------------------------------------------------------------------

TOOL_SPECS = [
    {
        "name": "get_games",
        "description": "List MLB games on a date with probable starting pitchers. Use this first to find who plays whom.",
        "parameters": {
            "type": "object",
            "properties": {"date": {"type": "string", "description": "YYYY-MM-DD. Defaults to today."}},
        },
    },
    {
        "name": "get_moneyline_odds",
        "description": "Current DraftKings moneyline odds for today's MLB games (American odds).",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "predict_moneyline",
        "description": ("Run the book-anchored moneyline model for one team against an opponent at given American odds. "
                        "Returns model win probability, book implied probability, edge, expected value, the model's label "
                        "(Top Pick / Lean / No Bet) and the biggest factors."),
        "parameters": {
            "type": "object",
            "properties": {
                "team": {"type": "string", "description": "Team abbreviation, e.g. NYY"},
                "opponent": {"type": "string", "description": "Opponent abbreviation, e.g. BOS"},
                "american_odds": {"type": "integer", "description": "The team's moneyline, e.g. -135 or 120"},
            },
            "required": ["team", "opponent", "american_odds"],
        },
    },
    {
        "name": "project_strikeouts",
        "description": "Project a starting pitcher's strikeouts against an opponent and compare with a sportsbook line.",
        "parameters": {
            "type": "object",
            "properties": {
                "pitcher_first": {"type": "string"},
                "pitcher_last": {"type": "string"},
                "opponent": {"type": "string", "description": "Opposing team abbreviation"},
                "line": {"type": "number", "description": "Strikeout line, e.g. 5.5"},
                "over_odds": {"type": "integer", "description": "Default -110"},
                "under_odds": {"type": "integer", "description": "Default -110"},
            },
            "required": ["pitcher_first", "pitcher_last", "opponent", "line"],
        },
    },
    {
        "name": "model_track_record",
        "description": "The moneyline model's backtested record on the 2025 season. Use it to say how much to trust a pick.",
        "parameters": {"type": "object", "properties": {}},
    },
]


# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------

def _round(x, n=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


class Tools:
    def __init__(self, backend=None, http_get=requests.get, backtest_csv: Path = BACKTEST_CSV):
        self._backend = backend
        self._get = http_get
        self._csv = Path(backtest_csv)

    @property
    def app(self):
        if self._backend is None:
            self._backend = load_backend()
        return self._backend

    def call(self, name: str, args: dict) -> dict:
        fn = getattr(self, name, None)
        if name not in {t["name"] for t in TOOL_SPECS} or fn is None:
            return {"error": f"unknown tool {name!r}"}
        try:
            return fn(**(args or {}))
        except TypeError as e:
            return {"error": f"bad arguments for {name}: {e}"}
        except Exception as e:  # a failed data source should not crash the agent
            return {"error": f"{name} failed: {type(e).__name__}: {e}"}

    # -- tools ---------------------------------------------------------------

    def get_games(self, date: str | None = None) -> dict:
        date = date or _date.today().isoformat()
        resp = self._get("https://statsapi.mlb.com/api/v1/schedule",
                         params={"sportId": 1, "date": date, "hydrate": "probablePitcher,team"}, timeout=20)
        resp.raise_for_status()
        games = []
        for d in resp.json().get("dates", []):
            for g in d.get("games", []):
                side = lambda s: g["teams"][s]  # noqa: E731
                games.append({
                    "away": side("away")["team"].get("abbreviation"),
                    "home": side("home")["team"].get("abbreviation"),
                    "away_pitcher": side("away").get("probablePitcher", {}).get("fullName"),
                    "home_pitcher": side("home").get("probablePitcher", {}).get("fullName"),
                    "start_utc": g.get("gameDate"),
                    "status": g.get("status", {}).get("detailedState"),
                })
        return {"date": date, "count": len(games), "games": games}

    def get_moneyline_odds(self) -> dict:
        lines = self.app.parse_odds_api_moneylines(self.app.fetch_odds_api_moneylines())
        games = [{"away": v["away_abbrev"], "home": v["home_abbrev"], "away_ml": v["away_ml"],
                  "home_ml": v["home_ml"], "start_utc": v["start"]} for v in lines.values()]
        return {"book": "draftkings", "count": len(games), "games": games}

    def predict_moneyline(self, team: str, opponent: str, american_odds: int) -> dict:
        a = self.app
        odds = int(american_odds)
        r = a.team_moneyline_probability(team.upper(), opponent.upper(), american_odds_input=odds)
        p, implied = r["model_prob"], r["book_implied"]
        ev = a.expected_value(p, odds)
        adj = sorted((r.get("adjustments") or {}).items(), key=lambda kv: -abs(kv[1] or 0))[:5]
        label = a.moneyline_label(ev, p, implied, odds)
        summary = (f"The model gives {team.upper()} a {p:.1%} chance to beat {opponent.upper()}; odds of {odds:+d} imply "
                   f"{implied:.1%}. Edge {100 * (p - implied):+.1f} points, expected value {ev:+.3f} per $1 bet. Label: {label}.")
        return {
            "summary": summary,
            "team": team.upper(), "opponent": opponent.upper(), "american_odds": odds,
            "model_win_prob": _round(p), "book_implied_prob": _round(implied),
            "edge": _round(p - implied), "expected_value_per_dollar": _round(ev),
            "label": label,
            "top_factors_logit": {k: _round(v) for k, v in adj},
            "team_starter": (r.get("sel_p_info") or {}).get("name"),
            "opponent_starter": (r.get("opp_p_info") or {}).get("name"),
            "is_home": bool((r.get("matchup") or {}).get("selected_is_home")) if r.get("matchup") else None,
            **({} if r.get("matchup") else {"note": (
                "No game between these teams today. This uses season stats and league-average defaults for "
                "starters and recent form, so treat it as a hypothetical, not a pick for a real game.")}),
        }

    def project_strikeouts(self, pitcher_first: str, pitcher_last: str, opponent: str, line: float,
                           over_odds: int = -110, under_odds: int = -110) -> dict:
        a = self.app
        pid = a.get_player_id(pitcher_last, pitcher_first)
        if pid is None:
            return {"error": f"no MLB player found for {pitcher_first} {pitcher_last}"}
        proj = a.compute_pitcher_k_projection(int(pid), opponent.upper())
        if not proj:
            return {"error": "not enough Statcast starts this season to project strikeouts"}
        p_over = a.estimate_over_probability(proj["projection"], float(line), proj.get("std_dev"))
        over_ev, under_ev = a.expected_value(p_over, int(over_odds)), a.expected_value(1 - p_over, int(under_odds))
        edge = proj["projection"] - float(line)
        return {
            "pitcher": f"{pitcher_first} {pitcher_last}", "opponent": opponent.upper(), "line": float(line),
            "projected_ks": _round(proj["projection"], 2), "season_avg_ks": _round(proj.get("season_avg"), 2),
            "recent_avg_ks": _round(proj.get("recent_avg"), 2), "starts_this_season": proj.get("season_starts"),
            "prob_over": _round(p_over), "over_ev": _round(over_ev), "under_ev": _round(under_ev),
            "label": a.confidence_label(edge, over_ev, under_ev),
        }

    def model_track_record(self) -> dict:
        n = wins = 0
        profit = 0.0
        with self._csv.open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("v3_correct") not in ("0", "1"):
                    continue
                n += 1
                won = row["v3_correct"] == "1"
                wins += won
                profit += (100 / 110) if won else -1.0
        return {
            "season": 2025, "games_backtested": n,
            "accuracy": _round(wins / n) if n else None,
            "roi_flat_bet_at_minus_110": _round(profit / n) if n else None,
            "caveat": ("Backtest has mild look-ahead: some season-total stats (FanGraphs, team stats) are fetched "
                       "as of today, not as of each game date. Treat these numbers as optimistic."),
        }
