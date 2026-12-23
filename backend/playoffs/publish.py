"""Validate and atomically replace the current compact CFP snapshot."""

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sqlalchemy import text

from backend.playoffs.forecast import SELECTED
from backend.playoffs.rules import BRACKET_PATHS, ROUNDS
from backend.playoffs.serving_payload import GAME_COLUMNS, TEAM_COLUMNS


def validate(payload):
    if payload["schema_version"] != 2 or payload["season"] != 2026:
        raise ValueError("Only the reviewed 2026 compact contract is supported")
    if payload["stage"] not in ("projected", "selected"):
        raise ValueError("Unknown forecast stage")
    if (
        payload["team_columns"] != TEAM_COLUMNS
        or payload["game_columns"] != GAME_COLUMNS
    ):
        raise ValueError("Unexpected payload columns")
    teams = [dict(zip(TEAM_COLUMNS, row, strict=True)) for row in payload["teams"]]
    ids = {t["id"] for t in teams}
    if len(teams) != 138 or len(ids) != len(teams):
        raise ValueError("Incomplete or duplicate FBS field")
    for t in teams:
        for key in TEAM_COLUMNS[8:13] + TEAM_COLUMNS[15:]:
            if not np.isfinite(t[key]) or not 0 <= t[key] <= 1:
                raise ValueError(f"Invalid probability: {key}")
        if not (
            t["champion"] <= t["final"] <= t["semifinal"]
            and t["semifinal"] <= t["quarterfinal"] <= t["playoff"]
            and t["bye"] <= t["quarterfinal"]
            and t["conference_champion"] <= t["conference_title_game"]
        ):
            raise ValueError("Inconsistent nested probabilities")
    for key, total in [
        ("playoff", 12),
        ("bye", 4),
        ("quarterfinal", 8),
        ("semifinal", 4),
        ("final", 2),
        ("champion", 1),
    ]:
        np.testing.assert_allclose(
            sum(t[key] for t in teams), total, atol=1e-10, rtol=0
        )
    for conference in {t["conference"] for t in teams}:
        members = [t for t in teams if t["conference"] == conference]
        for key, total in [("conference_champion", 1), ("conference_title_game", 2)]:
            np.testing.assert_allclose(
                sum(t[key] for t in members),
                0 if conference == "Independent" else total,
                atol=1e-10,
                rtol=0,
            )
    bracket = payload["bracket"]
    if (
        sorted(s["seed"] for s in bracket) != list(range(1, 13))
        or len({s["team_id"] for s in bracket}) != 12
        or not ids.issuperset(s["team_id"] for s in bracket)
    ):
        raise ValueError("Invalid bracket")
    validate_path(payload["path"], bracket)
    by_id = {t["id"]: t for t in teams}
    stage = dict(zip(ROUNDS, ["quarterfinal", "semifinal", "final", "champion"]))
    for g in payload["path"]:
        if g["home_points"] is None:
            continue
        loser = g["away"] if g["winner"] == g["home"] else g["home"]
        if (
            by_id[g["winner"]][stage[g["round"]]] != 1
            or by_id[loser][stage[g["round"]]] != 0
        ):
            raise ValueError("Odds disagree with a completed playoff game")
    if payload["stage"] == "selected" and any(
        t["playoff"] != (t["id"] in {s["team_id"] for s in bracket}) for t in teams
    ):
        raise ValueError("A selected field is certain")
    names = ids | {int(i) for i in payload["opponent_names"]}
    games = [dict(zip(GAME_COLUMNS, row, strict=True)) for row in payload["games"]]
    if len({g["id"] for g in games}) != len(games):
        raise ValueError("Duplicate game")
    for g in games:
        if (
            not {g["home_id"], g["away_id"]} <= names
            or g["home_id"] == g["away_id"]
            or not 0 <= g["home_win_probability"] <= 1
        ):
            raise ValueError("Invalid matchup")
    validate_freshness(payload, datetime.now(timezone.utc))
    json.dumps(payload, allow_nan=False)
    return payload


def validate_freshness(payload, now):
    """Results must be from the last day. The weekly model must be from the last
    8 days before selection. After it, one model week spans every bowl, so no
    refit exists until they finish and the model need only postdate selection."""
    model = datetime.fromisoformat(payload["model_as_of"])
    results = datetime.fromisoformat(payload["results_as_of"])
    if payload["stage"] == "selected":
        oldest_model = datetime.fromisoformat(SELECTED["announced_at"])
    else:
        oldest_model = now - timedelta(days=8)
    if not oldest_model <= model <= results <= now + timedelta(
        minutes=5
    ) or results < now - timedelta(hours=24):
        raise ValueError("Stale or future-dated forecast; regenerate before publishing")


def advancing(game):
    home, away = game["home_points"], game["away_points"]
    if (home is None) != (away is None):
        raise ValueError("A playoff score needs both sides")
    if home is None:
        return game["home"] if game["home_win_probability"] >= 0.5 else game["away"]
    if not (isinstance(home, int) and isinstance(away, int)) or min(home, away) < 0:
        raise ValueError("Invalid playoff score")
    if home == away:
        raise ValueError("A completed playoff game cannot be tied")
    return game["home"] if home > away else game["away"]


def validate_path(path, bracket):
    """Replay the filled bracket: pairings follow the seeds, a completed game
    advances its real winner, and every other game advances the favorite."""
    team = {s["seed"]: s["team_id"] for s in bracket}
    seed = {t: s for s, t in team.items()}
    if [g["round"] for g in path] != [
        r for r, k in zip(ROUNDS, [4, 4, 2, 1]) for _ in range(k)
    ]:
        raise ValueError("Incomplete bracket path")
    for g in path:
        p = g["home_win_probability"]
        if (
            not 0 <= p <= 1
            or g["home_seed"] != seed.get(g["home"])
            or g["away_seed"] != seed.get(g["away"])
            or g["home_seed"] >= g["away_seed"]
            or g["winner"] != advancing(g)
        ):
            raise ValueError("Invalid bracket game")
    winners = [g["winner"] for g in path]
    expected = [{team[h], team[a]} for h, a, _ in BRACKET_PATHS]
    expected += [{team[bye], w} for (_, _, bye), w in zip(BRACKET_PATHS, winners[:4])]
    expected += [set(winners[4:6]), set(winners[6:8]), set(winners[8:10])]
    if [{g["home"], g["away"]} for g in path] != expected:
        raise ValueError("Bracket path does not follow the seeds")


def publish(path):
    payload = validate(json.loads(path.read_text()))
    if payload["status"] != "published":
        raise ValueError("Only validated publication artifacts may be served")
    from backend.db import engine

    with engine.begin() as conn:
        result = conn.execute(
            text("""
            insert into cfb.playoff_forecasts(season,payload,published_at)
            values(:season,cast(:payload as jsonb),now())
            on conflict(season) do update set payload=excluded.payload,published_at=excluded.published_at
            where (cfb.playoff_forecasts.payload->>'results_as_of')::timestamptz <= (excluded.payload->>'results_as_of')::timestamptz
              and cfb.playoff_forecasts.payload is distinct from excluded.payload
            returning season
        """),
            dict(
                season=payload["season"],
                payload=json.dumps(payload, separators=(",", ":"), allow_nan=False),
            ),
        )
        changed = result.scalar_one_or_none() is not None
    print(
        json.dumps(
            dict(
                published=changed,
                season=payload["season"],
                results_as_of=payload["results_as_of"],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    publish(parser.parse_args().path)
