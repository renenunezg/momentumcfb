"""Offline weekly CFP snapshot. Reads frozen inputs; never writes to serving systems."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from backend.etl.ingest import to_snake
from backend.features.scoring import build_weekly_scoring_games
from backend.model.forecast_calibration import (
    MODEL_VERSION as FORECAST_MODEL_VERSION,
)
from backend.model.forecast_calibration import apply_forecast_calibration
from backend.model.joint_scoring import fit_joint_scoring
from backend.model.preseason import scoring_priors_from_ratings
from backend.playoffs import selection as c
from backend.playoffs.game_model import ForecastState, probability
from backend.playoffs.rules import BRACKET_PATHS, ROUNDS
from backend.playoffs.serving_payload import compact

ROOT = Path(__file__).resolve().parent
RULES_URL = "https://collegefootballplayoff.com/sports/2024/5/29/12-team-format"
# CFBD notes on a conference title game, e.g. "SEC Championship".
TITLE_GAME = r"Championship(?: Game)?$"
FLEX_URL = "https://pac-12.com/news/2026/2/9/general-the-new-pac-12-announces-its-2026-football-schedule.aspx"


class WeeklyState(ForecastState):
    """Production weekly fit and calibration, with a fixed model information set."""

    def project(self, schedule):
        raw = pd.DataFrame(p.to_record() for p in self.fit.project(schedule))
        return apply_forecast_calibration(
            raw,
            self.known,
            self.team_games,
            self.process_prior,
            self.forecast_week,
            self.cutoff.to_pydatetime(),
        )


def read_state(archive, raw):
    def read(name):
        return pd.read_parquet(archive / f"{name}.parquet")

    expected = read("projections")
    cutoff = pd.Timestamp(expected.as_of.iloc[0])
    target = read("forecast_schedule")
    # Bowl weeks restart at 1. Replay the model week and venues as archived.
    week = int(target.model_week.unique().item())
    training = read("training_games")
    schedule = build_weekly_scoring_games(raw, read("process_training_features"))
    # Replay the archived model information set exactly; fresh scores only condition
    # the season simulation, and cannot leak into the frozen weekly strength fit.
    archived = pd.concat([training, target], ignore_index=True)
    future = schedule[~schedule.game_id.isin(archived.game_id)].copy()
    future["completed"] = False
    future["model_week"] = np.maximum(future.model_week, week)
    games = pd.concat([archived, future], ignore_index=True)
    priors = scoring_priors_from_ratings(
        read("preseason_ratings"), read("score_noise_prior"), read("srs_prior")
    )
    fit = fit_joint_scoring(games, week, cutoff.to_pydatetime(), priors=priors)
    state = WeeklyState(
        2026,
        cutoff,
        games,
        fit,
        read("process_training_features"),
        read("process_prior"),
    )
    state.forecast_week = week
    reproduced = state.project(target).set_index("game_id")
    expected = expected.set_index("game_id")
    cols = ["home_margin", "model_total", "margin_sd"]
    delta = float(
        np.max(
            abs(
                reproduced.loc[expected.index, cols].to_numpy()
                - expected[cols].to_numpy()
            )
        )
    )
    if delta > 1e-7:
        raise ValueError(f"Weekly model replay differs from archive by {delta}")
    return state, schedule, delta


def prepare_schedule(schedule, cutoff):
    m = c.m
    ids = set(map(int, m.MEM[2026]))
    schedule = schedule[
        schedule.home_team_id.isin(ids) | schedule.away_team_id.isin(ids)
    ].copy()
    # Selection Sunday precedes Army-Navy; that result must not affect selection.
    schedule = schedule[schedule.start_date.lt("2026-12-07")].copy()
    # Title games are simulated from the standings; CFBD lists a conference
    # championship as a regular game once both participants clinch.
    title_game = schedule.notes.fillna("").str.contains(TITLE_GAME)
    schedule = schedule[~title_game].copy()
    additions = []
    for g in c.e.current_games():
        if not str(g["id"]).startswith("flex-"):
            continue
        hi, ai = int(g["hid"]), int(g["aid"])
        # Once CFBD schedules the real flex games the provisional pairing is
        # obsolete, whoever the opponents turned out to be.
        scheduled = (
            schedule.home_team_id.isin([hi, ai]) | schedule.away_team_id.isin([hi, ai])
        ) & schedule.start_date.ge("2026-11-27")
        if scheduled.any():
            continue
        additions.append(
            dict(
                game_id=990000000 + len(additions),
                season=2026,
                week=13,
                model_week=13,
                season_type="regular",
                start_date=pd.Timestamp(g["date"]),
                home_team_id=hi,
                away_team_id=ai,
                home_team=m.NAMES[g["h"]],
                away_team=m.NAMES[g["a"]],
                neutral_site=False,
                completed=False,
                home_points=np.nan,
                away_points=np.nan,
                conference_game=False,
            )
        )
    if additions:
        schedule = pd.concat([schedule, pd.DataFrame(additions)], ignore_index=True)
    schedule = schedule.sort_values(["start_date", "game_id"]).reset_index(drop=True)
    if schedule.game_id.duplicated().any():
        raise ValueError("Duplicate schedule games")
    reg = []
    for r in schedule.itertuples():
        h, a = m.IX.get(str(r.home_team_id), -1), m.IX.get(str(r.away_team_id), -1)
        done = bool(r.completed) and r.start_date < cutoff
        conf = bool(r.conference_game) and h >= 0 and a >= 0
        if (
            conf
            and m.MEM[2026][str(r.home_team_id)]["conf"]
            != m.MEM[2026][str(r.away_team_id)]["conf"]
        ):
            raise ValueError(f"Conflicting conference membership: {r.game_id}")
        margin = float(r.home_points - r.away_points) if done else np.nan
        if done and (not np.isfinite(margin) or margin == 0):
            raise ValueError(f"Invalid final score: {r.game_id}")
        reg.append(
            dict(
                id=str(r.game_id),
                date=r.start_date.isoformat(),
                h=h,
                a=a,
                hid=str(r.home_team_id),
                aid=str(r.away_team_id),
                loc=0.0 if r.neutral_site else m.HFA,
                margin=margin,
                title=False,
                conference=conf,
                conf=m.MEM[2026][str(r.home_team_id)]["conf"] if conf else None,
            )
        )
    counts = {
        i: sum(i in (g["h"], g["a"]) for g in reg) for i in map(m.IX.get, m.MEM[2026])
    }
    for i, count in counts.items():
        wanted = (
            11
            if m.NAMES[i] in ["Army", "Navy"]
            else 13
            if m.NAMES[i] == "San José State"
            else 12
        )
        if count != wanted:
            raise ValueError(
                f"Incomplete/extra schedule: {m.NAMES[i]} {count} != {wanted}"
            )
    return schedule, reg, additions


def matchups(state, pairs, neutral):
    """Project each distinct pairing of team indexes once."""
    m = c.m
    catalog = state.fit.teams.set_index("team_id")
    records = []
    for j, (h, a) in enumerate(pairs):
        hid, aid = int(m.IDS[h]), int(m.IDS[a])
        records.append(
            dict(
                game_id=980000000 + j,
                season=2026,
                week=16,
                home_team_id=hid,
                away_team_id=aid,
                home_team=catalog.loc[hid, "team"],
                away_team=catalog.loc[aid, "team"],
                neutral_site=neutral,
            )
        )
    projected = state.project(pd.DataFrame(records))
    state.validate_marginal_variance(projected)
    return projected


def bracket_rounds(state, seeds, rng, draws, independent=False, results=None):
    """Play every round for each simulated field; return each team's chance to
    reach the quarterfinals, semifinals and final and to win the title.

    `results` maps each completed playoff pairing to its real winner, which
    replaces the simulated one.
    """

    def play(h, a, neutral):
        unique, inv = np.unique(np.stack([h, a], axis=1), axis=0, return_inverse=True)
        frame = matchups(state, unique, neutral).iloc[inv].reset_index(drop=True)
        margin = state.sample(frame, rng, draws, per_path=True, independent=independent)
        winner = np.where(margin > 0, h, a)
        for pair, result in (results or {}).items():
            x, y = tuple(pair)
            played = ((h == x) & (a == y)) | ((h == y) & (a == x))
            winner[played] = result["winner"]
        return winner

    r1 = np.stack(
        [play(seeds[:, h - 1], seeds[:, a - 1], False) for h, a, _ in BRACKET_PATHS],
        axis=1,
    )
    qf = np.stack(
        [
            play(seeds[:, bye - 1], r1[:, j], True)
            for j, (_, _, bye) in enumerate(BRACKET_PATHS)
        ],
        axis=1,
    )
    sf = np.stack(
        [play(qf[:, 0], qf[:, 1], True), play(qf[:, 2], qf[:, 3], True)], axis=1
    )
    winner = play(sf[:, 0], sf[:, 1], True)
    rounds = [np.concatenate([seeds[:, :4], r1], axis=1), qf, sf, winner[:, None]]
    n = len(seeds)
    round_p = [np.bincount(x.ravel(), minlength=c.m.T) / n for x in rounds]
    for arr, total in zip(round_p, [8, 4, 2, 1]):
        np.testing.assert_allclose(arr.sum(), total, atol=1e-12)
    return round_p


def favorite_path(state, field, results=None):
    """Fill out one bracket: every game with its win chance, the favorite advancing.

    `field` holds the twelve team indexes in seed order. First-round games are
    at the higher seed; every later round is neutral. The first team listed is
    the better seed, and its pregame win chance is `home_win_probability`. A
    completed game in `results` advances its real winner and carries the score.
    """
    m = c.m
    results = results or {}
    seed_of = {int(t): s + 1 for s, t in enumerate(field)}
    path = []

    def play(round_name, pairs, neutral):
        pairs = [tuple(sorted(p, key=lambda t: seed_of[t])) for p in pairs]
        projected = matchups(state, pairs, neutral)
        winners = []
        for (h, a), p in zip(pairs, probability(projected)):
            result = results.get(frozenset((h, a)))
            winner = result["winner"] if result else h if p >= 0.5 else a
            winners.append(winner)
            path.append(
                dict(
                    round=round_name,
                    home=int(m.IDS[h]),
                    away=int(m.IDS[a]),
                    home_seed=seed_of[h],
                    away_seed=seed_of[a],
                    home_win_probability=float(p),
                    winner=int(m.IDS[winner]),
                    home_points=result["points"][h] if result else None,
                    away_points=result["points"][a] if result else None,
                )
            )
        return winners

    r1 = play(
        ROUNDS[0], [(field[h - 1], field[a - 1]) for h, a, _ in BRACKET_PATHS], False
    )
    qf = play(
        ROUNDS[1],
        [(field[bye - 1], w) for (_, _, bye), w in zip(BRACKET_PATHS, r1)],
        True,
    )
    sf = play(ROUNDS[2], [(qf[0], qf[1]), (qf[2], qf[3])], True)
    play(ROUNDS[3], [tuple(sf)], True)
    if sum(g["home_points"] is not None for g in path) != len(results):
        raise ValueError("A completed playoff game does not fit the bracket")
    return path


def seeded_field(score, champs, eligible):
    qualified, rank = c.e.field(score, champs, eligible, 2026)
    order = np.argsort(np.where(qualified, rank, 10000), axis=1)[:, :12]
    assert np.all(qualified.sum(1) == 12)
    assert np.all(np.diff(np.sort(order, axis=1), axis=1) > 0)
    return qualified, order


def run_simulation(state, schedule, reg, n, seed, independent=False, random_ties=False):
    m, e = c.m, c.e
    eligible = np.array([m.IX[i] for i in m.MEM[2026]])
    rng = np.random.default_rng(seed)
    draws = state.draw_state(rng, n)
    future = np.flatnonzero([not np.isfinite(g["margin"]) for g in reg])
    margins = np.tile([g["margin"] for g in reg], (n, 1))
    # Once the regular season is final only title games and the bracket remain,
    # so there is nothing to project or check here.
    marginal_z = 0.0
    projections = pd.DataFrame()
    if future.size:
        projections = state.project(schedule.iloc[future])
        state.validate_marginal_variance(projections)
        margins[:, future] = state.sample(
            projections, rng, draws, independent=independent
        )
        p = probability(projections)
        se = np.sqrt(np.maximum(p * (1 - p), 1 / n) / n)
        marginal_z = float(np.max(abs((margins[:, future] > 0).mean(0) - p) / se))
    A, offset = m.matrix(reg)
    prior = m.prior_for(2026, e.CFG["rho"], e.CFG["ridge"])
    inverse = np.linalg.inv(A.T @ A + e.CFG["ridge"] * np.eye(m.T))
    rating = (np.clip(margins, -35, 35) - offset) @ A @ inverse + e.CFG[
        "ridge"
    ] * prior @ inverse
    feat, wins, losses = m.features(reg, margins, rating, eligible, e.CFG["sd"])
    proxy = feat[:, :, c.SELECTION["cols"]] @ c.BETA
    if random_ties:
        pairs, _, tie_counts = e.title_participants(
            2026, reg, margins, proxy, wins, random_ties=True
        )
    else:
        pairs, tie_counts = c.corrected_pairs(2026, reg, margins, proxy, wins)
    titles = c.title_projections(state, 2026)
    played = np.zeros((n, m.T), bool)
    opp = np.full((n, m.T), -1, int)
    won = np.zeros((n, m.T), int)
    loc = np.zeros((n, m.T))
    champs = np.zeros((n, m.T), bool)
    rr = np.arange(n)
    for conf, pair in pairs.items():
        h, a = pair.T
        frame = titles.loc[list(zip(h, a))].reset_index(drop=True)
        margin = state.sample(frame, rng, draws, per_path=True, independent=independent)
        champion = np.where(margin > 0, h, a)
        champs[rr, champion] = True
        played[rr, h] = played[rr, a] = True
        opp[rr, h], opp[rr, a] = a, h
        won[rr, champion] = 1
        field = np.where(frame.neutral_site, 0.0, m.HFA)
        loc[rr, h], loc[rr, a] = field, -field
    feat, final_wins, final_losses = m.features(
        reg, margins, rating, eligible, e.CFG["sd"], (played, opp, won, loc)
    )
    noise = rng.gumbel(size=(n, m.T))
    score = c.RECORD_BETA * feat[:, :, 0] + noise
    q, seeds = seeded_field(score, champs, eligible)
    alt, _ = seeded_field(
        feat[:, :, c.SELECTION["cols"]] @ c.BETA + noise, champs, eligible
    )
    counts = np.zeros((m.T, 12), int)
    for slot in range(12):
        counts[:, slot] = np.bincount(seeds[:, slot], minlength=m.T)
    # Choose one legal realization with high support at every seed. Never assemble
    # mutually incompatible conference winners from independent marginal modes.
    support = np.log(np.maximum(counts / n, 1 / n))
    field_p = np.clip(q.mean(0), 1 / n, 1 - 1 / n)
    field_support = q @ np.log(field_p / (1 - field_p))
    candidates = np.flatnonzero(
        np.isclose(field_support, field_support.max(), rtol=0, atol=1e-10)
    )
    seed_support = support[seeds, np.arange(12)].sum(1)
    representative = int(candidates[np.argmax(seed_support[candidates])])
    round_p = bracket_rounds(state, seeds, rng, draws, independent)
    p = q.mean(0)
    bye = counts[:, :4].sum(1) / n
    for earlier, later in zip([p, *round_p[:-1]], round_p):
        assert np.all(later <= earlier + 1e-12)
    np.testing.assert_allclose(p.sum(), 12, atol=1e-12)
    np.testing.assert_allclose(bye.sum(), 4, atol=1e-12)
    return dict(
        eligible=eligible,
        probability=p,
        bye=bye,
        rounds=round_p,
        alt=alt.mean(0),
        seed_probability=counts / n,
        title=champs.mean(0),
        title_game=played.mean(0),
        expected_wins=final_wins.mean(0),
        expected_losses=final_losses.mean(0),
        representative=seeds[representative],
        representative_champs=champs[representative],
        half_difference=float(np.max(abs(q[: n // 2].mean(0) - q[n // 2 :].mean(0)))),
        marginal_z=marginal_z,
        tie_counts=tie_counts,
        projections=projections,
        future=future,
        margins=margins,
        title_won=np.zeros(m.T, int),
        title_lost=np.zeros(m.T, int),
        results={},
    )


SELECTED = json.loads((ROOT / "selected_2026.json").read_text())
P4 = ["1", "4", "5", "8"]


def selection_announced(cutoff):
    return cutoff >= pd.Timestamp(SELECTED["announced_at"])


def title_results(schedule, cutoff):
    """Each conference's final title game as (winner, loser) team indexes."""
    m = c.m
    fbs = m.MEM[2026]
    title_game = schedule.notes.fillna("").str.contains(TITLE_GAME)
    # Lower-division title and playoff games share the naming.
    title_game &= schedule.home_team_id.astype(str).isin(fbs) | (
        schedule.away_team_id.astype(str).isin(fbs)
    )
    results = {}
    for r in schedule[title_game].itertuples():
        h, a = str(r.home_team_id), str(r.away_team_id)
        conf = fbs.get(h, {}).get("conf")
        if conf is None or conf != fbs.get(a, {}).get("conf"):
            raise ValueError(f"Title game outside one conference: {r.game_id}")
        if conf in results:
            raise ValueError(f"Two title games for conference {conf}")
        margin = float(r.home_points - r.away_points)
        if not (r.completed and r.start_date < cutoff) or not margin:
            raise ValueError(f"Title game not final: {r.game_id}")
        winner, loser = (h, a) if margin > 0 else (a, h)
        results[conf] = (m.IX[winner], m.IX[loser])
    missing = set(c.e.LEAGUES) - set(results)
    if missing:
        raise ValueError(f"No final title game for conferences {sorted(missing)}")
    return results


def playoff_results(postseason, field, cutoff):
    """Completed games between two playoff teams: the winner and both scores."""
    m = c.m
    ids = {str(m.IDS[t]): int(t) for t in field}
    results = {}
    for g in postseason:
        h, a = ids.get(str(g["homeId"])), ids.get(str(g["awayId"]))
        if h is None or a is None:
            continue
        if not g["completed"] or pd.Timestamp(g["startDate"]) >= cutoff:
            continue
        points = {h: int(g["homePoints"]), a: int(g["awayPoints"])}
        if points[h] == points[a] or frozenset((h, a)) in results:
            raise ValueError(f"Invalid playoff result: {g['id']}")
        results[frozenset((h, a))] = dict(
            winner=h if points[h] > points[a] else a, points=points
        )
    return results


def selected_field(titles):
    """The announced seeds as team indexes, checked against the access rules."""
    m = c.m
    field = [m.IX[str(team)] for team in SELECTED["seeds"]]
    eligible = {m.IX[i] for i in m.MEM[2026]}
    if len(set(field)) != 12 or not set(field) <= eligible:
        raise ValueError("The announced field must be twelve distinct FBS teams")
    champions = {conf: winner for conf, (winner, _) in titles.items()}
    if any(champions[conf] not in field for conf in P4):
        raise ValueError("A Power 4 champion is missing from the announced field")
    if not any(t in field for conf, t in champions.items() if conf not in P4):
        raise ValueError("No Group of 6 champion in the announced field")
    return np.array(field)


def run_selected(state, reg, titles, postseason, cutoff, n, seed, independent=False):
    """Play the announced bracket from the frozen weekly fit; the field is known
    and completed playoff games keep their real winners."""
    m = c.m
    if not all(np.isfinite(g["margin"]) for g in reg):
        raise ValueError("A regular-season game is unplayed after selection")
    field = selected_field(titles)
    results = playoff_results(postseason, field, cutoff)
    eligible = np.array([m.IX[i] for i in m.MEM[2026]])
    rng = np.random.default_rng(seed)
    draws = state.draw_state(rng, n)
    round_p = bracket_rounds(
        state, np.tile(field, (n, 1)), rng, draws, independent, results
    )
    playoff = np.zeros(m.T)
    playoff[field] = 1.0
    bye = np.zeros(m.T)
    bye[field[:4]] = 1.0
    seed_probability = np.zeros((m.T, 12))
    seed_probability[field, np.arange(12)] = 1.0
    title_won = np.zeros(m.T, int)
    title_lost = np.zeros(m.T, int)
    for winner, loser in titles.values():
        title_won[winner] += 1
        title_lost[loser] += 1
    wins = np.zeros(m.T)
    losses = np.zeros(m.T)
    for g in reg:
        for i, won in [(g["h"], g["margin"] > 0), (g["a"], g["margin"] < 0)]:
            if i >= 0:
                wins[i] += won
                losses[i] += not won
    return dict(
        eligible=eligible,
        probability=playoff,
        bye=bye,
        rounds=round_p,
        alt=playoff,
        seed_probability=seed_probability,
        title=title_won.astype(float),
        title_game=(title_won + title_lost).astype(float),
        expected_wins=wins + title_won,
        expected_losses=losses + title_lost,
        representative=field,
        representative_champs=title_won.astype(bool),
        half_difference=0.0,
        marginal_z=0.0,
        tie_counts={},
        projections=pd.DataFrame(),
        future=np.array([], int),
        margins=None,
        title_won=title_won,
        title_lost=title_lost,
        results=results,
    )


def build(args):
    started = time.monotonic()
    inputs, output = args.inputs.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw = to_snake(pd.DataFrame(json.loads((inputs / "games.json").read_text())))
    retrieved = json.loads((inputs / "retrieved.json").read_text())
    cutoff = pd.Timestamp(retrieved["retrieved_at"])
    state, schedule, replay_delta = read_state(args.archive, raw)
    selected = selection_announced(cutoff)
    titles = title_results(schedule, cutoff) if selected else None
    schedule, reg, additions = prepare_schedule(schedule, cutoff)
    print(
        "Frozen weekly fit reproduced; simulating",
        args.n,
        "announced brackets;" if selected else "seasons;",
        len(reg),
        "games",
        flush=True,
    )
    if selected:
        # Only the bracket is left, so qualification has no sensitivity to report.
        postseason = json.loads((inputs / "postseason.json").read_text())
        sim = sensitivity = run_selected(
            state, reg, titles, postseason, cutoff, args.n, args.seed
        )
    else:
        sim = run_simulation(state, schedule, reg, args.n, args.seed)
        print(
            "Primary simulation complete; running dependence/tiebreak sensitivity",
            flush=True,
        )
        sensitivity = run_simulation(
            state,
            schedule,
            reg,
            args.sensitivity_n,
            args.seed + 1,
            independent=True,
            random_ties=True,
        )
    rankings = json.loads((inputs / "rankings.json").read_text())
    ap_week = max(
        w["week"] for w in rankings if any(p["poll"] == "AP Top 25" for p in w["polls"])
    )
    ap = {
        r["teamId"]: r["rank"]
        for w in rankings
        if w["week"] == ap_week
        for poll in w["polls"]
        if poll["poll"] == "AP Top 25"
        for r in poll["ranks"]
    }
    m = c.m
    teams = []
    for i in sim["eligible"]:
        known = [g for g in reg if i in (g["h"], g["a"]) and np.isfinite(g["margin"])]
        w = sum((g["margin"] > 0) == (g["h"] == i) for g in known)
        conf_games = [g for g in known if g["conference"]]
        cw = sum((g["margin"] > 0) == (g["h"] == i) for g in conf_games)
        p = float(sim["probability"][i])
        conf = m.MEM[2026][m.IDS[i]]["conf"]
        remaining = []
        for j, g in enumerate(reg):
            if i not in (g["h"], g["a"]) or np.isfinite(g["margin"]):
                continue
            home = bool(g["h"] == i)
            row = sim["projections"].iloc[list(sim["future"]).index(j)]
            winp = float(probability(pd.DataFrame([row]))[0])
            remaining.append(
                dict(
                    game_id=int(g["id"]),
                    opponent_id=int(g["aid"] if home else g["hid"]),
                    opponent=schedule.iloc[j].away_team
                    if home
                    else schedule.iloc[j].home_team,
                    home=home,
                    neutral=bool(schedule.iloc[j].neutral_site),
                    date=g["date"],
                    win_probability=winp if home else 1 - winp,
                    provisional=str(g["id"]).startswith("990"),
                )
            )
        teams.append(
            dict(
                id=int(m.IDS[i]),
                team=m.NAMES[i],
                conference=c.e.LEAGUES.get(conf, "Independent"),
                ap_rank=ap.get(int(m.IDS[i])),
                wins=int(w + sim["title_won"][i]),
                losses=len(known) - int(w) + int(sim["title_lost"][i]),
                conference_wins=int(cw),
                conference_losses=len(conf_games) - int(cw),
                playoff=p,
                bye=float(sim["bye"][i]),
                quarterfinal=float(sim["rounds"][0][i]),
                semifinal=float(sim["rounds"][1][i]),
                final=float(sim["rounds"][2][i]),
                champion=float(sim["rounds"][3][i]),
                conference_champion=float(sim["title"][i]),
                conference_title_game=float(sim["title_game"][i]),
                expected_wins=float(sim["expected_wins"][i]),
                expected_losses=float(sim["expected_losses"][i]),
                selection_sensitivity=float(sim["alt"][i]),
                dependence_tiebreak_sensitivity=float(sensitivity["probability"][i]),
                mc_95_half_width=1.96 * np.sqrt(p * (1 - p) / args.n),
                seed_probabilities=sim["seed_probability"][i].tolist(),
                remaining=remaining,
            )
        )
    teams.sort(key=lambda t: -t["playoff"])
    bracket = [
        dict(
            seed=j + 1,
            team_id=int(m.IDS[i]),
            conference_champion=bool(sim["representative_champs"][i]),
        )
        for j, i in enumerate(sim["representative"])
    ]
    if selected:
        method = "The field and seeds announced by the CFP selection committee."
        limitations = [
            "The selection committee announced this field and its seeds on December 6, 2026.",
            "The filled bracket advances the model favorite in every game; round odds simulate every outcome.",
            "Weekly team strength is frozen, and simulated rounds share its uncertainty.",
            "First-round games are at the higher seed; every later round is neutral.",
            "Completed playoff games keep their real winners; the rest are simulated from the frozen weekly model.",
            "Sampling precision is not a confidence interval for real-world model accuracy.",
        ]
    else:
        method = "One legal simulated field maximizing aggregate qualification support, then seed support."
        limitations = [
            "Experimental CFP selection; historical validation covers only two 12-team seasons.",
            "AP ranks are display context, not an extra fitted selection weight.",
            "Weekly team strength is frozen; completed results update the playoff path.",
            "Conference computer-ranking tiebreaks use a resume proxy.",
            f"{len(additions)} Pac-12 flex games are provisional; flex games do not count in conference standings."
            if additions
            else "Pac-12 flex games do not count in conference standings.",
            "Army-Navy is after selection and is excluded from qualification resumes.",
            "Reproduces the archived weekly model; published game forecasts remain unchanged.",
            "Sampling precision is not a confidence interval for real-world model accuracy.",
        ]
    payload = dict(
        schema_version=1,
        season=2026,
        status="published",
        stage="selected" if selected else "projected",
        model=FORECAST_MODEL_VERSION,
        model_as_of=state.cutoff.isoformat(),
        results_as_of=cutoff.isoformat(),
        ap_week=ap_week,
        draws=args.n,
        selector="committee" if selected else "fitted_schedule_adjusted_record",
        teams=teams,
        bracket=bracket,
        path=favorite_path(state, sim["representative"], sim["results"]),
        rules_url=SELECTED["source"] if selected else RULES_URL,
        bracket_method=method,
        limitations=limitations,
    )
    audit_body = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (output / "forecast-audit.json").write_text(audit_body)
    body = json.dumps(compact(payload), separators=(",", ":"), allow_nan=False)
    (output / "forecast.json").write_text(body)
    sim["projections"].to_parquet(
        output / "remaining-game-forecasts.parquet", index=False
    )
    import gzip

    size = len(body.encode())
    checks = dict(
        weekly_replay_max_absolute_error=replay_delta,
        teams=len(teams),
        schedule_games=len(reg),
        completed_games=sum(np.isfinite(g["margin"]) for g in reg),
        future_games=len(sim["future"]),
        provisional_flex_games=len(additions),
        draws=args.n,
        probability_mass=sum(t["playoff"] for t in teams),
        bye_mass=sum(t["bye"] for t in teams),
        quarterfinal_mass=sum(t["quarterfinal"] for t in teams),
        semifinal_mass=sum(t["semifinal"] for t in teams),
        final_mass=sum(t["final"] for t in teams),
        champion_mass=sum(t["champion"] for t in teams),
        max_game_probability_monte_carlo_z=sim["marginal_z"],
        max_split_half_difference_pp=100 * sim["half_difference"],
        max_selection_sensitivity_pp=100
        * max(abs(t["playoff"] - t["selection_sensitivity"]) for t in teams),
        max_dependence_tiebreak_sensitivity_pp=100
        * max(abs(t["playoff"] - t["dependence_tiebreak_sensitivity"]) for t in teams),
        audit_payload_bytes=len(audit_body.encode()),
        payload_bytes=size,
        gzip_bytes=len(gzip.compress(body.encode())),
        twenty_week_raw_payload_bytes=size * 20,
        elapsed_seconds=time.monotonic() - started,
        conference_tiebreak_counts=sim["tie_counts"],
    )
    assert sim["marginal_z"] < 6
    (output / "validation.json").write_text(json.dumps(checks, indent=2, default=int))
    files = [
        *inputs.glob("*.json"),
        *args.archive.glob("*.parquet"),
        Path(__file__),
        ROOT / "selection.py",
        ROOT / "game_model.py",
        ROOT / "season_2026.json",
        ROOT / "selected_2026.json",
        ROOT / "resume.py",
        ROOT / "rules.py",
        *Path("backend/model").glob("*.py"),
    ]
    manifest = {
        str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        json.dumps(
            {
                k: v
                for k, v in checks.items()
                if k not in ["historical_assessment", "conference_tiebreak_counts"]
            },
            indent=2,
            default=int,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("output/cfb_playoff_preview")
    )
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--sensitivity-n", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261018)
    args = parser.parse_args()
    if args.n < 1000 or args.sensitivity_n < 1000:
        parser.error("Use at least 1,000 draws per simulation")
    build(args)


if __name__ == "__main__":
    main()
