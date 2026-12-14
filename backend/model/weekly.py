import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from backend.etl import store
from backend.features.scoring import (
    SCORING_COLUMNS,
    build_weekly_scoring_games,
    load_scoring_team_games,
)
from backend.features.weather import weather_context
from backend.model.availability import (
    apply_qb_availability,
    pregame_qb_outs,
    starter_spread_values,
)
from backend.model.forecast_calibration import apply_forecast_calibration
from backend.model.joint_scoring import fit_joint_scoring
from backend.model.market_blend import (
    add_market_informed_margins,
    blend_ratings_with_market_history,
)
from backend.model.market_history import (
    MARKET_TOTAL_PRIOR_COLUMN,
    fit_market_history,
    fit_market_total_history,
    history_weight,
    load_market_prior,
    total_history_weight,
)
from backend.model.preseason import (
    MISSING_INPUT_COLUMNS,
    load_preseason_ratings,
    load_score_noise_prior,
    load_srs_prior,
    scoring_priors_from_ratings,
)
from backend.model.process import load_process_prior
from backend.model.unit_ratings import fit_unit_ratings
from backend.odds.markets import compare_priced_offers, flatten_odds_api_offers

log = logging.getLogger(__name__)

MAX_MISSING_INPUT_COUNT = len(MISSING_INPUT_COLUMNS)


class WeeklyForecastNotReady(RuntimeError):
    """The scheduled weekly run is early or its source data is incomplete."""


@dataclass(frozen=True, slots=True)
class WeeklyForecastResult:
    week: int
    ratings: pd.DataFrame
    unit_ratings: pd.DataFrame
    projections: pd.DataFrame
    market_offers: pd.DataFrame
    market_comparisons: pd.DataFrame
    log_directory: Path


def load_weekly_games(season: int) -> pd.DataFrame:
    """Load the current schedule plus completed-game scoring features."""
    raw_games = store.read_games(season)
    try:
        team_games = load_scoring_team_games(season)
    except FileNotFoundError:
        team_games = pd.DataFrame(
            columns=[
                "game_id",
                "team",
                "offense_possessions",
                "offense_competitive_possessions",
                "offense_epa_total",
                "game_possessions",
            ]
        )
    return build_weekly_scoring_games(raw_games, team_games)


def resolve_forecast_week(
    games: pd.DataFrame,
    requested_week: int | None,
    as_of: datetime,
) -> int:
    """Resolve the first entirely unstarted period after completed play."""
    if requested_week is not None:
        if requested_week < 1:
            raise ValueError("forecast week must be positive")
        return requested_week
    completed = games[games["completed"].fillna(False).astype(bool)]
    if completed.empty:
        raise WeeklyForecastNotReady(
            "no completed D1 games are available; use the preseason forecast "
            "until Week 0 is final"
        )

    periods = (
        games.groupby("model_week", as_index=False)
        .agg(first_kickoff=("start_date", "min"))
        .sort_values("first_kickoff", kind="stable")
    )
    completed_mask = games["completed"].fillna(False).astype(bool)
    for period in periods.itertuples():
        group = games[games["model_week"].eq(period.model_week)]
        group_completed = completed_mask.loc[group.index]
        if group_completed.all():
            continue
        started = group["start_date"].le(as_of) | group_completed
        if started.any():
            remaining = int((~group_completed).sum())
            raise WeeklyForecastNotReady(
                f"model Week {int(period.model_week)} has started but "
                f"{remaining} D1 games are not complete"
            )
        return int(period.model_week)
    raise WeeklyForecastNotReady("the schedule has no future D1 forecast period")


def resolve_ready_forecast_week(
    season: int,
    requested_week: int | None = None,
    as_of: datetime | None = None,
) -> int:
    """Resolve a scheduled run without fitting or consuming an odds request."""
    resolved_at = as_of or datetime.now(timezone.utc)
    if resolved_at.tzinfo is None or resolved_at.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    resolved_at = resolved_at.astimezone(timezone.utc)
    games = load_weekly_games(season)
    forecast_week = resolve_forecast_week(games, requested_week, resolved_at)
    _validate_weekly_inputs(
        games, forecast_week, resolved_at, allow_started=requested_week is not None
    )
    return forecast_week


def _validate_weekly_inputs(
    games: pd.DataFrame,
    forecast_week: int,
    as_of: datetime,
    allow_started: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    completed = games["completed"].fillna(False).astype(bool)
    prior = games[games["model_week"].lt(forecast_week)]
    incomplete_prior = prior[~prior["completed"].fillna(False).astype(bool)]
    if not incomplete_prior.empty:
        descriptions = ", ".join(
            f"{row.away_team} at {row.home_team} ({int(row.game_id)})"
            for row in incomplete_prior.head(8).itertuples()
        )
        raise WeeklyForecastNotReady(
            f"{len(incomplete_prior)} earlier D1 games are not complete: {descriptions}"
        )

    prior_completed = games[games["model_week"].lt(forecast_week) & completed]
    missing_features = prior_completed[
        prior_completed[SCORING_COLUMNS].isna().any(axis=1)
    ]
    fbs_involved = missing_features[
        missing_features["home_classification"].str.lower().eq("fbs")
        | missing_features["away_classification"].str.lower().eq("fbs")
    ]
    if not fbs_involved.empty:
        descriptions = ", ".join(
            f"{row.away_team} at {row.home_team} ({int(row.game_id)})"
            for row in fbs_involved.head(8).itertuples()
        )
        raise WeeklyForecastNotReady(
            f"{len(fbs_involved)} completed FBS-involved games lack scoring "
            f"features: "
            f"{descriptions}"
        )
    missing_features = missing_features[
        [
            "game_id",
            "season",
            "week",
            "model_week",
            "start_date",
            "away_team",
            "away_classification",
            "home_team",
            "home_classification",
        ]
    ].copy()

    target = games[games["model_week"].eq(forecast_week)].copy()
    if target.empty:
        raise WeeklyForecastNotReady(
            f"no unplayed future D1 games are scheduled for model Week {forecast_week}"
        )
    started = target["completed"].fillna(False).astype(bool) | target["start_date"].le(
        as_of
    )
    if started.any() and not (allow_started and not started.all()):
        descriptions = ", ".join(
            f"{row.away_team} at {row.home_team} ({int(row.game_id)})"
            for row in target[started].head(8).itertuples()
        )
        raise WeeklyForecastNotReady(
            f"model Week {forecast_week} has already started: {descriptions}"
        )
    # An explicitly requested week under way is reforecast for its unstarted
    # games only; started games keep the forecast they kicked off with.
    target = target[~started].copy()
    return target, missing_features


def _team_context(games: pd.DataFrame, preseason_ratings: pd.DataFrame) -> pd.DataFrame:
    home = games[
        [
            "home_team_id",
            "home_team",
            "home_conference",
            "home_classification",
        ]
    ].rename(
        columns={
            "home_team_id": "team_id",
            "home_team": "team",
            "home_conference": "schedule_conference",
            "home_classification": "schedule_classification",
        }
    )
    away = games[
        [
            "away_team_id",
            "away_team",
            "away_conference",
            "away_classification",
        ]
    ].rename(
        columns={
            "away_team_id": "team_id",
            "away_team": "team",
            "away_conference": "schedule_conference",
            "away_classification": "schedule_classification",
        }
    )
    schedule = pd.concat([home, away], ignore_index=True).drop_duplicates(
        "team_id", keep="last"
    )
    prior_columns = [
        "team_id",
        "conference",
        "classification",
        "missing_input_count",
    ]
    prior = preseason_ratings.reindex(columns=prior_columns).drop_duplicates(
        "team_id", keep="last"
    )
    context = schedule.merge(prior, on="team_id", how="left", validate="one_to_one")
    context["conference"] = context["schedule_conference"].fillna(context["conference"])
    context["classification"] = context["schedule_classification"].fillna(
        context["classification"]
    )
    context["classification"] = context["classification"].str.lower()
    context["missing_input_count"] = (
        pd.to_numeric(context["missing_input_count"], errors="coerce")
        .fillna(MAX_MISSING_INPUT_COUNT)
        .astype(int)
    )
    return context


def _decorate_outputs(
    ratings: pd.DataFrame,
    projections: pd.DataFrame,
    target: pd.DataFrame,
    context: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_team = context.set_index("team_id")
    ratings["conference"] = ratings["team_id"].map(by_team["conference"])
    ratings["classification"] = ratings["team_id"].map(by_team["classification"])
    ratings["missing_input_count"] = ratings["team_id"].map(
        by_team["missing_input_count"]
    )

    by_game = target.set_index("game_id")
    # The provider restarts week numbering for bowls. Publish the same
    # chronological week as the ratings, retaining source weeks on the schedule.
    projections["week"] = projections["game_id"].map(by_game["model_week"])
    projections["start_date"] = projections["game_id"].map(by_game["start_date"])
    projections["home_classification"] = projections["game_id"].map(
        by_game["home_classification"]
    )
    projections["away_classification"] = projections["game_id"].map(
        by_game["away_classification"]
    )
    projections["home_missing_input_count"] = projections["home_team_id"].map(
        by_team["missing_input_count"]
    )
    projections["away_missing_input_count"] = projections["away_team_id"].map(
        by_team["missing_input_count"]
    )
    return ratings, projections


def odds_frames(odds_client, target: pd.DataFrame):
    if odds_client is None:
        events = pd.DataFrame()
        offers, matches = flatten_odds_api_offers(events, target)
        return events, offers, matches, None

    starts = pd.to_datetime(target["start_date"], utc=True)
    snapshot = odds_client.get_ncaaf_odds(
        (starts.min() - timedelta(hours=2)).to_pydatetime(),
        (starts.max() + timedelta(hours=2)).to_pydatetime(),
    )
    events = pd.DataFrame(snapshot.events)
    events["source_fetched_at"] = snapshot.fetched_at.isoformat()
    events["execution_eligibility_verified"] = bool(snapshot.configured_bookmakers)
    offers, matches = flatten_odds_api_offers(events, target)
    return events, offers, matches, snapshot


def run_weekly_forecast(
    season: int,
    week: int | None = None,
    odds_client=None,
    require_market: bool = False,
    as_of: datetime | None = None,
    qb_availability: pd.DataFrame | None = None,
    qb_spread_values: pd.DataFrame | None = None,
) -> WeeklyForecastResult:
    """Fit and persist one leakage-safe in-season weekly forecast.

    ``qb_availability`` carries explicit pregame quarterback reports; only
    rows reported before ``as_of`` for the forecast week adjust projections.
    ``qb_spread_values`` are the published quarterback PSR rows that size each
    ruled-out starter's adjustment (``backend.model.availability``).
    """
    created_at = as_of or datetime.now(timezone.utc)
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    created_at = created_at.astimezone(timezone.utc)

    from backend.runtime_revision import forecast_revision_receipt

    revision_receipt = forecast_revision_receipt(season)
    games = load_weekly_games(season)
    forecast_week = resolve_forecast_week(games, week, created_at)
    target, excluded_training_games = _validate_weekly_inputs(
        games, forecast_week, created_at, allow_started=week is not None
    )

    preseason_ratings, prior_source = load_preseason_ratings(season)
    score_noise_prior = load_score_noise_prior(season)
    srs_prior = load_srs_prior(season)
    priors = scoring_priors_from_ratings(
        preseason_ratings, score_noise_prior, srs_prior
    )
    fitted = fit_joint_scoring(
        games,
        forecast_week,
        created_at,
        priors=priors,
    )
    ratings = pd.DataFrame(rating.to_record() for rating in fitted.blended_ratings())
    projections = pd.DataFrame(
        projection.to_record() for projection in fitted.project(target)
    )
    if len(projections) != len(target):
        raise ValueError(
            f"projected {len(projections)} of {len(target)} eligible games"
        )
    context = _team_context(games, preseason_ratings)
    ratings, projections = _decorate_outputs(ratings, projections, target, context)
    process_prior = load_process_prior(season)
    process_team_games = store.read_processed("team_games", f"{season}.parquet")
    projections = apply_forecast_calibration(
        projections,
        games,
        process_team_games,
        process_prior,
        forecast_week,
        created_at,
    )
    qb_outs = pregame_qb_outs(qb_availability, season, forecast_week, created_at)
    starter_psr = starter_spread_values(
        qb_availability, qb_spread_values, season, forecast_week, created_at
    )
    for team in sorted(qb_outs):
        log.info(
            "quarterback out %s: starter PSR %s",
            team,
            f"{starter_psr[team]:.2f}" if team in starter_psr else "unpriced",
        )
    projections = apply_qb_availability(
        projections,
        qb_outs,
        set(target.loc[target["season_type"].eq("postseason"), "game_id"]),
        starter_psr,
    )

    unit_games = store.read_processed("unit_games", f"{season}.parquet")
    units = fit_unit_ratings(
        unit_games,
        games,
        forecast_week,
        created_at,
    )
    unit_ratings = pd.DataFrame(units.to_records())
    unit_ratings["source_season"] = season
    unit_ratings["unit_history_missing"] = False

    odds_events, offers, matches, snapshot = odds_frames(odds_client, target)
    priced_spreads = offers[offers["market"].eq("spreads") & offers["point"].notna()]
    if require_market and priced_spreads.empty:
        raise ValueError(
            "the Odds API returned no priced spread matched to the forecast week"
        )
    market_prior = load_market_prior(season)
    if MARKET_TOTAL_PRIOR_COLUMN not in market_prior:
        log.warning(
            "%s market_prior predates the market-history total; rebuild it with "
            "`python -m backend market-prior --season %s` so totals carry a prior",
            season,
            season,
        )
    season_lines = store.read_lines(season)
    market_fit = fit_market_history(
        games,
        season_lines,
        forecast_week,
        pd.Timestamp(created_at),
        market_prior,
    )
    market_projections = (
        market_fit.project(target) if market_fit is not None else pd.DataFrame()
    )
    total_fit = fit_market_total_history(
        games,
        season_lines,
        forecast_week,
        pd.Timestamp(created_at),
        market_prior,
    )
    total_projections = (
        total_fit.project(target) if total_fit is not None else pd.DataFrame()
    )
    projections = add_market_informed_margins(
        projections,
        offers,
        history=market_projections.get("market_history_home_margin"),
        history_weight=history_weight(forecast_week),
        total_history=total_projections.get("market_history_total"),
        total_history_weight=total_history_weight(forecast_week),
    )
    comparisons = compare_priced_offers(projections, offers)

    from backend.diagnostics import disagreement_audit

    prior_audit = ratings[["team_id", "team", "power_rating"]].merge(
        preseason_ratings[
            ["team_id", "power_rating", "power_rating_sd", "missing_input_count"]
        ],
        on="team_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_preseason"),
    )
    prior_audit["power_change_from_preseason"] = (
        prior_audit.power_rating - prior_audit.power_rating_preseason
    )
    prior_audit["supplied_prior_sd"] = prior_audit.team_id.isin(priors.strength_sds)
    for index, label in enumerate(("offense", "defense")):
        prior_audit[f"{label}_prior_sd_ppp"] = prior_audit.team_id.map(
            lambda team_id: priors.strength_sds.get(
                team_id, (fitted.config.strength_prior_sd_ppp,) * 2
            )[index]
        )

    coverage = target[
        [
            "game_id",
            "season",
            "week",
            "model_week",
            "start_date",
            "away_team",
            "home_team",
        ]
    ].copy()
    matched_ids = set(pd.to_numeric(offers["game_id"], errors="coerce").dropna())
    coverage["odds_market_matched"] = coverage["game_id"].isin(matched_ids)
    coverage["missing_market"] = ~coverage["odds_market_matched"]
    manifest = pd.DataFrame(
        [
            {
                "season": season,
                "week": forecast_week,
                "forecast_created_at": created_at.isoformat(),
                "preseason_prior_source": prior_source,
                "completed_prior_games": int(
                    (
                        games["model_week"].lt(forecast_week)
                        & games["completed"].fillna(False).astype(bool)
                    ).sum()
                ),
                "model_training_games": int(
                    (
                        games["model_week"].lt(forecast_week)
                        & games["completed"].fillna(False).astype(bool)
                        & ~games[SCORING_COLUMNS].isna().any(axis=1)
                    ).sum()
                ),
                "week_zero_training_games": int(
                    (
                        games["model_week"].eq(0)
                        & games["completed"].fillna(False).astype(bool)
                        & ~games[SCORING_COLUMNS].isna().any(axis=1)
                    ).sum()
                ),
                "excluded_fcs_training_games": len(excluded_training_games),
                "srs_prior_season": int(srs_prior["season"].iloc[0]),
                "srs_prior_teams_bridged": len(priors.srs_prior_means or {}),
                "projection_games": len(projections),
                "qb_availability_teams": ",".join(sorted(qb_outs)),
                "odds_events": len(odds_events),
                "matched_odds_events": int(
                    matches["matched"].sum() if "matched" in matches else 0
                ),
                "priced_spread_games": int(priced_spreads["game_id"].nunique()),
                "requests_remaining": (
                    snapshot.requests_remaining if snapshot is not None else None
                ),
                "requests_used": (
                    snapshot.requests_used if snapshot is not None else None
                ),
                "request_cost": (
                    snapshot.request_cost if snapshot is not None else None
                ),
            }
        ]
    )
    try:
        weather = weather_context(target, created_at)
    except (ValueError, KeyError, OSError) as exc:
        # Optional research context cannot suppress a valid pure forecast.
        # Preserve the error with the run instead of claiming weather coverage.
        weather = target[["game_id", "start_date"]].copy()
        weather["weather_missing"] = True
        weather["weather_error"] = str(exc)
    # The fitted ratings above stay market-free for the audit and next
    # season's priors; the published ones add the market-history pull.
    published_ratings = blend_ratings_with_market_history(
        ratings,
        market_fit.ratings() if market_fit is not None else None,
        history_weight(forecast_week),
    )
    log_directory = store.write_forecast_outputs(
        "weekly",
        season,
        forecast_week,
        created_at,
        {
            "data_revision": revision_receipt,
            "weather_context": weather,
            "ratings": published_ratings,
            "score_noise_prior": score_noise_prior,
            "srs_prior": srs_prior,
            "market_prior": market_prior,
            "market_ratings": (
                market_fit.ratings() if market_fit is not None else pd.DataFrame()
            ),
            "market_line_forecasts": market_projections.reset_index(names="game_id"),
            "market_total_ratings": (
                total_fit.ratings() if total_fit is not None else pd.DataFrame()
            ),
            "market_total_forecasts": total_projections.reset_index(names="game_id"),
            "process_prior": process_prior,
            "process_training_features": process_team_games[
                process_team_games["game_id"].isin(
                    games.loc[
                        games["model_week"].lt(forecast_week)
                        & games["completed"].fillna(False)
                        & games["start_date"].lt(created_at - timedelta(hours=8)),
                        "game_id",
                    ]
                )
            ],
            "unit_ratings": unit_ratings,
            "projections": projections,
            "schedule_coverage": coverage,
            "excluded_training_games": excluded_training_games,
            "market_offers": offers,
            "market_comparisons": comparisons,
            "odds_match_coverage": matches,
            "odds_api_events": odds_events,
            "source_manifest": manifest,
            # Keep the actual prior SDs and chronological fit inputs so a
            # future audit can reproduce supplied-prior effects and pace.
            "preseason_ratings": preseason_ratings,
            "training_games": games[
                games["model_week"].lt(forecast_week) & games["completed"].fillna(False)
            ],
            "forecast_schedule": target,
            "team_prior_audit": prior_audit,
            "market_disagreements": disagreement_audit(
                projections,
                availability=qb_availability,
            ),
        },
    )
    return WeeklyForecastResult(
        week=forecast_week,
        ratings=published_ratings,
        unit_ratings=unit_ratings,
        projections=projections,
        market_offers=offers,
        market_comparisons=comparisons,
        log_directory=log_directory,
    )
