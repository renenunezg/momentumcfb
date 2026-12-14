begin;

-- The first bowl forecasts used source week 1. The current decisions carry
-- the corrected model week, but each original pick must stay frozen.
-- At kickoff keep the same week for that game and serve every other field
-- from the ledger. A moved kickoff cannot relabel an original decision.
create or replace view cfb.current_recommendations with (security_invoker = true) as
    select d.game_id, d.market, d.season, d.week, d.start_date, d.home_team,
           d.away_team, d.model_version, d.forecast_as_of,
           d.home_missing_input_count, d.away_missing_input_count, d.policy_version,
           d.decision_at, d.published_at, d.status, d.reason, d.selection, d.side,
           d.point, d.price, d.provider, d.provider_key, d.market_fetched_at,
           d.odds_api_event_id, d.provider_start_date, d.provider_last_update,
           d.match_score, d.win_probability, d.push_probability, d.probability_edge,
           d.expected_value_per_unit, d.stake_units, d.model_home_margin,
           d.model_total, d.margin_sd, d.total_sd, d.degrees_of_freedom, d.outcome,
           d.home_points, d.away_points, d.profit_units, d.graded_at,
           d.market_total, d.edge_points, d.settlement_reason, d.closing_point,
           d.closing_price, d.closing_source, d.clv_points, d.decision_forecast,
           d.pricing_context
    from cfb.recommendation_decisions d
    where d.start_date > now()
    union all
    select r.game_id, r.market, r.season, coalesce(d.week, r.week) as week,
           r.start_date, r.home_team, r.away_team, r.model_version,
           r.forecast_as_of, r.home_missing_input_count, r.away_missing_input_count,
           r.policy_version, r.decision_at, r.published_at, r.status, r.reason,
           r.selection, r.side, r.point, r.price, r.provider, r.provider_key,
           r.market_fetched_at, r.odds_api_event_id, r.provider_start_date,
           r.provider_last_update, r.match_score, r.win_probability,
           r.push_probability, r.probability_edge, r.expected_value_per_unit,
           r.stake_units, r.model_home_margin, r.model_total, r.margin_sd,
           r.total_sd, r.degrees_of_freedom, r.outcome, r.home_points,
           r.away_points, r.profit_units, r.graded_at, r.market_total,
           r.edge_points, r.settlement_reason, r.closing_point, r.closing_price,
           r.closing_source, r.clv_points, r.decision_forecast, r.pricing_context
    from cfb.recommendations r
    left join cfb.recommendation_decisions d using (game_id, market, season, start_date)
    where r.start_date <= now();

commit;
