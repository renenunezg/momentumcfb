"""Keep daily playoff refreshes publishing while bowl season holds the model."""

from datetime import datetime, timedelta, timezone

import pytest

from backend.playoffs.publish import validate_freshness

# The refresh that failed: the Week 16 fit was 8 days and 17 hours old.
NOW = datetime(2026, 12, 23, 13, 1, tzinfo=timezone.utc)
WEEK_16_FIT = datetime(2026, 12, 14, 19, 38, tzinfo=timezone.utc)


def payload(stage, model, results=NOW):
    return dict(
        stage=stage, model_as_of=model.isoformat(), results_as_of=results.isoformat()
    )


def test_selected_bracket_keeps_the_bowl_week_model():
    validate_freshness(payload("selected", WEEK_16_FIT), NOW)
    title_game = datetime(2027, 1, 26, 13, tzinfo=timezone.utc)
    validate_freshness(payload("selected", WEEK_16_FIT, title_game), title_game)


@pytest.mark.parametrize(
    "stale",
    [
        payload("projected", WEEK_16_FIT),
        payload("selected", datetime(2026, 12, 5, tzinfo=timezone.utc)),
        payload("selected", WEEK_16_FIT, NOW - timedelta(hours=25)),
        payload("selected", WEEK_16_FIT, NOW + timedelta(minutes=6)),
        payload("selected", NOW + timedelta(minutes=1)),
    ],
)
def test_stale_or_future_forecasts_are_rejected(stale):
    with pytest.raises(ValueError, match="Stale or future-dated"):
        validate_freshness(stale, NOW)
