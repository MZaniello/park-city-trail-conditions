import json
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo


PARK_CITY_TIMEZONE = ZoneInfo("America/Denver")


def forecast_status(first_date, last_date, metadata_path, now=None):
    """Return a refresh timestamp, if recorded, and the stale-data flag."""
    now = now or datetime.now(timezone.utc)
    refreshed_at = None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        candidate = datetime.fromisoformat(metadata["refreshed_at"])
        if metadata["first_forecast_date"] == first_date.isoformat() and (
            candidate.tzinfo is not None and candidate <= now
        ):
            refreshed_at = candidate
    except (OSError, ValueError, KeyError, TypeError):
        pass

    # Older snapshots have only a forecast date, so use its local midnight.
    reference = refreshed_at or datetime.combine(
        first_date, time.min, tzinfo=PARK_CITY_TIMEZONE
    )
    stale = now - reference.astimezone(timezone.utc) > timedelta(hours=48)
    return refreshed_at, stale or last_date < now.astimezone(PARK_CITY_TIMEZONE).date()
