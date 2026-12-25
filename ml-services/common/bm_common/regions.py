"""Which public-holiday region (ctx.holiday.region) applies to a building."""

from __future__ import annotations

HOLIDAY_REGIONS = {"Europe/Zurich": "CH-ZH", "Asia/Singapore": "SG"}


def holiday_region(timezone: str) -> str | None:
    """The holiday region for a building's IANA timezone, or None when it is not known.

    A timezone is only an approximation of a holiday region: Europe/Zurich covers all of
    Switzerland, where holidays differ by canton, and many timezones span several countries. It is
    acceptable here because every current building is in one of two places, the canton of Zurich or
    Singapore, and it needs no migration. Before a building elsewhere is added (Geneva, say, is also
    Europe/Zurich), store the region with the building instead of extending this table."""
    return HOLIDAY_REGIONS.get(timezone)
