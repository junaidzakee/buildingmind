from bm_common.regions import holiday_region


def test_holiday_region_by_timezone():
    assert holiday_region("Europe/Zurich") == "CH-ZH"
    assert holiday_region("Asia/Singapore") == "SG"
    assert holiday_region("UTC") is None and holiday_region("Europe/Berlin") is None
