# בדיקות לליבה. מהירות: rules.py (בלי רשת ובלי מודל). אינטגרציה: מול השרת המקומי.
# הרצה: pytest core -m "not integration"   |   pytest core -m integration
from datetime import datetime, timedelta, timezone

import pytest

from core import api_client as api
from core import rules
from core import tools

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def utc(hours_from_now: float) -> str:
    """זמן בפורמט של השרת, יחסית ל-NOW."""
    return (NOW + timedelta(hours=hours_from_now)).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_request(**overrides):
    """בקשה תקינה, עם שינויים לפי הבדיקה."""
    fields = dict(start_time=NOW + timedelta(days=2), end_time=NOW + timedelta(days=2, hours=4),
                  city="ירושלים", street="הרצל", house_number="12", children_count=2,
                  hourly_rate=50, description="שני ילדים", now=NOW)
    fields.update(overrides)
    return rules.validate_new_request(**fields)


def request(start_h=48, end_h=52, assigned=False, parent_id=1, sitter_id=None, request_id=7):
    return {"id": request_id, "startTimeUtc": utc(start_h), "endTimeUtc": utc(end_h),
            "isAssigned": assigned, "parentId": parent_id, "assignedBabysitterId": sitter_id}


# ---------- זמנים ----------

def test_as_utc_naive_datetime_is_israel_time():
    assert rules.as_utc(datetime(2026, 12, 1, 18, 0)) == datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc)


def test_as_utc_server_string_with_7_fraction_digits():
    assert rules.as_utc("2026-12-01T16:00:00.1234567Z") == datetime(2026, 12, 1, 16, 0, 0, 123456, tzinfo=timezone.utc)


# ---------- פרסום ----------

def test_valid_new_request_has_no_errors():
    assert new_request() == []


@pytest.mark.parametrize("field", ["city", "street", "house_number"])
def test_missing_address_field(field):
    errors = new_request(**{field: " "})
    assert len(errors) == 1 and "חסר שדה חובה" in errors[0]


def test_end_before_start():
    assert new_request(end_time=NOW + timedelta(days=2, hours=-1)) == ["שעת הסיום חייבת להיות אחרי שעת ההתחלה."]


def test_start_in_past():
    errors = new_request(start_time=NOW - timedelta(hours=1), end_time=NOW + timedelta(hours=2))
    assert errors == ["מועד ההתחלה חייב להיות בעתיד."]


def test_duration_limit_24_hours():
    start = NOW + timedelta(days=2)
    assert new_request(start_time=start, end_time=start + timedelta(hours=24)) == []
    assert new_request(start_time=start, end_time=start + timedelta(hours=25)) == ["משך השמרטפות לא יכול לעלות על 24 שעות."]


@pytest.mark.parametrize("count, ok", [(0, False), (1, True), (10, True), (11, False), (2.5, False), (True, False)])
def test_children_count_range(count, ok):
    assert (new_request(children_count=count) == []) is ok


@pytest.mark.parametrize("rate, ok", [(19.99, False), (20, True), (1000, True), (1001, False), ("50", False)])
def test_hourly_rate_range(rate, ok):
    assert (new_request(hourly_rate=rate) == []) is ok


def test_text_length_limits():
    assert new_request(description="א" * 1000) == []
    assert new_request(description="א" * 1001) == ["תיאור: עד 1000 תווים."]
    assert new_request(address_notes="א" * 201) == ["הערות לכתובת: עד 200 תווים."]


def test_unknown_tag_and_too_many_tags():
    assert new_request(tag_ids=[1, 9], valid_tag_ids=[1, 2, 3]) == ["תגיות לא קיימות: 9."]
    assert "עד 10 תגיות" in new_request(tag_ids=list(range(11)))[0]


def test_all_missing_fields_reported_together():
    errors = rules.validate_new_request(start_time=None, end_time=None, city=None, street=None,
                                        house_number=None, children_count=None, hourly_rate=None, now=NOW)
    assert len(errors) == 7


# ---------- תפיסה ----------

def test_take_valid():
    assert rules.validate_take(request(), [], now=NOW) == []


def test_take_already_assigned_to_other():
    assert rules.validate_take(request(assigned=True, sitter_id=None), [], now=NOW, babysitter_id=3) == \
        ["הבקשה כבר נתפסה על ידי שמרטפית אחרת."]


def test_take_already_mine():
    assert rules.validate_take(request(assigned=True, sitter_id=3), [], now=NOW, babysitter_id=3) == \
        ["כבר תפסת את הבקשה הזו."]


def test_take_started_request():
    assert rules.validate_take(request(start_h=-1, end_h=2), [], now=NOW) == \
        ["לא ניתן לתפוס בקשה שמועד ההתחלה שלה עבר."]


def test_take_overlapping_assignment():
    mine = [request(start_h=51, end_h=55, request_id=3)]
    errors = rules.validate_take(request(start_h=48, end_h=52), mine, now=NOW)
    assert len(errors) == 1 and "חופף" in errors[0]


def test_take_touching_edges_is_not_overlap():
    mine = [request(start_h=52, end_h=55, request_id=3)]
    assert rules.validate_take(request(start_h=48, end_h=52), mine, now=NOW) == []


def test_take_warning_under_24_hours():
    assert rules.take_warnings(request(start_h=10, end_h=12), now=NOW)
    assert rules.take_warnings(request(start_h=30, end_h=32), now=NOW) == []


# ---------- ביטול על ידי הורה ----------

def test_parent_cancel_only_own_request():
    assert rules.validate_cancel_by_parent(request(parent_id=1), parent_id=1) == []
    assert rules.validate_cancel_by_parent(request(parent_id=1), parent_id=2) == ["אפשר לבטל רק בקשה שפרסמת."]


def test_parent_cancel_assigned_request_is_allowed_with_warnings():
    assigned = request(start_h=5, end_h=8, assigned=True, sitter_id=3)
    assert rules.validate_cancel_by_parent(assigned, parent_id=1) == []
    warnings = rules.cancel_by_parent_warnings(assigned, now=NOW)
    assert len(warnings) == 3 and any("בטלפון" in w for w in warnings)


# ---------- ביטול שיבוץ על ידי שמרטפית ----------

def test_sitter_cancel_valid():
    assert rules.validate_cancel_by_babysitter(request(assigned=True, sitter_id=3), 3, now=NOW) == []


def test_sitter_cancel_not_assigned():
    assert rules.validate_cancel_by_babysitter(request(), 3, now=NOW) == ["הבקשה כבר לא משובצת."]


def test_sitter_cancel_someone_elses_assignment():
    assert rules.validate_cancel_by_babysitter(request(assigned=True, sitter_id=4), 3, now=NOW) == \
        ["אפשר לבטל רק שיבוץ שלך."]


def test_sitter_cancel_under_24_hours():
    errors = rules.validate_cancel_by_babysitter(request(start_h=23, end_h=26, assigned=True, sitter_id=3), 3, now=NOW)
    assert "24 שעות" in errors[0]


def test_sitter_cancel_after_start():
    errors = rules.validate_cancel_by_babysitter(request(start_h=-1, end_h=2, assigned=True, sitter_id=3), 3, now=NOW)
    assert errors == ["לא ניתן לבטל שיבוץ אחרי שמועד ההתחלה עבר."]


# ---------- הרשאות בכלים (נחסמות לפני כל קריאה לרשת) ----------

FAR_FUTURE = datetime.now(timezone.utc) + timedelta(hours=2)
PARENT = api.Session(token="secret-token", user_id=1, full_name="הורה", role="Parent", expires_at_utc=FAR_FUTURE)
SITTER = api.Session(token="secret-token", user_id=3, full_name="שמרטפית", role="Babysitter", expires_at_utc=FAR_FUTURE)


def test_tools_check_role_before_network():
    assert tools.take_request(PARENT, 1)["message"] == "הפעולה הזו זמינה רק לשמרטפיות."
    assert tools.cancel_assignment(PARENT, 1)["ok"] is False
    assert tools.cancel_request(SITTER, 1)["message"] == "הפעולה הזו זמינה רק להורים."
    assert tools.cleanup_agent_requests(SITTER)["ok"] is False


def test_token_not_in_session_repr():
    assert "secret-token" not in repr(PARENT)


def test_action_tools_list():
    assert {f.__name__ for f in tools.ACTION_TOOLS} == \
        {"create_request", "take_request", "cancel_request", "cancel_assignment"}


# ---------- אינטגרציה מול השרת המקומי ----------

@pytest.fixture
def parent_session():
    result = api.login_agent("parent")
    if result.status == 0:
        pytest.skip(f"השרת לא זמין: {result.message}")
    assert result.ok, result.message
    yield result.data
    tools.cleanup_agent_requests(result.data)  # ניקוי גם אם הבדיקה נכשלה


@pytest.mark.integration
def test_create_appears_in_my_requests_and_cleanup(parent_session):
    assert parent_session.is_parent

    start = (datetime.now() + timedelta(days=7)).replace(hour=18, minute=0, second=0, microsecond=0)
    created = tools.create_request(parent_session, start, start + timedelta(hours=3), "ירושלים", "הרצל", "12",
                                   2, 55, description="בדיקת אינטגרציה", tags=["תינוק"])
    assert created["ok"], created["message"]
    request_id = created["data"]["id"]
    assert created["data"]["description"].startswith("[agent]")
    assert created["data"]["startLocal"] == start.strftime("%Y-%m-%d %H:%M")

    mine = tools.list_my_requests(parent_session, status="open")
    assert mine["ok"] and request_id in [r["id"] for r in mine["data"]]

    cleanup = tools.cleanup_agent_requests(parent_session)
    assert cleanup["ok"] and request_id in cleanup["data"]["cancelled"]

    after = tools.list_my_requests(parent_session, status="open")
    assert request_id not in [r["id"] for r in after["data"]]
