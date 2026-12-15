# לקוח HTTP לשרת BabyLink. כל פונקציה מחזירה ApiResult ולא זורקת שגיאה החוצה.
# הטוקן לא נכתב ללוג ולא מופיע ב-repr של Session.
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import requests
import truststore
from dotenv import load_dotenv

from core.rules import as_utc

# תעודות HTTPS דרך מערכת ההפעלה (כמו ב-rag.py), נדרש מאחורי סינון אינטרנט.
truststore.inject_into_ssl()
load_dotenv()

logger = logging.getLogger("babylink.api")

DEFAULT_API_URL = "http://localhost:5083"

# timeout לכל ניסיון: (התחברות, קריאה) בשניות.
REQUEST_TIMEOUT = (10, 30)
# Render חינמי "נרדם": מנסים שוב עד שהשרת מתעורר, עד הזמן הכולל הזה.
WAKE_UP_BUDGET_SECONDS = 90
RETRY_STATUSES = {502, 503, 504}

# שמות השדות של השרת בעברית, להודעות ולידציה.
FIELD_NAMES_HE = {
    "starttimeutc": "מועד ההתחלה",
    "endtimeutc": "מועד הסיום",
    "city": "עיר",
    "street": "רחוב",
    "housenumber": "מספר בית",
    "addressnotes": "הערות לכתובת",
    "childrencount": "מספר ילדים",
    "hourlyrate": "תעריף לשעה",
    "description": "תיאור",
    "tagids": "תגיות",
    "email": "אימייל",
    "password": "סיסמה",
}

STATUS_MESSAGES_HE = {
    400: "הבקשה לא תקינה.",
    401: "ההתחברות נכשלה או שפג תוקפה. יש להתחבר מחדש.",
    403: "אין לך הרשאה לפעולה הזו.",
    404: "הפריט המבוקש לא נמצא.",
    409: "הפעולה נדחתה בגלל התנגשות. כדאי לרענן ולנסות שוב.",
    500: "אירעה שגיאה בשרת. יש לנסות שוב מאוחר יותר.",
}


def api_url() -> str:
    return os.getenv("BABYLINK_API_URL", DEFAULT_API_URL).rstrip("/")


@dataclass
class Session:
    """משתמש מחובר. הטוקן מוסתר מ-repr כדי שלא יודפס בלוגים או ב-traces."""
    token: str = field(repr=False)
    user_id: int
    full_name: str
    role: str  # "Parent" או "Babysitter"
    expires_at_utc: datetime

    @property
    def is_parent(self) -> bool:
        return self.role == "Parent"

    @property
    def is_babysitter(self) -> bool:
        return self.role == "Babysitter"

    @property
    def is_expired(self) -> bool:
        return datetime.now(timezone.utc) >= self.expires_at_utc


@dataclass
class ApiResult:
    ok: bool
    status: int  # 0 = לא התקבלה תשובה מהשרת
    message: str
    data: Any = None


# ---------- עזרי זמן ----------

def to_utc_iso(value: datetime) -> str:
    """ממיר datetime למחרוזת UTC. ערך בלי אזור זמן נחשב כשעון ישראל."""
    return as_utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")


# מחרוזת זמן מהשרת -> datetime ב-UTC.
parse_utc = as_utc


# ---------- תרגום שגיאות ----------

def _error_message(response: requests.Response) -> str:
    """הודעת שגיאה בעברית מתשובת ProblemDetails / ValidationProblemDetails."""
    try:
        body = response.json()
    except ValueError:
        body = None

    if isinstance(body, dict):
        # שגיאות ולידציה של המבנה: {"errors": {"City": ["..."]}}
        errors = body.get("errors")
        if isinstance(errors, dict) and errors:
            parts = []
            for name, messages in errors.items():
                field_he = FIELD_NAMES_HE.get(name.lstrip("$.").lower(), name)
                text = "; ".join(messages) if isinstance(messages, list) else str(messages)
                parts.append(f"{field_he}: {text}")
            return "שדות לא תקינים - " + " | ".join(parts)
        detail = body.get("detail")
        if detail:
            return str(detail)

    return STATUS_MESSAGES_HE.get(response.status_code, f"שגיאה מהשרת (קוד {response.status_code}).")


# ---------- בקשה בסיסית ----------

def _request(method: str, path: str, session: Session | None = None,
             json: dict | None = None, params: dict | None = None) -> ApiResult:
    url = f"{api_url()}{path}"
    headers = {"Accept": "application/json"}
    if session is not None:
        if session.is_expired:
            return ApiResult(False, 401, STATUS_MESSAGES_HE[401])
        headers["Authorization"] = f"Bearer {session.token}"

    # ניסיון חוזר בטוח: שגיאת חיבור או 502/503/504 (השרת עוד לא עיבד את הבקשה).
    # timeout בקריאה - ניסיון חוזר רק ל-GET, כדי לא לפרסם בקשה פעמיים.
    deadline = time.monotonic() + WAKE_UP_BUDGET_SECONDS
    attempt = 0
    while True:
        attempt += 1
        try:
            response = requests.request(method, url, headers=headers, json=json,
                                        params=params, timeout=REQUEST_TIMEOUT)
        except requests.ConnectionError:
            failure = "לא ניתן להתחבר לשרת BabyLink."
        except requests.Timeout:
            failure = "השרת לא ענה בזמן."
            if method != "GET":
                logger.warning("%s %s timed out (no retry for %s)", method, path, method)
                return ApiResult(False, 0, failure + " ייתכן שהפעולה בוצעה - כדאי לבדוק ברשימה לפני שמנסים שוב.")
        else:
            logger.info("%s %s -> %s", method, path, response.status_code)
            if response.status_code not in RETRY_STATUSES:
                return _to_result(response)
            failure = "השרת מתעורר או לא זמין כרגע."

        if time.monotonic() >= deadline:
            return ApiResult(False, 0, failure + " יש לנסות שוב בעוד דקה.")
        logger.info("%s %s: retry %s (%s)", method, path, attempt, failure)
        time.sleep(min(2 * attempt, 10))


def _to_result(response: requests.Response) -> ApiResult:
    if response.ok:
        data = response.json() if response.content else None
        return ApiResult(True, response.status_code, "הפעולה הצליחה.", data)
    return ApiResult(False, response.status_code, _error_message(response))


# ---------- התחברות ----------

def login(email: str, password: str) -> ApiResult:
    """התחברות. בהצלחה data הוא Session (טוקן, id, שם, role)."""
    result = _request("POST", "/api/tokens", json={"email": email, "password": password})
    if not result.ok:
        if result.status == 401:
            result.message = "אימייל או סיסמה שגויים."
        return result

    body = result.data
    result.data = Session(
        token=body["token"],
        user_id=body["userId"],
        full_name=body["fullName"],
        role=body["role"],
        expires_at_utc=parse_utc(body["expiresAtUtc"]),
    )
    result.message = f"התחברת בתור {body['fullName']}."
    return result


def login_agent(role: str) -> ApiResult:
    """התחברות עם משתמש הדמו של ה-agent מ-.env. role: "parent" או "sitter"."""
    prefix = {"parent": "AGENT_PARENT", "sitter": "AGENT_SITTER"}.get(role)
    if prefix is None:
        return ApiResult(False, 0, "role חייב להיות parent או sitter.")
    email = os.getenv(f"{prefix}_EMAIL")
    password = os.getenv(f"{prefix}_PASSWORD")
    if not email or not password:
        return ApiResult(False, 0, f"חסרים {prefix}_EMAIL / {prefix}_PASSWORD בקובץ .env.")
    return login(email, password)


# ---------- תגיות ----------

def list_tags(session: Session) -> ApiResult:
    """GET /api/tags -> [{id, name}]"""
    return _request("GET", "/api/tags", session)


# ---------- בקשות ----------

def search_requests(session: Session, *, only_available: bool = False, mine: bool = False,
                    status: str | None = None, city: str | None = None, street: str | None = None,
                    tag_id: int | None = None, min_hourly_rate: float | None = None,
                    from_time: datetime | None = None, to_time: datetime | None = None,
                    sort_by: str = "startTime", descending: bool = False,
                    page: int = 1, page_size: int = 50) -> ApiResult:
    """GET /api/service-requests -> {items, page, pageSize, totalCount, totalPages}"""
    params: dict[str, Any] = {"sortBy": sort_by, "descending": descending,
                              "page": page, "pageSize": page_size}
    if only_available:
        params["onlyAvailable"] = True
    if mine:
        params["mine"] = True
    if status:
        params["status"] = status
    if city:
        params["city"] = city
    if street:
        params["street"] = street
    if tag_id is not None:
        params["tagId"] = tag_id
    if min_hourly_rate is not None:
        params["minHourlyRate"] = min_hourly_rate
    if from_time is not None:
        params["fromUtc"] = to_utc_iso(from_time)
    if to_time is not None:
        params["toUtc"] = to_utc_iso(to_time)
    return _request("GET", "/api/service-requests", session, params=params)


def search_open_requests(session: Session, **filters: Any) -> ApiResult:
    """בקשות פנויות (לא משובצות ועתידיות). filters כמו ב-search_requests."""
    return search_requests(session, only_available=True, **filters)


def list_my_requests(session: Session, status: str | None = None) -> ApiResult:
    """הבקשות שלי: להורה - מה שפרסם, לשמרטפית - השיבוצים שלה. עוברת על כל העמודים.
    status: None (כל העתידיות), "open", "assigned" או "past". data: רשימת items."""
    items: list[dict] = []
    page = 1
    while True:
        result = search_requests(session, mine=True, status=status, page=page)
        if not result.ok:
            return result
        items.extend(result.data["items"])
        if page >= result.data["totalPages"]:
            break
        page += 1
    return ApiResult(True, 200, f"נמצאו {len(items)} בקשות.", items)


def get_request(session: Session, request_id: int) -> ApiResult:
    """GET /api/service-requests/{id} -> פרטים מלאים (כולל description ו-tags)."""
    return _request("GET", f"/api/service-requests/{request_id}", session)


def create_request(session: Session, *, start_time: datetime, end_time: datetime,
                   city: str, street: str, house_number: str, children_count: int,
                   hourly_rate: float, description: str | None = None,
                   address_notes: str | None = None, tag_ids: list[int] | None = None) -> ApiResult:
    """POST /api/service-requests (הורה בלבד) -> 201 + פרטי הבקשה."""
    payload = {
        "startTimeUtc": to_utc_iso(start_time),
        "endTimeUtc": to_utc_iso(end_time),
        "city": city,
        "street": street,
        "houseNumber": house_number,
        "addressNotes": address_notes,
        "childrenCount": children_count,
        "hourlyRate": hourly_rate,
        "description": description,
        "tagIds": tag_ids or [],
    }
    return _request("POST", "/api/service-requests", session, json=payload)


def take_request(session: Session, request_id: int) -> ApiResult:
    """PUT /api/service-requests/{id}/assignment (שמרטפית בלבד) -> פרטי הבקשה."""
    return _request("PUT", f"/api/service-requests/{request_id}/assignment", session)


def cancel_request(session: Session, request_id: int) -> ApiResult:
    """DELETE /api/service-requests/{id} (ההורה שפרסם) - הבקשה נמחקת לצמיתות."""
    return _request("DELETE", f"/api/service-requests/{request_id}", session)


def cancel_assignment(session: Session, request_id: int) -> ApiResult:
    """DELETE /api/service-requests/{id}/assignment (השמרטפית שתפסה) - הבקשה חוזרת להיות פנויה."""
    return _request("DELETE", f"/api/service-requests/{request_id}/assignment", session)
