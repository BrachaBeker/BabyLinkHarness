# בדיקה מוקדמת של הכללים העסקיים, בלי רשת ובלי מודל שפה.
# המטרה: לתפוס שדה חסר או לא חוקי לפני שמבקשים מהמשתמש אישור. השרת עדיין הסמכות הסופית.
# כל validate_* מחזירה רשימת שגיאות בעברית (ריקה = תקין). *_warnings מחזירות אזהרות שלא חוסמות.
# בקשה (request) היא dict במבנה של השרת: startTimeUtc, endTimeUtc, parentId, isAssigned, assignedBabysitterId...
from datetime import datetime, timedelta, timezone
from numbers import Number
from typing import Any
from zoneinfo import ZoneInfo

LOCAL_TZ = ZoneInfo("Asia/Jerusalem")

MIN_HOURLY_RATE = 20
MAX_HOURLY_RATE = 1000
MIN_CHILDREN = 1
MAX_CHILDREN = 10
MAX_DURATION = timedelta(hours=24)
CANCEL_NOTICE = timedelta(hours=24)
MAX_TAGS = 10
MAX_LENGTHS = {"city": 100, "street": 150, "house_number": 20, "address_notes": 200, "description": 1000}
FIELD_NAMES_HE = {"city": "עיר", "street": "רחוב", "house_number": "מספר בית",
                  "address_notes": "הערות לכתובת", "description": "תיאור"}


# ---------- עזרי זמן ----------

def as_utc(value: datetime | str) -> datetime:
    """datetime או מחרוזת מהשרת -> datetime ב-UTC. datetime בלי אזור זמן נחשב כשעון ישראל;
    מחרוזת בלי אזור זמן נחשבת כ-UTC (כמו בשרת)."""
    if isinstance(value, str):
        text = value.replace("Z", "+00:00")
        if "." in text:  # השרת מחזיר עד 7 ספרות שבר, Python מקבל עד 6
            head, rest = text.split(".", 1)
            digits = "".join(ch for ch in rest if ch.isdigit())
            text = f"{head}.{digits[:6]}{rest[len(digits):]}"
        parsed = datetime.fromisoformat(text)
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=LOCAL_TZ)
    return value.astimezone(timezone.utc)


def _now(now: datetime | None) -> datetime:
    return as_utc(now) if now is not None else datetime.now(timezone.utc)


def _local_text(value: datetime) -> str:
    return value.astimezone(LOCAL_TZ).strftime("%d/%m %H:%M")


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _is_number(value: Any) -> bool:
    return isinstance(value, Number) and not isinstance(value, bool)


def overlaps(start_a: datetime, end_a: datetime, start_b: datetime, end_b: datetime) -> bool:
    """חפיפה בזמן (כמו בשרת: מגע בקצה אינו חפיפה)."""
    return start_a < end_b and start_b < end_a


# ---------- פרסום ----------

def validate_new_request(*, start_time: datetime | None, end_time: datetime | None,
                         city: str | None, street: str | None, house_number: str | None,
                         children_count: int | None, hourly_rate: float | None,
                         description: str | None = None, address_notes: str | None = None,
                         tag_ids: list[int] | None = None, valid_tag_ids: list[int] | None = None,
                         now: datetime | None = None) -> list[str]:
    """בדיקת בקשה חדשה לפני פרסום. valid_tag_ids - מזהי התגיות הקיימים (אם ידועים)."""
    errors: list[str] = []
    current = _now(now)

    # שדות חובה
    if start_time is None:
        errors.append("חסר מועד התחלה.")
    if end_time is None:
        errors.append("חסר מועד סיום.")
    for key, value in (("city", city), ("street", street), ("house_number", house_number)):
        if _is_blank(value):
            errors.append(f"חסר שדה חובה: {FIELD_NAMES_HE[key]}.")

    # זמנים
    if start_time is not None and end_time is not None:
        start, end = as_utc(start_time), as_utc(end_time)
        if end <= start:
            errors.append("שעת הסיום חייבת להיות אחרי שעת ההתחלה.")
        elif end - start > MAX_DURATION:
            errors.append("משך השמרטפות לא יכול לעלות על 24 שעות.")
    if start_time is not None and as_utc(start_time) <= current:
        errors.append("מועד ההתחלה חייב להיות בעתיד.")

    # מספר ילדים ותעריף
    if children_count is None:
        errors.append("חסר מספר ילדים.")
    elif not isinstance(children_count, int) or isinstance(children_count, bool) \
            or not MIN_CHILDREN <= children_count <= MAX_CHILDREN:
        errors.append(f"מספר הילדים חייב להיות מספר שלם בין {MIN_CHILDREN} ל-{MAX_CHILDREN}.")

    if hourly_rate is None:
        errors.append("חסר תעריף לשעה.")
    elif not _is_number(hourly_rate) or not MIN_HOURLY_RATE <= hourly_rate <= MAX_HOURLY_RATE:
        errors.append(f"התעריף לשעה חייב להיות בין {MIN_HOURLY_RATE} ל-{MAX_HOURLY_RATE} ש\"ח.")

    # אורכי טקסט
    texts = {"city": city, "street": street, "house_number": house_number,
             "address_notes": address_notes, "description": description}
    for key, value in texts.items():
        if isinstance(value, str) and len(value) > MAX_LENGTHS[key]:
            errors.append(f"{FIELD_NAMES_HE[key]}: עד {MAX_LENGTHS[key]} תווים.")

    # תגיות
    tags = tag_ids or []
    if len(set(tags)) > MAX_TAGS:
        errors.append(f"אפשר לבחור עד {MAX_TAGS} תגיות.")
    if valid_tag_ids is not None:
        unknown = sorted(set(tags) - set(valid_tag_ids))
        if unknown:
            errors.append(f"תגיות לא קיימות: {', '.join(map(str, unknown))}.")

    return errors


# ---------- תפיסה ----------

def validate_take(request: dict, my_assignments: list[dict], now: datetime | None = None,
                  babysitter_id: int | None = None) -> list[str]:
    """בדיקה לפני שמרטפית תופסת בקשה. my_assignments - השיבוצים הקיימים שלה (לבדיקת חפיפה)."""
    errors: list[str] = []
    current = _now(now)
    start, end = as_utc(request["startTimeUtc"]), as_utc(request["endTimeUtc"])

    if request.get("isAssigned"):
        if babysitter_id is not None and request.get("assignedBabysitterId") == babysitter_id:
            return ["כבר תפסת את הבקשה הזו."]
        errors.append("הבקשה כבר נתפסה על ידי שמרטפית אחרת.")
    if start <= current:
        errors.append("לא ניתן לתפוס בקשה שמועד ההתחלה שלה עבר.")

    for other in my_assignments:
        if other.get("id") == request.get("id"):
            continue
        if overlaps(start, end, as_utc(other["startTimeUtc"]), as_utc(other["endTimeUtc"])):
            errors.append(f"יש לך כבר שיבוץ חופף בזמן (בקשה {other.get('id')}, "
                          f"{_local_text(as_utc(other['startTimeUtc']))}).")
    return errors


def take_warnings(request: dict, now: datetime | None = None) -> list[str]:
    """אזהרה (לא חוסמת): פחות מ-24 שעות לפני המועד - אחרי התפיסה אי אפשר לבטל."""
    start = as_utc(request["startTimeUtc"])
    if timedelta(0) < start - _now(now) < CANCEL_NOTICE:
        return ["הבקשה מתחילה בעוד פחות מ-24 שעות. אחרי התפיסה לא תהיה אפשרות לבטל דרך האתר."]
    return []


# ---------- ביטול על ידי הורה ----------

def validate_cancel_by_parent(request: dict, parent_id: int) -> list[str]:
    """הורה יכול לבטל בכל זמן, גם בקשה שנתפסה - אבל רק בקשה שהוא פרסם."""
    if request.get("parentId") != parent_id:
        return ["אפשר לבטל רק בקשה שפרסמת."]
    return []


def cancel_by_parent_warnings(request: dict, now: datetime | None = None) -> list[str]:
    """אזהרות לפני ביטול: המחיקה סופית; ואם נתפסה - השמרטפית תקבל הודעה (ובפחות מ-24 שעות - להתקשר)."""
    warnings = ["הבקשה תימחק לצמיתות ולא ניתן לשחזר אותה."]
    if request.get("isAssigned"):
        warnings.append("שמרטפית כבר תפסה את הבקשה, והיא תקבל הודעה על הביטול.")
        if as_utc(request["startTimeUtc"]) - _now(now) < CANCEL_NOTICE:
            warnings.append("נשארו פחות מ-24 שעות למועד - מומלץ להודיע לשמרטפית גם בטלפון.")
    return warnings


# ---------- ביטול שיבוץ על ידי שמרטפית ----------

def validate_cancel_by_babysitter(request: dict, babysitter_id: int, now: datetime | None = None) -> list[str]:
    """שמרטפית מבטלת רק שיבוץ שלה, ורק עד 24 שעות לפני המועד.
    request צריך להיות הפרטים המלאים (get_request), כי רק שם מופיע assignedBabysitterId."""
    if not request.get("isAssigned"):
        return ["הבקשה כבר לא משובצת."]
    if request.get("assignedBabysitterId") != babysitter_id:
        return ["אפשר לבטל רק שיבוץ שלך."]

    time_left = as_utc(request["startTimeUtc"]) - _now(now)
    if time_left <= timedelta(0):
        return ["לא ניתן לבטל שיבוץ אחרי שמועד ההתחלה עבר."]
    if time_left < CANCEL_NOTICE:
        return ["אין אפשרות לבטל פחות מ-24 שעות לפני המועד. אם אינך יכולה להגיע, "
                "עליך להשיג מחליפה ולעדכן את ההורה בטלפון."]
    return []
