# כלים משותפים ל-agents. פונקציות רגילות בלי תלות ב-framework.
# כל כלי: בודק הרשאה לפי role -> בודק כללים (rules.py) -> קורא ל-API -> מחזיר {ok, message, data}.
# כלי אף פעם לא זורק שגיאה החוצה. כלי שמשנה נתונים מקבל dry_run=True לבדיקה בלי ביצוע (לפני אישור אדם).
import logging
import os
from datetime import datetime
from typing import Any

import requests

from core import api_client as api
from core import rules
from core.api_client import Session

logger = logging.getLogger("babylink.tools")

AGENT_MARK = "[agent]"
STATUSES = {"open", "assigned", "past"}

# שירות השאלות (BabyLinkRAG) הוא שרת נפרד. timeout: (התחברות, תשובה) - שירות שנרדם ב-Render מתעורר לאט.
DEFAULT_RAG_URL = "http://localhost:8000"
RAG_TIMEOUT = (10, 120)
RAG_MAX_QUESTION = 500  # האורך המקסימלי שה-API של ה-RAG מקבל


# ---------- עזרים ----------

def _result(ok: bool, message: str, data: Any = None) -> dict:
    return {"ok": ok, "message": message, "data": data}


def _from_api(result: api.ApiResult, data: Any = None) -> dict:
    return _result(result.ok, result.message, result.data if data is None else data)


def _require_role(session: Session | None, role: str | None) -> dict | None:
    """None אם מותר; אחרת תוצאת שגיאה."""
    if session is None:
        return _result(False, "צריך להתחבר קודם.")
    if role == "Parent" and not session.is_parent:
        return _result(False, "הפעולה הזו זמינה רק להורים.")
    if role == "Babysitter" and not session.is_babysitter:
        return _result(False, "הפעולה הזו זמינה רק לשמרטפיות.")
    return None


def _parse_local(value: datetime | str | None) -> datetime | None:
    """זמן מהמשתמש/המודל: datetime או ISO. בלי אזור זמן = שעון ישראל."""
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))


def _with_local_times(item: dict) -> dict:
    """מוסיף startLocal/endLocal בשעון ישראל, כדי שהמודל לא יצטרך להמיר מ-UTC."""
    out = dict(item)
    for key, local_key in (("startTimeUtc", "startLocal"), ("endTimeUtc", "endLocal")):
        if out.get(key):
            out[local_key] = rules.as_utc(out[key]).astimezone(rules.LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
    return out


def _resolve_tags(session: Session, tags: list[int | str] | None) -> tuple[list[int], list[int], list[str]]:
    """שמות או מזהי תגיות -> (מזהים, כל המזהים הקיימים, שגיאות)."""
    result = api.list_tags(session)
    if not result.ok:
        return [], [], [result.message]
    by_name = {t["name"]: t["id"] for t in result.data}
    valid_ids = list(by_name.values())
    ids, errors = [], []
    for tag in tags or []:
        if isinstance(tag, int) or (isinstance(tag, str) and tag.strip().isdigit()):
            ids.append(int(tag))
        elif isinstance(tag, str) and tag.strip() in by_name:
            ids.append(by_name[tag.strip()])
        else:
            errors.append(f"תגית לא מוכרת: {tag}. התגיות הקיימות: {', '.join(by_name)}.")
    return ids, valid_ids, errors


def _errors(errors: list[str]) -> dict:
    return _result(False, "לא ניתן לבצע: " + " ".join(errors), {"errors": errors})


# ---------- חיפוש במסמכים ----------

def search_docs(question: str) -> dict:
    """עונה על שאלה על BabyLink (נהלים, ביטולים, פרטיות, תמיכה) רק לפי מסמכי הידע.
    שולח את השאלה לשירות ה-RAG (POST /api/chat, כמו בועת הצ'אט באתר). לא דורש התחברות.
    data: {"answer": str, "sources": [שמות קבצים]}."""
    url = f"{os.getenv('RAG_API_URL', DEFAULT_RAG_URL).rstrip('/')}/api/chat"
    try:
        response = requests.post(url, json={"question": question[:RAG_MAX_QUESTION], "history": []},
                                 timeout=RAG_TIMEOUT)
        if not response.ok:  # 503 = Gemini לא זמין או שנגמרה המכסה
            logger.warning("search_docs: RAG returned %s", response.status_code)
            return _result(False, f"שירות השאלות החזיר שגיאה (קוד {response.status_code}). "
                                  "כדאי לנסות שוב מאוחר יותר.")
        body = response.json()
        return _result(True, body["answer"], {"answer": body["answer"], "sources": body.get("sources", [])})
    except requests.ConnectionError:
        return _result(False, "שירות השאלות (BabyLinkRAG) לא זמין. "
                              "צריך להפעיל אותו: uvicorn api:app --port 8000")
    except requests.Timeout:
        return _result(False, "שירות השאלות (BabyLinkRAG) לא ענה בזמן. כדאי לנסות שוב.")
    except Exception as error:  # למשל תשובה שאינה JSON תקין
        logger.warning("search_docs failed: %s", type(error).__name__)
        return _result(False, f"החיפוש במסמכים לא זמין כרגע ({error}).")


# ---------- קריאה ----------

def search_open_requests(session: Session, city: str | None = None, tag: int | str | None = None,
                         min_rate: float | None = None) -> dict:
    """מחפש בקשות שמרטפות פנויות (לא נתפסו ועוד לא התחילו), עד 50 תוצאות.
    city - שם עיר מלא; tag - שם תגית (למשל "תינוק") או מזהה; min_rate - תעריף מינימלי לשעה.
    data: רשימת בקשות (id, startLocal, endLocal, city, street, childrenCount, hourlyRate, tagNames)."""
    try:
        if (denied := _require_role(session, None)):
            return denied
        tag_id = None
        if tag is not None:
            ids, _valid, errors = _resolve_tags(session, [tag])
            if errors:
                return _errors(errors)
            tag_id = ids[0]
        result = api.search_open_requests(session, city=city, tag_id=tag_id, min_hourly_rate=min_rate)
        if not result.ok:
            return _from_api(result)
        items = [_with_local_times(i) for i in result.data["items"]]
        return _result(True, f"נמצאו {result.data['totalCount']} בקשות פנויות.", items)
    except Exception as error:
        logger.exception("search_open_requests failed")
        return _result(False, f"שגיאה לא צפויה: {error}")


def list_my_requests(session: Session, status: str | None = None) -> dict:
    """הבקשות שלי. הורה: הבקשות שפרסם. שמרטפית: השיבוצים שלה.
    status: None (כל העתידיות), "open" (ממתינות), "assigned" (שובצו), "past" (היסטוריה)."""
    try:
        if (denied := _require_role(session, None)):
            return denied
        if status is not None and status not in STATUSES:
            return _result(False, "status חייב להיות open, assigned או past.")
        result = api.list_my_requests(session, status=status)
        if not result.ok:
            return _from_api(result)
        return _result(True, result.message, [_with_local_times(i) for i in result.data])
    except Exception as error:
        logger.exception("list_my_requests failed")
        return _result(False, f"שגיאה לא צפויה: {error}")


def get_request_details(session: Session, request_id: int) -> dict:
    """פרטים מלאים של בקשה: כתובת מלאה, תיאור, פרטי הורה, תגיות, האם נתפסה."""
    try:
        if (denied := _require_role(session, None)):
            return denied
        result = api.get_request(session, request_id)
        return _from_api(result, _with_local_times(result.data) if result.ok else None)
    except Exception as error:
        logger.exception("get_request_details failed")
        return _result(False, f"שגיאה לא צפויה: {error}")


# ---------- פעולות (דורשות אישור אדם) ----------

def create_request(session: Session, start_time: datetime | str, end_time: datetime | str,
                   city: str, street: str, house_number: str, children_count: int,
                   hourly_rate: float, description: str | None = None,
                   address_notes: str | None = None, tags: list[int | str] | None = None,
                   dry_run: bool = False) -> dict:
    """מפרסם בקשת שמרטפות חדשה (הורה בלבד). זמנים בשעון ישראל, למשל "2026-12-01T18:00".
    tags - שמות תגיות (תינוק, עזרה בשיעורים, שמירה בזמן שינה, משמרת לילה, צרכים מיוחדים).
    לתיאור מתווסף "[agent]" בהתחלה. dry_run=True - רק בדיקה, בלי פרסום."""
    try:
        if (denied := _require_role(session, "Parent")):
            return denied
        try:
            start, end = _parse_local(start_time), _parse_local(end_time)
        except ValueError:
            return _errors(["פורמט זמן לא תקין. יש להשתמש בפורמט כמו 2026-12-01T18:00."])
        marked = f"{AGENT_MARK} {description.strip()}" if description and description.strip() else AGENT_MARK

        tag_ids, valid_ids, errors = _resolve_tags(session, tags)
        errors += rules.validate_new_request(
            start_time=start, end_time=end, city=city, street=street, house_number=house_number,
            children_count=children_count, hourly_rate=hourly_rate, description=marked,
            address_notes=address_notes, tag_ids=tag_ids, valid_tag_ids=valid_ids or None)
        if errors:
            return _errors(errors)

        preview = {"start_time": start.isoformat(), "end_time": end.isoformat(), "city": city,
                   "street": street, "house_number": house_number, "children_count": children_count,
                   "hourly_rate": hourly_rate, "description": marked, "address_notes": address_notes,
                   "tag_ids": tag_ids, "warnings": []}
        if dry_run:
            return _result(True, "הבקשה תקינה ומוכנה לפרסום.", preview)

        result = api.create_request(session, start_time=start, end_time=end, city=city, street=street,
                                    house_number=house_number, children_count=children_count,
                                    hourly_rate=hourly_rate, description=marked,
                                    address_notes=address_notes, tag_ids=tag_ids)
        if result.ok:
            return _result(True, f"הבקשה פורסמה (מספר {result.data['id']}).", _with_local_times(result.data))
        return _from_api(result)
    except Exception as error:
        logger.exception("create_request failed")
        return _result(False, f"שגיאה לא צפויה: {error}")


def take_request(session: Session, request_id: int, dry_run: bool = False) -> dict:
    """תפיסת בקשה פנויה (שמרטפית בלבד). בודק שאין שיבוץ חופף.
    data.warnings - למשל: פחות מ-24 שעות למועד ואז אי אפשר לבטל. dry_run=True - רק בדיקה."""
    try:
        if (denied := _require_role(session, "Babysitter")):
            return denied
        details = api.get_request(session, request_id)
        if not details.ok:
            return _from_api(details)
        mine = api.list_my_requests(session)  # השיבוצים העתידיים שלה
        if not mine.ok:
            return _from_api(mine)

        errors = rules.validate_take(details.data, mine.data, babysitter_id=session.user_id)
        if errors:
            return _errors(errors)
        preview = {**_with_local_times(details.data), "warnings": rules.take_warnings(details.data)}
        if dry_run:
            return _result(True, "אפשר לתפוס את הבקשה.", preview)

        result = api.take_request(session, request_id)
        if result.ok:
            return _result(True, "הבקשה שלך! כדאי להתקשר להורה ולתאם.", _with_local_times(result.data))
        return _from_api(result)
    except Exception as error:
        logger.exception("take_request failed")
        return _result(False, f"שגיאה לא צפויה: {error}")


def cancel_request(session: Session, request_id: int, dry_run: bool = False) -> dict:
    """ביטול בקשה על ידי ההורה שפרסם. הבקשה נמחקת לצמיתות; אם נתפסה - השמרטפית מקבלת הודעה.
    data.warnings - מה להזהיר לפני האישור. dry_run=True - רק בדיקה."""
    try:
        if (denied := _require_role(session, "Parent")):
            return denied
        details = api.get_request(session, request_id)
        if not details.ok:
            return _from_api(details)

        errors = rules.validate_cancel_by_parent(details.data, session.user_id)
        if errors:
            return _errors(errors)
        preview = {**_with_local_times(details.data), "warnings": rules.cancel_by_parent_warnings(details.data)}
        if dry_run:
            return _result(True, "אפשר לבטל את הבקשה.", preview)

        result = api.cancel_request(session, request_id)
        if result.ok:
            return _result(True, f"בקשה {request_id} בוטלה.", {"id": request_id})
        return _from_api(result)
    except Exception as error:
        logger.exception("cancel_request failed")
        return _result(False, f"שגיאה לא צפויה: {error}")


def cancel_assignment(session: Session, request_id: int, dry_run: bool = False) -> dict:
    """ביטול שיבוץ על ידי השמרטפית שתפסה, רק עד 24 שעות לפני המועד.
    הבקשה חוזרת להיות פנויה וההורה מקבל הודעה. dry_run=True - רק בדיקה."""
    try:
        if (denied := _require_role(session, "Babysitter")):
            return denied
        details = api.get_request(session, request_id)
        if not details.ok:
            return _from_api(details)

        errors = rules.validate_cancel_by_babysitter(details.data, session.user_id)
        if errors:
            return _errors(errors)
        preview = {**_with_local_times(details.data),
                   "warnings": ["ההורה יקבל הודעה, והבקשה תחזור לרשימת הפנויות."]}
        if dry_run:
            return _result(True, "אפשר לבטל את השיבוץ.", preview)

        result = api.cancel_assignment(session, request_id)
        if result.ok:
            return _result(True, f"השיבוץ לבקשה {request_id} בוטל.", {"id": request_id})
        return _from_api(result)
    except Exception as error:
        logger.exception("cancel_assignment failed")
        return _result(False, f"שגיאה לא צפויה: {error}")


# כלים שמשנים נתונים - דורשים אישור אדם לפני ביצוע.
ACTION_TOOLS = [create_request, take_request, cancel_request, cancel_assignment]
# כלים לקריאה בלבד.
READ_TOOLS = [search_docs, search_open_requests, list_my_requests, get_request_details]


# ---------- ניקוי אחרי בדיקות (לא כלי של ה-agent) ----------

def cleanup_agent_requests(session: Session) -> dict:
    """מבטל את כל הבקשות הפתוחות של ההורה שהתיאור שלהן מתחיל ב-"[agent]".
    הרשימה לא כוללת תיאור, לכן נבדקים פרטי כל בקשה."""
    try:
        if (denied := _require_role(session, "Parent")):
            return denied
        mine = api.list_my_requests(session, status="open")
        if not mine.ok:
            return _from_api(mine)

        cancelled, failed = [], []
        for item in mine.data:
            details = api.get_request(session, item["id"])
            if not details.ok or not (details.data.get("description") or "").startswith(AGENT_MARK):
                continue
            result = api.cancel_request(session, item["id"])
            (cancelled if result.ok else failed).append(item["id"])

        message = f"בוטלו {len(cancelled)} בקשות של ה-agent."
        if failed:
            message += f" נכשלו: {failed}."
        return _result(not failed, message, {"cancelled": cancelled, "failed": failed})
    except Exception as error:
        logger.exception("cleanup_agent_requests failed")
        return _result(False, f"שגיאה לא צפויה: {error}")
