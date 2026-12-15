# קוד משותף לשתי הגרסאות שאינו ה-harness: התחברות, תיאור פעולה לפני אישור, אישור בטרמינל וסיכום סיבוב.
# כך ההבדל בין sdk_agent.py ל-api_agent.py הוא רק ה-harness עצמו.
from dataclasses import dataclass, field
from datetime import datetime

from core import api_client, rules, tools
from core.api_client import Session

READ_NAMES = [f.__name__ for f in tools.READ_TOOLS]      # רצים בלי אישור
ACTION_NAMES = [f.__name__ for f in tools.ACTION_TOOLS]  # משנים נתונים - רק אחרי אישור אדם
MAX_TURNS = 8  # מקסימום סיבובים (קריאות למודל) להודעה אחת, בשתי הגרסאות
EXIT_WORDS = {"יציאה", "exit", "quit"}

ACTION_TITLES = {"create_request": "פרסום בקשת שמרטפות", "take_request": "תפיסת בקשה",
                 "cancel_request": "ביטול בקשה", "cancel_assignment": "ביטול שיבוץ לבקשה"}


@dataclass
class Turn:
    """תוצאה של הודעה אחת: התשובה, וכמה עבודה נעשתה בדרך (בשביל ההשוואה)."""
    reply: str = ""
    model: str = ""
    model_calls: int = 0
    tool_calls: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def stats(self) -> str:
        used = ", ".join(self.tool_calls) or "בלי כלים"
        return (f"[{self.model} | {self.model_calls} קריאות למודל | כלים: {used} | "
                f"{self.input_tokens:,} טוקנים נכנסים, {self.output_tokens:,} יוצאים | {self.seconds:.1f} שניות]")


def login() -> Session | None:
    """בחירת משתמש דמו (הורה או שמרטפית) והתחברות לשרת BabyLink."""
    print("עם איזה משתמש דמו להתחבר?\n1. הורה\n2. שמרטפית")
    choice = ""
    while choice not in ("1", "2"):
        choice = input("> ").strip()
    result = api_client.login_agent("parent" if choice == "1" else "sitter")
    print(result.message)
    return result.data if result.ok else None


def describe_action(session: Session, name: str, args: dict) -> tuple[bool, str]:
    """בדיקה בלי ביצוע (dry_run=True) ותיאור קריא של מה שעומד לקרות, לפני שמבקשים אישור.
    מחזיר (False, הסיבה) אם הפעולה לא תקינה - ואז אין מה לשאול את המשתמש."""
    try:
        check = getattr(tools, name)(session, **args, dry_run=True)
        if not check["ok"]:
            return False, check["message"]
        return True, _summary(name, check["data"])
    except Exception as error:  # למשל פרמטר חסר או מיותר (TypeError)
        return False, f"לא ניתן לבדוק את הפעולה: {error}"


def _summary(name: str, d: dict) -> str:
    if name == "create_request":  # תצוגה מקדימה של בקשה חדשה
        times = d["start_time"], d["end_time"]
        place, kids, rate = f"{d['street']} {d['house_number']}, {d['city']}", d["children_count"], d["hourly_rate"]
    else:  # פרטי בקשה קיימת מהשרת
        times = d["startLocal"], d["endLocal"]
        place, kids, rate = f"{d['street']} {d['houseNumber']}, {d['city']}", d["childrenCount"], d["hourlyRate"]
    start, end = (rules.as_utc(datetime.fromisoformat(t)).astimezone(rules.LOCAL_TZ) for t in times)
    hours = (end - start).total_seconds() / 3600
    lines = [ACTION_TITLES[name] + (f" {d['id']}" if "id" in d else ""),
             f"  מועד: {start:%d/%m/%Y %H:%M}–{end:%H:%M}",
             f"  כתובת: {place}",
             f"  ילדים: {kids} | {rate:g} ₪ לשעה × {hours:g} שעות = {rate * hours:g} ₪"]
    return "\n".join(lines + [f"  ⚠ {w}" for w in d.get("warnings", [])])


def approve_in_terminal(summary: str) -> bool:
    """אישור אדם: מציג מה עומד לקרות ושואל y/n."""
    print(f"\n--- ה-agent מבקש לבצע ---\n{summary}")
    return input("לאשר? (y/n) ").strip().lower() in {"y", "yes", "כן"}


def cleanup(session: Session) -> None:
    """ביציאה: ביטול הבקשות שה-agent פרסם (רק להורה - שמרטפית לא מפרסמת)."""
    if session.is_parent:
        print(tools.cleanup_agent_requests(session)["message"])
