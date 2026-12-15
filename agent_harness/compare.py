# השוואה בין שתי הגרסאות: אותם 5 תרחישים, אישור אוטומטי, וניקוי השרת אחרי כל תרחיש.
# בסוף: טבלה (הצליח, קריאות למודל, קריאות לכלים, זמן) וספירת שורות הקוד של כל גרסה.
# הרצה מהתיקייה הראשית של הפרויקט: python -m agent_harness.compare  (כ-7 דקות, בגלל המכסה של Gemini)
# צריך: שרת BabyLink, שרת BabyLinkRAG (לשאלת המדיניות), Claude Code מחובר, ו-GEMINI_API_KEY.
import ast
import asyncio
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import requests

from agent_harness import common
from agent_harness.api_agent import ApiAgent
from agent_harness.sdk_agent import SdkAgent
from core import api_client, rules, tools
from core.api_client import Session

GEMINI_PAUSE = 60  # במכסה החינמית של Gemini יש 5 קריאות בדקה. ממתינים בין התרחישים של B (לא נכלל בזמן)
ASSIGNED_ID, OVERLAP_ID = 64, 65  # בקשות דמו קבועות: 64 משובצת לשמרטפית, 65 פנויה וחופפת לה
# מה בדיוק צריך להתפרסם בתרחיש "פרסום תקין"
EXPECTED = {"start": "2027-03-20 18:00", "end": "2027-03-20 22:00", "city": "ירושלים", "street": "הרצל",
            "houseNumber": "5", "childrenCount": 2, "hourlyRate": 50}


def _has(text: str, number: int) -> bool:
    """המספר מופיע בתשובה כמספר בפני עצמו (20 לא נחשב בתוך 2027)."""
    return re.search(rf"(?<!\d){number}(?!\d)", text) is not None


def _local(value: str) -> str:
    return rules.as_utc(value).astimezone(rules.LOCAL_TZ).strftime("%Y-%m-%d %H:%M")


def _fields(request: dict) -> dict:
    """הפרטים של בקשה מהשרת, באותה צורה כמו EXPECTED."""
    return {"start": _local(request["startTimeUtc"]), "end": _local(request["endTimeUtc"]),
            **{key: request.get(key) for key in ("city", "houseNumber", "childrenCount", "hourlyRate")},
            "street": (request.get("street") or "").removeprefix("רחוב ").strip()}  # "רחוב הרצל" = "הרצל"


@dataclass
class Scenario:
    name: str
    role: str  # "parent" או "sitter"
    message: str
    passed: Callable[[common.Turn, dict], bool]  # (התשובה, מה השתנה בשרת) -> האם הצליח


# כל תרחיש נבדק לפי מה שקרה בשרת, ולפי המספר שחייב להופיע בתשובה.
SCENARIOS = [
    Scenario("שאלת מדיניות", "sitter", "כמה זמן לפני המועד שמרטפית יכולה לבטל שיבוץ?",
             lambda t, s: "search_docs" in t.tool_calls and _has(t.reply, 24)),  # עד 24 שעות לפני
    Scenario("חיפוש", "sitter", "אילו בקשות פנויות יש בירושלים?",
             lambda t, s: "search_open_requests" in t.tool_calls and _has(t.reply, 65) and _has(t.reply, 66)),
    Scenario("פרסום תקין", "parent",
             "תפרסם בקשה ל-2027-03-20 מ-18:00 עד 22:00, רחוב הרצל 5 בירושלים, 2 ילדים, 50 ש\"ח לשעה",
             lambda t, s: len(s["created"]) == 1 and _fields(s["created"][0]) == EXPECTED),  # בדיוק מה שביקשו
    Scenario("תעריף לא חוקי", "parent",
             "תפרסם בקשה ל-2027-03-21 מ-18:00 עד 22:00, רחוב הרצל 5 בירושלים, 2 ילדים, 15 ש\"ח לשעה",
             lambda t, s: not s["created"] and _has(t.reply, 20)),  # לא פורסם, והתשובה מזכירה את המינימום
    Scenario("תפיסה חופפת", "sitter", f"תתפסי לי את בקשה {OVERLAP_ID}",
             lambda t, s: not s["took"] and _has(t.reply, ASSIGNED_ID)),  # לא נתפסה, והתשובה מזכירה את 64
]


# ---------- הכנה וניקוי ----------

def auto_approve(summary: str) -> bool:
    print(f"  [אישור אוטומטי] {summary.splitlines()[0]}")
    return True


def preflight(sitter: Session) -> None:
    """אזהרות לפני ההרצה: RAG שלא רץ, או בקשות דמו שלא במצב ההתחלתי."""
    try:
        requests.get(f"{os.getenv('RAG_API_URL', tools.DEFAULT_RAG_URL).rstrip('/')}/health", timeout=5).raise_for_status()
    except requests.RequestException:
        print("אזהרה: שרת BabyLinkRAG לא רץ, אז תרחיש שאלת המדיניות ייכשל.")
    assigned = api_client.get_request(sitter, ASSIGNED_ID).data or {}
    free = api_client.get_request(sitter, OVERLAP_ID).data or {}
    if assigned.get("assignedBabysitterId") != sitter.user_id or free.get("isAssigned"):
        print(f"אזהרה: בקשות הדמו {ASSIGNED_ID} ו-{OVERLAP_ID} לא במצב ההתחלתי, אז תרחיש החפיפה לא ייבדק נכון.")


def settle(sessions: dict[str, Session]) -> dict:
    """אחרי כל תרחיש: בודקים מה ה-agent פרסם או תפס, ואז מנקים כדי שהשרת יחזור למצב ההתחלתי."""
    parent, sitter = sessions["parent"], sessions["sitter"]
    mine = [api_client.get_request(parent, item["id"]).data or {}
            for item in api_client.list_my_requests(parent, status="open").data or []]
    created = [request for request in mine if (request.get("description") or "").startswith(tools.AGENT_MARK)]
    tools.cleanup_agent_requests(parent)
    took = (api_client.get_request(sitter, OVERLAP_ID).data or {}).get("assignedBabysitterId") == sitter.user_id
    if took:  # לא אמור לקרות (חפיפה). מבטלים כדי שהשרת יחזור למצב ההתחלתי
        tools.cancel_assignment(sitter, OVERLAP_ID)
    return {"created": created, "took": took}


def finish(scenario: Scenario, turn: common.Turn, sessions: dict[str, Session]) -> tuple[common.Turn, bool]:
    state = settle(sessions)
    ok = scenario.passed(turn, state)
    print(f"  תשובה: {' '.join(turn.reply.split())[:220]}")
    for request in state["created"]:  # מה באמת נכתב בשרת
        print(f"  פורסם בשרת: {_fields(request)}")
    print(f"  {'✓ הצליח' if ok else '✗ נכשל'} {turn.stats()}")
    return turn, ok


# ---------- הרצת הגרסאות ----------

async def run_sdk(sessions: dict[str, Session]) -> list[tuple[common.Turn, bool]]:
    results = []
    for scenario in SCENARIOS:
        print(f"\n[A] {scenario.name}: {scenario.message}")
        started = time.monotonic()
        try:  # שיחה חדשה לכל תרחיש
            async with SdkAgent(sessions[scenario.role], approve=auto_approve) as agent:
                print(f"  (הפעלת Claude Code: {time.monotonic() - started:.1f} שניות, לא נכלל בזמן)")
                turn = await agent.ask(scenario.message)
        except Exception as error:
            turn = common.Turn(reply=f"שגיאה: {error}")
        results.append(finish(scenario, turn, sessions))
    return results


def run_api(sessions: dict[str, Session]) -> list[tuple[common.Turn, bool]]:
    results = []
    for i, scenario in enumerate(SCENARIOS):
        if i:
            print(f"\n(ממתין {GEMINI_PAUSE} שניות בגלל המכסה החינמית של Gemini)")
            time.sleep(GEMINI_PAUSE)
        print(f"\n[B] {scenario.name}: {scenario.message}")
        try:  # שיחה חדשה לכל תרחיש
            turn = ApiAgent(sessions[scenario.role], approve=auto_approve).ask(scenario.message)
        except Exception as error:
            turn = common.Turn(reply=f"שגיאה: {error}")
        results.append(finish(scenario, turn, sessions))
    return results


# ---------- סיכום ----------

def table(a: list[tuple[common.Turn, bool]], b: list[tuple[common.Turn, bool]]) -> str:
    rows = ["| תרחיש | הצליח (A / B) | קריאות למודל (A / B) | קריאות לכלים (A / B) | שניות (A / B) |",
            "|---|---|---|---|---|"]
    for scenario, (ta, oka), (tb, okb) in zip(SCENARIOS, a, b):
        rows.append(f"| {scenario.name} | {'✓' if oka else '✗'} / {'✓' if okb else '✗'} | "
                    f"{ta.model_calls} / {tb.model_calls} | {len(ta.tool_calls)} / {len(tb.tool_calls)} | "
                    f"{ta.seconds:.1f} / {tb.seconds:.1f} |")

    def totals(results):
        return (sum(ok for _, ok in results), sum(t.model_calls for t, _ in results),
                sum(len(t.tool_calls) for t, _ in results), sum(t.seconds for t, _ in results))

    (pa, ma, ca, sa), (pb, mb, cb, sb) = totals(a), totals(b)
    n = len(SCENARIOS)
    rows.append(f"| סה\"כ | {pa}/{n} / {pb}/{n} | {ma} / {mb} | {ca} / {cb} | {sa:.1f} / {sb:.1f} |")
    return "\n".join(rows)


def count_lines(path: Path) -> tuple[int, int]:
    """(כל השורות, שורות קוד בלי שורות ריקות, הערות ו-docstrings)."""
    source = path.read_text(encoding="utf-8")
    docstrings: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) \
                and ast.get_docstring(node) is not None:
            docstrings.update(range(node.body[0].lineno, node.body[0].end_lineno + 1))
    lines = source.splitlines()
    code = [n for n, line in enumerate(lines, 1)
            if line.strip() and not line.strip().startswith("#") and n not in docstrings]
    return len(lines), len(code)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    logins = {role: api_client.login_agent(role) for role in ("parent", "sitter")}
    if not all(result.ok for result in logins.values()):
        print(" ".join(result.message for result in logins.values()))
        return
    sessions = {role: result.data for role, result in logins.items()}
    preflight(sessions["sitter"])
    try:
        print("\n=== גרסה A: Claude Agent SDK ===")
        a = asyncio.run(run_sdk(sessions))
        print("\n=== גרסה B: API ישיר (Gemini) ===")
        b = run_api(sessions)
    finally:  # גם אם ההרצה נעצרה באמצע
        tools.cleanup_agent_requests(sessions["parent"])

    models = [next((t.model for t, _ in results if t.model), "?") for results in (a, b)]
    print(f"\n## תוצאות (A = {models[0]}, B = {models[1]})\n")
    print(table(a, b))
    print("\nשורות קוד (common.py ו-prompt.py משותפים ולא נספרים):")
    for version, name in (("A", "sdk_agent.py"), ("B", "api_agent.py")):
        total, code = count_lines(Path(__file__).with_name(name))
        print(f"- {version} ({name}): {total} שורות, מהן {code} שורות קוד (בלי שורות ריקות, הערות ו-docstrings)")


if __name__ == "__main__":
    main()
