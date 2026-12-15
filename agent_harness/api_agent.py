# גרסה B: אותו agent, עם API ישיר של Gemini (google-genai) ובלי framework. את ה-harness כתבנו בעצמנו.
# כל חלק של ה-harness מסומן במספר:
#   1. סכמות הכלים  2. הלולאה  3. אישור אדם  4. היסטוריה וקיצוץ  5. טיפול בשגיאות  6. ספירת קריאות ו-tokens
# הרצה מהתיקייה הראשית של הפרויקט: python -m agent_harness.api_agent
# הזדהות: GEMINI_API_KEY מ-.env (מפתח חינמי). כל הודעה נשמרת כ-trace ב-LangSmith.
import json
import os
import sys
import time

from google import genai
from google.genai import errors, types
from langsmith import traceable

from agent_harness import common
from agent_harness.prompt import TOOL_DESCRIPTIONS, build_system_prompt
from core import tools
from core.api_client import Session

MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash")
HISTORY_LIMIT = 6              # כמה הודעות אחרונות נשמרות בין הודעות של המשתמש
RETRY_CODES = {429, 500, 503}  # עומס או מכסה לדקה: שווה לנסות שוב


# ---------- 1. סכמות הכלים (JSON schema) ----------
# ב-SDK הסכמה נבנתה מטיפוסי Python. כאן כותבים אותה בעצמנו.

STR, INT, NUM = {"type": "string"}, {"type": "integer"}, {"type": "number"}


def _schema(properties: dict, *required: str) -> dict:
    schema = {"type": "object", "properties": properties}
    if required:
        schema["required"] = list(required)
    return schema


REQUEST_ID = _schema({"request_id": INT}, "request_id")
SCHEMAS = {
    "search_docs": _schema({"question": STR}, "question"),
    "search_open_requests": _schema({"city": STR, "tag": STR, "min_rate": NUM}),
    "list_my_requests": _schema({"status": STR}),
    "get_request_details": REQUEST_ID,
    "create_request": _schema(
        {"start_time": STR, "end_time": STR, "city": STR, "street": STR, "house_number": STR,
         "children_count": INT, "hourly_rate": NUM, "tags": {"type": "array", "items": STR},
         "description": STR, "address_notes": STR},
        "start_time", "end_time", "city", "street", "house_number", "children_count", "hourly_rate"),
    "take_request": REQUEST_ID,
    "cancel_request": REQUEST_ID,
    "cancel_assignment": REQUEST_ID,
}
DECLARATIONS = [types.FunctionDeclaration(name=name, description=TOOL_DESCRIPTIONS[name],
                                          parameters_json_schema=schema)
                for name, schema in SCHEMAS.items()]


# ---------- 4. היסטוריה וקיצוץ ----------

def _user_text(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def _is_user_text(content: types.Content) -> bool:
    return content.role == "user" and any(part.text for part in content.parts or [])


def _trim(history: list[types.Content]) -> list[types.Content]:
    """שומר רק את 6 ההודעות האחרונות. אסור להתחיל באמצע קריאה לכלי (תשובת כלי בלי הקריאה שלה),
    אז מדלגים קדימה עד הודעת טקסט של המשתמש."""
    recent = history[-HISTORY_LIMIT:]
    while recent and not _is_user_text(recent[0]):
        recent = recent[1:]
    return recent


# ---------- 5. טיפול בשגיאות של המודל ----------

def _retry_delay(error: errors.APIError, attempt: int) -> float:
    """כמה לחכות לפני ניסיון חוזר: כמה שהשרת ביקש (RetryInfo בשגיאת 429), אחרת 5 ואז 10 שניות."""
    body = error.details if isinstance(error.details, dict) else {}
    for item in body.get("error", {}).get("details", []):
        if "retryDelay" in item:
            return float(item["retryDelay"].rstrip("s")) + 1
    return 5.0 * attempt


def _error_reply(error: errors.APIError) -> str:
    """הודעה למשתמש כשהמודל לא זמין. 429 עם המתנה של יותר מדקה = נגמרה המכסה היומית."""
    delay = _retry_delay(error, 1)
    if error.code == 429 and delay > 60:
        return f"נגמרה המכסה היומית של {MODEL}. היא מתחדשת בעוד כ-{delay / 3600:.0f} שעות."
    return f"המודל לא זמין כרגע ({error.code}). אפשר לנסות שוב בעוד רגע."


# ---------- ה-agent ----------

class ApiAgent:
    """agent עם harness שכתבנו בעצמנו: הלולאה, הפעלת הכלים, האישור, ההיסטוריה והספירה נמצאים כאן."""

    def __init__(self, session: Session, approve=common.approve_in_terminal, verbose: bool = True):
        self.session, self.approve, self.verbose = session, approve, verbose
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.config = types.GenerateContentConfig(
            system_instruction=build_system_prompt(session),
            tools=[types.Tool(function_declarations=DECLARATIONS)],
            # בלי הלולאה האוטומטית של google-genai: את הלולאה אנחנו כותבים
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        self.history: list[types.Content] = []  # השיחה. ב-SDK היא נשמרה בשבילנו

    # @traceable: כל הודעה היא trace אחד ב-LangSmith, ובתוכו כל קריאה למודל וכל כלי.
    # המודל, הכלים וה-trace לא מקבלים את ה-session כפרמטר, כך שהטוקן לא מגיע ל-trace.
    @traceable(name="api_agent", run_type="chain", tags=["agent_harness"])
    def ask(self, message: str) -> common.Turn:
        started = time.monotonic()
        turn = common.Turn(model=MODEL)
        turn.reply = self._loop(message, turn)
        turn.seconds = time.monotonic() - started
        if self.history[-1].role != "model":  # אחרי שגיאה: ההיסטוריה תמיד נגמרת בתשובה של המודל
            self.history.append(types.Content(role="model", parts=[types.Part.from_text(text=turn.reply)]))
        return turn

    # ---------- 2. הלולאה ----------

    def _loop(self, message: str, turn: common.Turn) -> str:
        """שולחים למודל, מקבלים function_call, מפעילים את הכלי, מחזירים לו את התוצאה, ושוב.
        עוצרים כשהמודל עונה בטקסט בלי לבקש כלי, או אחרי 8 סיבובים. מחזיר את התשובה הסופית."""
        self.history = _trim(self.history)  # 4. קיצוץ לפני כל הודעה חדשה
        self.history.append(_user_text(message))
        for _ in range(common.MAX_TURNS):
            try:
                response = self._generate(list(self.history))
            except errors.APIError as error:  # 5. המודל לא זמין גם אחרי ניסיונות חוזרים
                return _error_reply(error)
            self._count(turn, response)

            content = response.candidates[0].content if response.candidates else None
            if not content or not content.parts:
                return "המודל לא החזיר תשובה. אפשר לנסות שוב."
            self.history.append(content)  # כמו שהוא, כולל ה-thought signatures ש-Gemini צריך לקבל בחזרה
            if not response.function_calls:  # בלי בקשה לכלי - זו התשובה הסופית
                return response.text or ""
            # כל התוצאות חוזרות למודל בהודעה אחת, בתפקיד user
            results = [self._call_tool(call, turn) for call in response.function_calls]
            self.history.append(types.Content(role="user", parts=results))
        return f"עצרתי אחרי {common.MAX_TURNS} סיבובים בלי תשובה סופית."

    @traceable(name="gemini", run_type="llm")
    def _generate(self, contents: list[types.Content]) -> types.GenerateContentResponse:
        """קריאה אחת למודל. 5. שגיאה זמנית (עומס, מכסה לדקה): מנסים שוב, עד 3 פעמים."""
        for attempt in range(1, 4):
            try:
                return self.client.models.generate_content(model=MODEL, contents=contents, config=self.config)
            except errors.APIError as error:
                delay = _retry_delay(error, attempt)
                if error.code not in RETRY_CODES or attempt == 3 or delay > 60:
                    raise
                if self.verbose:
                    print(f"  [המתנה] המודל החזיר {error.code}, מנסה שוב בעוד {delay:.0f} שניות")
                time.sleep(delay)

    @staticmethod
    def _count(turn: common.Turn, response: types.GenerateContentResponse) -> None:
        """6. ספירה: כל קריאה למודל, והטוקנים שלה (טוקני "חשיבה" נספרים כיוצאים)."""
        turn.model_calls += 1
        turn.model = response.model_version or MODEL
        usage = response.usage_metadata
        if usage:
            turn.input_tokens += usage.prompt_token_count or 0
            turn.output_tokens += (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)

    # ---------- הפעלת הכלים ----------

    def _call_tool(self, call: types.FunctionCall, turn: common.Turn) -> types.Part:
        turn.tool_calls.append(call.name)
        if self.verbose:
            print(f"  [כלי] {call.name} {json.dumps(call.args, ensure_ascii=False)}")
        result = self._run_tool(call.name, call.args or {}, langsmith_extra={"name": call.name})
        return types.Part(function_response=types.FunctionResponse(id=call.id, name=call.name, response=result))

    @traceable(run_type="tool")
    def _run_tool(self, name: str, args: dict) -> dict:
        """מפעיל כלי מ-core. תמיד מחזיר תשובה למודל: {"output": ...} או {"error": ...}."""
        if name not in SCHEMAS:  # 5. המודל המציא כלי
            return {"error": f"אין כלי בשם {name}."}
        if name in common.ACTION_NAMES:  # 3. אישור אדם לפני כלי שמשנה נתונים
            ok, summary = common.describe_action(self.session, name, args)
            if not ok:  # הבדיקה בלי ביצוע נכשלה - אין מה לאשר. המודל מקבל את הסיבה
                return {"error": summary}
            if not self.approve(summary):
                return {"error": "המשתמש דחה את הפעולה."}
        fn = getattr(tools, name)
        try:  # 5. כלי שנכשל מחזיר שגיאה למודל ולא מפיל את התוכנית
            result = fn(**args) if name == "search_docs" else fn(self.session, **args)
        except Exception as error:  # למשל פרמטר חסר או מיותר (TypeError)
            return {"error": f"הכלי נכשל: {error}"}
        return {"output": result} if result["ok"] else {"error": result["message"]}


# ---------- צ'אט בטרמינל ----------

def chat(session: Session) -> None:
    agent = ApiAgent(session)
    print("כתבו 'יציאה' כדי לסיים.")
    while True:
        message = input("\nאתם: ").strip()
        if message in common.EXIT_WORDS:
            break
        if message:
            turn = agent.ask(message)
            print(f"\nagent: {turn.reply}\n{turn.stats()}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    session = common.login()
    if session is None:
        return
    try:
        chat(session)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        common.cleanup(session)


if __name__ == "__main__":
    main()
