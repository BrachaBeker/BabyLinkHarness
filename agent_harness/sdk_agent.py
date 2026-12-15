# גרסה A: ה-harness הוא Claude Agent SDK (זה Claude Code, כספרייה).
# ה-SDK מריץ בשבילנו את הלולאה, מפעיל את הכלים, זוכר את השיחה ומנהל הרשאות.
# אנחנו כותבים רק: עטיפה של הכלים מ-core, callback לאישור אדם, וצ'אט.
# הרצה מהתיקייה הראשית של הפרויקט: python -m agent_harness.sdk_agent
# הזדהות: ההתחברות של Claude Code (מנוי Pro), בלי מפתח API.
import os

os.environ.pop("ANTHROPIC_API_KEY", None)  # שמפתח API לא יקבל עדיפות על ההתחברות של Claude Code

import asyncio
import json
import sys
import warnings
from typing import NotRequired, TypedDict

from claude_agent_sdk import (AssistantMessage, CanUseToolShadowedWarning, ClaudeAgentOptions,
                              ClaudeSDKClient, McpSdkServerConfig, PermissionResult,
                              PermissionResultAllow, PermissionResultDeny, ResultMessage, SdkMcpTool,
                              ToolPermissionContext, ToolUseBlock, create_sdk_mcp_server, tool)

from agent_harness import common
from agent_harness.prompt import TOOL_DESCRIPTIONS, build_system_prompt
from core import tools
from core.api_client import Session

SERVER = "babylink"
PREFIX = f"mcp__{SERVER}__"  # כך Claude Code קורא לכלים של שרת MCP: mcp__<שרת>__<כלי>

# כלי הקריאה מאושרים מראש ב-allowed_tools, וה-callback מיועד רק לכלי הפעולה. זה מכוון, אז בלי האזהרה.
warnings.filterwarnings("ignore", category=CanUseToolShadowedWarning)


# ---------- סכמות הכלים ----------
# כותבים טיפוסי Python, וה-SDK הופך אותם ל-JSON schema ובודק את הקלט של המודל לפני שהכלי רץ.

class SearchArgs(TypedDict, total=False):  # total=False: כל השדות אופציונליים
    city: str
    tag: str
    min_rate: float


class MyRequestsArgs(TypedDict, total=False):
    status: str


class CreateArgs(TypedDict):
    start_time: str
    end_time: str
    city: str
    street: str
    house_number: str
    children_count: int
    hourly_rate: float
    tags: NotRequired[list[str]]
    description: NotRequired[str]
    address_notes: NotRequired[str]


SCHEMAS = {
    "search_docs": {"question": str},
    "search_open_requests": SearchArgs,
    "list_my_requests": MyRequestsArgs,
    "get_request_details": {"request_id": int},
    "create_request": CreateArgs,
    "take_request": {"request_id": int},
    "cancel_request": {"request_id": int},
    "cancel_assignment": {"request_id": int},
}


# ---------- הכלים: שרת MCP פנימי ----------

def _wrap(session: Session, name: str, schema) -> SdkMcpTool:
    """עוטף כלי מ-core ככלי של ה-SDK. ה-session (עם הטוקן) נלקח מה-closure - המודל לא רואה אותו."""
    fn = getattr(tools, name)
    first = () if name == "search_docs" else (session,)  # search_docs לא צריך התחברות

    @tool(name, TOOL_DESCRIPTIONS[name], schema)
    async def handler(args: dict) -> dict:
        # הכלים ב-core סינכרוניים (requests), אז מריצים אותם ב-thread כדי לא לחסום את לולאת ה-async
        result = await asyncio.to_thread(fn, *first, **args)
        text = json.dumps(result, ensure_ascii=False, default=str)
        return {"content": [{"type": "text", "text": text}], "is_error": not result["ok"]}

    return handler


def build_server(session: Session) -> McpSdkServerConfig:
    """שרת MCP שרץ בתוך התהליך שלנו. Claude Code רואה ממנו רק את השמות, התיאורים והסכמות."""
    return create_sdk_mcp_server(SERVER, tools=[_wrap(session, name, schema) for name, schema in SCHEMAS.items()])


# ---------- ה-agent ----------

class SdkAgent:
    """agent עם שיחה מתמשכת. ClaudeSDKClient מחזיק תהליך של Claude Code שזוכר את כל השיחה."""

    def __init__(self, session: Session, approve=common.approve_in_terminal, verbose: bool = True):
        self.session, self.approve, self.verbose = session, approve, verbose
        self.client = ClaudeSDKClient(ClaudeAgentOptions(
            system_prompt=build_system_prompt(session),
            mcp_servers={SERVER: build_server(session)},
            tools=[],                    # בלי הכלים המובנים של Claude Code (קבצים, Bash, אינטרנט)
            allowed_tools=[PREFIX + n for n in common.READ_NAMES],  # כלי קריאה: רצים בלי לשאול
            can_use_tool=self._can_use_tool,  # כל כלי אחר (כלי הפעולה) עובר כאן לפני שהוא רץ
            setting_sources=[],          # לא לטעון מהמחשב הגדרות, CLAUDE.md ופלאגינים של Claude Code
            strict_mcp_config=True,      # רק שרת ה-MCP שלנו
            max_turns=common.MAX_TURNS,  # מקסימום סיבובים להודעה אחת
        ))

    async def __aenter__(self) -> "SdkAgent":
        await self.client.connect()  # מפעיל את Claude Code כתהליך בן
        return self

    async def __aexit__(self, *exc) -> None:
        await self.client.disconnect()

    async def _can_use_tool(self, tool_name: str, tool_input: dict,
                            context: ToolPermissionContext) -> PermissionResult:
        """אישור אדם. ה-SDK קורא לזה לפני כל כלי שלא אושר מראש, והכלי מחכה לתשובה."""
        name = tool_name.removeprefix(PREFIX)
        if name not in common.ACTION_NAMES:  # לא אמור לקרות (אין כלים אחרים) - הגנה נוספת
            return PermissionResultDeny(message=f"הכלי {tool_name} לא מותר.")
        ok, summary = await asyncio.to_thread(common.describe_action, self.session, name, tool_input)
        if not ok:  # הבדיקה בלי ביצוע נכשלה - אין מה לאשר. המודל מקבל את הסיבה ויכול לשאול את המשתמש
            return PermissionResultDeny(message=summary)
        # approve שואל בטרמינל (input) וחוסם את הלולאה. זה בסדר: Claude Code ממילא מחכה לתשובה
        if self.approve(summary):
            return PermissionResultAllow()
        return PermissionResultDeny(message="המשתמש דחה את הפעולה.")

    async def ask(self, message: str) -> common.Turn:
        """הודעה אחת. ה-SDK מריץ את כל הלולאה (מודל -> כלי -> מודל...) ואנחנו רק מאזינים להודעות."""
        await self.client.query(message)
        turn = common.Turn()
        async for msg in self.client.receive_response():
            if isinstance(msg, AssistantMessage):
                turn.model = msg.model
                for block in msg.content:
                    if isinstance(block, ToolUseBlock):
                        turn.tool_calls.append(block.name.removeprefix(PREFIX))
                        if self.verbose:
                            print(f"  [כלי] {turn.tool_calls[-1]} {json.dumps(block.input, ensure_ascii=False)}")
            elif isinstance(msg, ResultMessage):  # סוף הסיבוב. ה-SDK כבר ספר בשבילנו קריאות, זמן ו-tokens
                turn.reply = msg.result or f"לא הצלחתי לסיים ({msg.subtype})."
                turn.model_calls = msg.num_turns
                turn.seconds = msg.duration_ms / 1000
                usage = msg.usage or {}
                turn.input_tokens = sum(usage.get(k) or 0 for k in (
                    "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
                turn.output_tokens = usage.get("output_tokens") or 0
        return turn


# ---------- צ'אט בטרמינל ----------

async def chat(session: Session) -> None:
    async with SdkAgent(session) as agent:
        print("כתבו 'יציאה' כדי לסיים.")
        while True:
            message = input("\nאתם: ").strip()
            if message in common.EXIT_WORDS:
                break
            if message:
                turn = await agent.ask(message)  # ההמשך של השיחה נשמר ב-SDK, לא אצלנו
                print(f"\nagent: {turn.reply}\n{turn.stats()}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    session = common.login()
    if session is None:
        return
    try:
        asyncio.run(chat(session))
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        common.cleanup(session)


if __name__ == "__main__":
    main()
