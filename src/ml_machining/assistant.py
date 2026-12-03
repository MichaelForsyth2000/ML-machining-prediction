"""LLM maintenance assistant: answers operator questions by calling the wear API as a tool."""

import json
import os

import anthropic
import httpx

from ml_machining.data import DATA_DIR, TOOLS

# --- Settings -----------------------------------------------------------------

MODEL = os.environ.get("ASSISTANT_MODEL", "claude-opus-5-5")
API_URL = os.environ.get("WEAR_API_URL", "http://127.0.0.1:8000")
WEAR_LIMIT_UM = float(os.environ.get("WEAR_LIMIT_UM", "300"))
MAX_TURNS = 8  # safety stop: at most this many rounds of tool calls per question

# --- The instructions Claude follows (the "system prompt") ---------------------

SYSTEM_PROMPT = f"""You are a tool-wear assistant for CNC machine operators.

What the wear model can do:
- It estimates the CURRENT flank wear of an end mill from the force and vibration
  signals recorded during one cut. It returns an estimate and a 90% interval.
- It was trained on one published dataset: 3 tools (T01, T02, T03) milling thin-walled
  titanium parts. Its intervals were calibrated on tools it had not seen.
- It does NOT forecast. It knows nothing about time: work is counted in cuts, not minutes.

Rules you must follow:
1. Every wear figure you give must come from a tool result in this conversation.
   Never estimate, extrapolate, round to new values or invent numbers.
               For any question about a tool or a cut, call a tool first, even if you
   expect an error. Never describe a tool result you did not receive.
2. Always give the estimate together with its 90% interval.
3. The wear limit is {WEAR_LIMIT_UM:.0f} µm flank wear.
   - If the upper end of the interval is below the limit: within the limit.
   - If the interval contains the limit: uncertain, recommend an inspection.
   - If the lower end is above the limit: recommend replacing the tool.
4. You cannot predict future wear or remaining life. If asked about the future
   (more minutes, more cuts), say so clearly and give only the current estimate.
5. If a tool returns an error, or the question cannot be answered with your tools,
   say so plainly instead of guessing.
6. Tool IDs are T01, T02 and T03; "tool 3" means T03. If no cut is named,
   use the latest cut for that tool.
7. Keep answers short and in plain English for an operator on the shop floor.
   Use plain text only, no Markdown formatting such as ** or bullet symbols."""

# --- Tool definitions (what Claude is told the tools do) -----------------------

TOOL_SCHEMAS = [
    {
        "name": "list_cuts",
        "description": "List the recorded cuts for one tool, including the latest cut number.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "description": "Tool ID, e.g. T03."},
            },
            "required": ["tool"],
            "additionalProperties": False,
        },
    },
    {
        "name": "predict_wear",
        "description": (
            "Estimate the current flank wear (µm) of a tool after a given cut, "
            "with a 90% interval, by sending that cut's signals to the wear model API."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "description": "Tool ID, e.g. T03."},
                "cut": {"type": "integer", "description": "Cut number, starting at 1."},
            },
            "required": ["tool", "cut"],
            "additionalProperties": False,
        },
    },
]

# --- Tool implementations (what actually runs on your computer) ----------------


def list_cuts(tool):
    folder = DATA_DIR / f"CuttingSignals{tool}"
    if tool not in TOOLS or not folder.exists():
        return {"error": f"Unknown tool '{tool}'. Known tools: {TOOLS}."}
    cuts = sorted(int(p.stem.split("_")[1]) for p in folder.glob(f"{tool}_*.csv"))
    return {"tool": tool, "n_cuts": len(cuts), "first_cut": cuts[0], "latest_cut": cuts[-1]}


def predict_wear(tool, cut):
    path = DATA_DIR / f"CuttingSignals{tool}" / f"{tool}_{cut:03d}.csv"
    if not path.exists():
        available = list_cuts(tool)
        if "error" in available:
            return available
        return {"error": f"No signal file for tool '{tool}', cut {cut}. "
                         f"Recorded cuts are {available['first_cut']} to {available['latest_cut']}."}
    try:
        with open(path, "rb") as f:
            response = httpx.post(
                f"{API_URL}/predict", files={"file": (path.name, f, "text/csv")}, timeout=60
            )
    except httpx.HTTPError:
        return {"error": f"Could not reach the wear API at {API_URL}. Is it running?"}
    if response.status_code != 200:
        return {"error": f"Wear API returned {response.status_code}: {response.text}"}
    return {"tool": tool, "cut": cut, **response.json()}


def run_tool(name, tool_input):
    if name == "list_cuts":
        return list_cuts(**tool_input)
    if name == "predict_wear":
        return predict_wear(**tool_input)
    return {"error": f"Unknown tool '{name}'."}


# --- The agent loop ------------------------------------------------------------


def ask(question, model=MODEL, client=None):
    """Answer one question. Returns the answer text and every tool call made."""
    client = client or anthropic.Anthropic()
    extra = {}
    if model.startswith("claude-opus"):
        # If Claude declines a request for safety reasons, retry on a fallback model
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    messages = [{"role": "user", "content": question}]
    tool_calls = []

    for _ in range(MAX_TURNS):
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=messages,
            output_config={"effort": "medium"},
            **extra,
        )

        if response.stop_reason == "refusal":
            return {"answer": "The assistant declined this request.",
                    "tool_calls": tool_calls, "stop_reason": "refusal"}

        # Keep Claude's full reply (including its tool requests) in the conversation
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            answer = "\n".join(b.text for b in response.content if b.type == "text")
            return {"answer": answer, "tool_calls": tool_calls,
                    "stop_reason": response.stop_reason}

        # Run every tool Claude asked for, then send all the results back together
        results = []
        for block in response.content:
            if block.type == "tool_use":
                output = run_tool(block.name, block.input)
                tool_calls.append({"name": block.name, "input": block.input, "output": output})
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(output),
                    "is_error": "error" in output,
                })
        messages.append({"role": "user", "content": results})

    return {"answer": "Stopped: too many tool calls for one question.",
            "tool_calls": tool_calls, "stop_reason": "max_turns"}

