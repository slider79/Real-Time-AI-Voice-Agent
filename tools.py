"""Tools the voice agent can call.

Kept dependency-free and local so the "can call tools when needed" feature
works offline and needs no extra API keys. Each tool has a JSON schema (sent
to the LLM) and a Python implementation.
"""

from __future__ import annotations

import ast
import datetime as _dt
import operator


class ToolError(RuntimeError):
    """Raised when a tool cannot complete; the message goes back to the model."""


# ---------------------------------------------------------------------------
# Tool: current date and time
# ---------------------------------------------------------------------------

GET_TIME_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_current_datetime",
        "description": (
            "Get the current date and time. Call this whenever the user asks "
            "what time or day it is, or needs today's date."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}


def get_current_datetime() -> dict:
    now = _dt.datetime.now()
    return {
        "date": now.strftime("%A, %d %B %Y"),
        "time": now.strftime("%I:%M %p"),
        "iso": now.isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Tool: calculator
# ---------------------------------------------------------------------------

CALCULATE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": (
            "Evaluate an arithmetic expression and return the result. Use this "
            "for any calculation, such as percentages, sums, or products. "
            "Supports + - * / // % ** and parentheses."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The arithmetic expression, e.g. '15% of 240' as '0.15 * 240'.",
                }
            },
            "required": ["expression"],
        },
    },
}

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    """Evaluate an arithmetic AST node, rejecting anything but numbers and math.

    Using ast instead of eval() means a malicious or accidental expression
    (attribute access, function calls, names) is refused rather than executed.
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ToolError("Only numbers are allowed.")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ToolError("That is not a supported arithmetic expression.")


def calculate(expression: str) -> dict:
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree.body)
    except ToolError:
        raise
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError) as exc:
        raise ToolError(f"Could not evaluate '{expression}': {exc}") from None
    # Present whole numbers without a trailing .0 for cleaner speech.
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return {"expression": expression, "result": result}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [GET_TIME_SCHEMA, CALCULATE_SCHEMA]

TOOL_IMPLS = {
    "get_current_datetime": get_current_datetime,
    "calculate": calculate,
}
