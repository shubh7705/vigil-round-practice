import ast
import functools
import ipaddress
import logging
import operator
import time
from typing import Any, Callable

from langchain.tools import tool

logger = logging.getLogger("cyber_agent.tools")

# Sample databases
suspicious_ips: dict[str, str] = {
    "192.0.2.10": "Brute force activity",
    "198.51.100.25": "Suspicious scanning",
    "203.0.113.15": "Malicious traffic",
}

logs: list[dict[str, str]] = [
    {"ip": "192.0.2.10", "status": "failed"},
    {"ip": "192.0.2.10", "status": "failed"},
    {"ip": "192.0.2.10", "status": "failed"},
    {"ip": "192.0.2.10", "status": "failed"},
    {"ip": "192.0.2.20", "status": "success"},
    {"ip": "192.0.2.30", "status": "failed"},
]

knowledge_base: dict[str, dict[str, str]] = {
    "sql injection": {
        "description": "Injection of malicious SQL commands.",
        "prevention": "Use parameterized queries.",
    },
    "xss": {
        "description": "Injection of malicious client-side scripts.",
        "prevention": "Use output encoding and input sanitization.",
    },
    "brute force": {
        "description": "Repeated attempts to guess credentials.",
        "prevention": "Use rate limiting and MFA.",
    },
}

_ALLOWED_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST) -> float:
    """Safely evaluate an arithmetic AST node without executing arbitrary code."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return _ALLOWED_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero is not allowed.")
        return _ALLOWED_BIN_OPS[type(node.op)](left, right)
    raise ValueError("Unsupported or unsafe arithmetic expression.")


def log_tool_execution(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator to log tool invocations and execution latency."""
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info("Tool '%s' succeeded in %.2f ms", func.__name__, elapsed_ms)
            return result
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error("Tool '%s' failed in %.2f ms: %s", func.__name__, elapsed_ms, exc)
            raise

    return wrapper


@tool
@log_tool_execution
def calculator(expression: str) -> str:
    """
    Perform basic arithmetic operations safely on a mathematical expression.
    Supports +, -, *, /, //, %, and ** with numbers and parentheses.

    Args:
        expression: Arithmetic expression to evaluate, e.g. '245 * 18' or '100 / 4'.
    """
    cleaned = expression.strip()
    if not cleaned:
        return "Error: Empty arithmetic expression."

    try:
        parsed = ast.parse(cleaned, mode="eval")
        result = _eval_ast_node(parsed)
    except ZeroDivisionError:
        return "Error: Division by zero is not allowed."
    except (SyntaxError, ValueError, TypeError, OverflowError) as exc:
        return f"Error: Invalid calculator input ({exc})."

    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


@tool
@log_tool_execution
def check_ip(ip_address: str) -> str:
    """
    Check an IP address against the database of known suspicious IP addresses.

    Args:
        ip_address: The IPv4 or IPv6 address to check (e.g., '192.0.2.10').
    """
    cleaned = ip_address.strip()
    try:
        ipaddress.ip_address(cleaned)
    except ValueError:
        return f"Validation error: '{cleaned}' is not a valid IP address."

    if cleaned in suspicious_ips:
        return f"IP {cleaned} is flagged as suspicious: {suspicious_ips[cleaned]}."
    return f"IP {cleaned} is not listed in the suspicious IP database."


@tool
@log_tool_execution
def analyze_logs(threshold: int = 3) -> str:
    """
    Analyze authentication logs and identify IP addresses with repeated failed login attempts.
    An IP is considered suspicious when it has `threshold` or more failed attempts (default 3).

    Args:
        threshold: Minimum number of failed login attempts to flag an IP as suspicious (default: 3).
    """
    if threshold < 1:
        return "Validation error: threshold must be at least 1."

    failed_counts: dict[str, int] = {}
    for entry in logs:
        if entry.get("status") == "failed":
            ip = entry.get("ip", "unknown")
            failed_counts[ip] = failed_counts.get(ip, 0) + 1

    flagged = {ip: count for ip, count in failed_counts.items() if count >= threshold}
    if not flagged:
        return f"No IP addresses reached the threshold of {threshold} failed login attempts."

    flagged_lines = [
        f"- {ip}: {count} failed login attempts (suspicious)"
        for ip, count in flagged.items()
    ]
    other_lines = [
        f"- {ip}: {count} failed login attempt(s) (below threshold)"
        for ip, count in failed_counts.items()
        if ip not in flagged
    ]
    summary = ["Authentication log analysis:", *flagged_lines]
    if other_lines:
        summary.extend(["Other failed attempts:", *other_lines])
    return "\n".join(summary)


@tool
@log_tool_execution
def security_lookup(topic: str) -> str:
    """
    Retrieve information about cybersecurity threats and prevention techniques
    from the security knowledge base.

    Args:
        topic: Cybersecurity threat or topic name (e.g., 'sql injection', 'xss', 'brute force').
    """
    normalized = topic.strip().lower()
    if not normalized:
        return "Error: Please provide a cybersecurity topic to look up."

    entry = knowledge_base.get(normalized)
    matched_key = normalized

    if entry is None:
        for key, value in knowledge_base.items():
            if normalized in key or key in normalized:
                entry = value
                matched_key = key
                break

    if entry is None:
        available = ", ".join(knowledge_base.keys())
        return f"No entry found for '{topic}'. Available topics: {available}."

    return (
        f"Topic: {matched_key}\n"
        f"Description: {entry['description']}\n"
        f"Prevention: {entry['prevention']}"
    )


ALL_TOOLS = [calculator, check_ip, analyze_logs, security_lookup]
