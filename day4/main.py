"""Run with uv run tool_loop.py after installing dependencies and setting OPENROUTER_API_KEY."""
import os
from datetime import datetime
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openrouter import ChatOpenRouter


@tool
def calculator(a: float, b: float, operation: Literal["add", "sub", "mul", "div"]) -> str:
    """Add, subtract, multiply or divide two numbers in the given order."""
    if operation == "add":
        return str(a + b)
    if operation == "sub":
        return str(a - b)
    if operation == "mul":
        return str(a * b)
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return str(a / b)


@tool
def get_current_time() -> str:
    """Return the local date and time on the machine running this script."""
    return datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")


@tool
def search_employee(employee_id: int) -> dict:
    """Look up an employee by numeric employee ID."""
    employees = {
        101: {"name": "Rahul", "department": "IT"},
        102: {"name": "Shubham", "department": "AI/ML"},
        103: {"name": "Sanket", "department": "HR"},
    }
    return employees.get(employee_id, {"error": "Employee not found"})


@tool
def get_student(roll_no: str) -> str:
    """Look up a student's name by roll number, supplied as a string."""
    students = {"1": "shubham", "2": "sanket", "3": "rahul"}
    return students.get(roll_no, "Student not found")


@tool
def calculate_percentage(obt_marks: int, total_marks: int) -> str:
    """Calculate the percentage from obtained marks and total possible marks."""
    if total_marks <= 0:
        raise ValueError("Total marks must be positive")
    if not 0 <= obt_marks <= total_marks:
        raise ValueError("Obtained marks must be between zero and total marks")
    return f"{obt_marks / total_marks:.2%}"


tools = [calculator, get_current_time, search_employee, get_student, calculate_percentage]
tool_map = {t.name: t for t in tools}


def execute_tool(call) -> ToolMessage:
    """Return one matching ToolMessage, including when the tool fails."""
    name = call["name"]
    try:
        if name not in tool_map:
            raise ValueError(f"Unknown tool: {name}")
        # Passing the whole call lets LangChain attach its ID automatically.
        return tool_map[name].invoke(call)
    except ValueError as exc:
        error = str(exc)
    except Exception as exc:
        error = f"Tool execution failed ({type(exc).__name__})"
    return ToolMessage(content=error, tool_call_id=call["id"], name=name, status="error")


def run_agent(query, llm_with_tools, max_rounds=5):
    messages = [
        SystemMessage(content=(
            "Use tools for arithmetic, percentages, local time and record lookups. "
            "Wait for each result before requesting a dependent calculation. "
            "Explain errors without repeating identical failed calls. "
            "Ask for missing inputs and never invent results."
        )),
        HumanMessage(content=query),
    ]

    # Allow one final model response after the last permitted tool round.
    for step in range(max_rounds + 1):
        response = llm_with_tools.invoke(messages)
        if response.invalid_tool_calls:
            return "The model sent a malformed tool call. Please retry."
        if not response.tool_calls:
            return response.content or "The model returned an empty answer."
        if step == max_rounds:
            return "Tool round limit reached before a final answer was available."

        ids = [call.get("id") for call in response.tool_calls]
        if not all(ids) or len(set(ids)) != len(ids):
            return "The model returned missing or duplicate tool call IDs."

        messages.append(response)
        for call in response.tool_calls:
            result = execute_tool(call)
            messages.append(result)
            print(f"[Round {step + 1}] {call['name']} {call['args']} -> {result.content}")


def main():
    load_dotenv()
    if not os.getenv("OPENROUTER_API_KEY"):
        raise SystemExit("Set OPENROUTER_API_KEY in your .env file.")
    llm = ChatOpenRouter(
        model=os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
    )
    llm_with_tools = llm.bind_tools(tools)
    while True:
        try:
            query = input("\nYou (exit to quit): ").strip()
            if query.lower() in {"exit", "quit"}:
                break
            if query:
                print("Assistant:", run_agent(query, llm_with_tools))
        except (EOFError, KeyboardInterrupt):
            break
        except Exception as exc:
            print(f"Request failed ({type(exc).__name__}): {exc}")


if __name__ == "__main__":
    main()
