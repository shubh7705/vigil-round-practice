import logging
import os
import uuid
from typing import Annotated, Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from tools import ALL_TOOLS

load_dotenv()

logger = logging.getLogger("cyber_agent.agent")

MAX_ITERATIONS = 5

SYSTEM_PROMPT = (
    "You are an intelligent cybersecurity assistant.\n"
    "You have access to four tools: calculator, check_ip, analyze_logs, and security_lookup.\n"
    "- For general conversation or greetings (e.g. 'Hello, how are you?'), respond directly without calling any tools.\n"
    "- Dynamically select and call the appropriate tool(s) when needed. You may call multiple tools for multi-part queries.\n"
    "- Never invent tool outputs. Base your final answer strictly on the observed tool results.\n"
    "- If a tool returns a validation error, arithmetic error, or missing entry, clearly explain that in your response."
)


class AgentResponse(BaseModel):
    query: str
    answer: str
    tools_used: list[str]
    status: Literal["success", "error"]


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    iterations: int
    tools_used: list[str]
    error: str | None


def _extract_text(content: Any) -> str:
    """Normalize LLM message content to a plain string."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def create_default_llm() -> ChatOpenRouter:
    """Create the default ChatOpenRouter LLM using OPENROUTER_API_KEY."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is not set in the environment or .env file.")
    return ChatOpenRouter(
        model=os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
        api_key=api_key,
    )


def build_agent(llm: Any | None = None, checkpointer: MemorySaver | None = None):
    """Build and compile the LangGraph tool-calling agent."""
    active_llm = llm if llm is not None else create_default_llm()
    model_with_tools = active_llm.bind_tools(ALL_TOOLS)
    tools_by_name = {t.name: t for t in ALL_TOOLS}

    def agent_node(state: AgentState) -> dict[str, Any]:
        current_iter = state.get("iterations", 0) + 1
        if current_iter > MAX_ITERATIONS:
            return {
                "iterations": current_iter,
                "error": f"Maximum execution iterations ({MAX_ITERATIONS}) reached.",
            }

        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        try:
            response = model_with_tools.invoke(messages)
        except Exception as exc:
            logger.exception("LLM API failure during agent_node")
            return {
                "iterations": current_iter,
                "error": f"LLM API failure: {exc}",
            }

        has_tool_calls = isinstance(response, AIMessage) and bool(response.tool_calls)
        if has_tool_calls and current_iter >= MAX_ITERATIONS:
            return {
                "messages": [response],
                "iterations": current_iter,
                "error": f"Maximum execution iterations ({MAX_ITERATIONS}) reached without a final answer.",
            }

        return {
            "messages": [response],
            "iterations": current_iter,
            "error": None,
        }

    def tool_node(state: AgentState) -> dict[str, Any]:
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", []) or []
        tool_messages: list[ToolMessage] = []
        used = list(state.get("tools_used", []))

        for call in tool_calls:
            name = call["name"]
            args = call.get("args", {})
            call_id = call["id"]
            if name not in used:
                used.append(name)

            tool_fn = tools_by_name.get(name)
            if tool_fn is None:
                output = f"Error: Unknown tool '{name}'."
            else:
                try:
                    output = str(tool_fn.invoke(args))
                except Exception as exc:
                    logger.exception("Unexpected error executing tool '%s'", name)
                    output = f"Error executing tool '{name}': {exc}"

            tool_messages.append(
                ToolMessage(content=output, tool_call_id=call_id, name=name)
            )

        return {
            "messages": tool_messages,
            "tools_used": used,
        }

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        if state.get("error"):
            return END

        last_message = state["messages"][-1]
        has_tool_calls = isinstance(last_message, AIMessage) and bool(last_message.tool_calls)
        if not has_tool_calls:
            return END

        if state.get("iterations", 0) >= MAX_ITERATIONS:
            return END

        return "tools"

    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("agent", agent_node)
    graph_builder.add_node("tools", tool_node)

    graph_builder.add_edge(START, "agent")
    graph_builder.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", END: END},
    )
    graph_builder.add_edge("tools", "agent")

    memory = checkpointer if checkpointer is not None else MemorySaver()
    return graph_builder.compile(checkpointer=memory)


def run_agent(
    query: str,
    agent_graph: Any | None = None,
    thread_id: str | None = None,
) -> AgentResponse:
    """Execute a user query through the cybersecurity agent and return a structured AgentResponse."""
    if not query or not query.strip():
        return AgentResponse(
            query=query,
            answer="Query cannot be empty.",
            tools_used=[],
            status="error",
        )

    try:
        graph = agent_graph if agent_graph is not None else build_agent()
    except Exception as exc:
        logger.exception("Failed to initialize agent")
        return AgentResponse(
            query=query,
            answer=f"Agent initialization failed: {exc}",
            tools_used=[],
            status="error",
        )

    tid = thread_id or str(uuid.uuid4())
    try:
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=query)],
                "iterations": 0,
                "tools_used": [],
                "error": None,
            },
            config={"configurable": {"thread_id": tid}, "recursion_limit": 20},
        )
    except Exception as exc:
        logger.exception("Graph execution failed")
        return AgentResponse(
            query=query,
            answer=f"Agent execution failed: {exc}",
            tools_used=[],
            status="error",
        )

    tools_used = result.get("tools_used", [])
    if result.get("error"):
        return AgentResponse(
            query=query,
            answer=result["error"],
            tools_used=tools_used,
            status="error",
        )

    last_message = result["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return AgentResponse(
            query=query,
            answer=f"Maximum execution iterations ({MAX_ITERATIONS}) reached without a final answer.",
            tools_used=tools_used,
            status="error",
        )

    answer = _extract_text(last_message.content)
    return AgentResponse(
        query=query,
        answer=answer,
        tools_used=tools_used,
        status="success",
    )
