# The LangGraph agent: the state, the agent node, the routing and the graph wiring.
#
#   START -> guard --blocked--> END
#              |
#           router  (picks the small or large model for this turn)
#              |
#            agent --answered--> END
#             ^  |
#             |  asked for tools
#             |  v
#           tool nodes (rules, status, resident, complaints, raise complaint, availability,
#                       book amenity, account, flat details, rentals, list flat)
import json
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Annotated, List, Optional, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command

import config
from agent.guardrails import guard_node
from agent.nodes import (TOOL_NODES, account_node, availability_node, book_amenity_node, complaints_node,
                         flat_details_node, knowledge_node, list_flat_node, raise_complaint_node, rentals_node,
                         resident_node, status_node)
from agent.prompts import SYSTEM_PROMPT
from agent.router import router_node
from agent.schemas import TOOL_CLASSES
from tools import setup_database


# State: what the graph remembers for each conversation
class AgentState(TypedDict):
    # The full conversation. add_messages appends new messages instead of replacing the list.
    messages: Annotated[List[AnyMessage], add_messages]
    # The signed-in resident (verified flat). Complaint, booking and account nodes read the flat from here.
    resident: Optional[dict]
    # True when the message describes an emergency (the app then shows the emergency numbers)
    emergency: bool
    # True when the input guard blocked this turn's message, and why
    blocked: bool
    guard_reason: str
    # Model routing for this turn: "small" or "large", why, and the model that actually answered
    model_choice: str
    route_reason: str
    model_used: str


# Create the large (main) model and the small model from the settings in .env.
# Few retries and a timeout, so that if a model is down the fallback happens.
# The timeout is sent to Google as the request deadline: Gemini 3 thinks before it
# answers and can take 40+ seconds, so 30 seconds gave 504 DEADLINE_EXCEEDED errors.
# No temperature for the large model: Google advises keeping Gemini 3 models at their
# default (1.0), because lowering it can cause loops.
# thinking_level="low": Gemini 3 thinks at "medium" by default, which is what made calls
# slow; "low" answers in a few seconds and is enough for resident questions.
# One retry only, so a failing call does not keep the user waiting for minutes.
def create_llm():
    if config.LLM_PROVIDER == "google_genai":
        return init_chat_model(config.LLM_MODEL, model_provider="google_genai",
                               thinking_level="low", max_retries=1, timeout=120)
    return init_chat_model(config.LLM_MODEL, model_provider=config.LLM_PROVIDER, max_retries=1, timeout=120)


# The small model. For Ollama, first check (in 2 seconds) that Ollama is running and the
# model is downloaded. If not, raise an error so the app runs with the large model only,
# instead of waiting for a model that can never answer.
def create_small_llm():
    if config.SMALL_LLM_PROVIDER == "ollama":
        with urllib.request.urlopen(config.OLLAMA_BASE_URL + "/api/tags", timeout=2) as response:
            downloaded = [m["name"] for m in json.load(response)["models"]]
        if config.SMALL_LLM_MODEL not in downloaded:
            raise RuntimeError(f"{config.SMALL_LLM_MODEL} is not downloaded. Run: ollama pull {config.SMALL_LLM_MODEL}")
        # If the small model takes longer than 60 seconds, give up and let the large model answer
        return init_chat_model(config.SMALL_LLM_MODEL, model_provider="ollama", base_url=config.OLLAMA_BASE_URL,
                               temperature=0, client_kwargs={"timeout": 60})
    return init_chat_model(config.SMALL_LLM_MODEL, model_provider=config.SMALL_LLM_PROVIDER, temperature=0)


# The backup small model, used when Ollama is not available: a lighter Gemini model
def create_backup_llm():
    return init_chat_model(config.BACKUP_LLM_MODEL, model_provider="google_genai", max_retries=1, timeout=60)


# Where the Gemini library keeps the thought signatures of a reply's tool calls
SIGNATURES_KEY = "__gemini_function_call_thought_signatures__"


# Routing after the guard: stop if the message was blocked, otherwise go on
def route_after_guard(state):
    if state["blocked"]:
        return END
    return "router"


# Routing after the agent: finish if the LLM answered, otherwise go to the node of
# each tool it asked for (several tools can run in the same step)
def route_after_agent(state):
    nodes = []
    for call in state["messages"][-1].tool_calls:
        node = TOOL_NODES.get(call["name"])
        if node and node not in nodes:
            nodes.append(node)
    if not nodes:
        return END
    return nodes


# Build the graph. The models are passed in, so the tests can use fake ones.
# If no small model is given, the large model is used for both.
def build_graph(llm, small_llm=None, small_name=None):
    models = {"large": llm.bind_tools(TOOL_CLASSES),
              "small": (small_llm or llm).bind_tools(TOOL_CLASSES)}
    if small_llm:
        small_name = small_name or config.SMALL_LLM_MODEL
    else:
        small_name = config.LLM_MODEL
    model_names = {"large": config.LLM_MODEL, "small": small_name}

    # The agent node: the chosen LLM reads the conversation and either calls tools or answers
    def agent_node(state):
        resident = state.get("resident")
        if resident:
            who = (f"Signed-in resident: flat {resident['flat_no']} - {resident['name']}, "
                   f"Tower {resident['tower']} ({resident['resident_type']}).")
        else:
            who = "Signed-in resident: none yet."
        # Tell the LLM today's date and time in IST, so answers like "today" or "this morning"
        # and SLA times are right
        now = datetime.now(ZoneInfo(config.TIMEZONE)).strftime("%A %d %B %Y, %H:%M")
        system = SystemMessage(SYSTEM_PROMPT + "\n" + who + f"\nCurrent date and time: {now} ({config.TIMEZONE}, IST).")

        # Where this turn starts: the user's last message
        turn_start = max((i for i, m in enumerate(state["messages"]) if isinstance(m, HumanMessage)), default=-1)

        # The messages for one model. Gemini 3 thought signatures only work with the model
        # that made them, so if the other model made tool calls earlier in this turn, those
        # replies are passed on without their signatures (marked as coming from another model).
        # The Gemini library then marks those tool calls as "not checked" instead of failing.
        def prompt_for(key):
            messages = list(state["messages"])
            for i in range(turn_start + 1, len(messages)):
                message = messages[i]
                answered_by = message.response_metadata.get("answered_by") if isinstance(message, AIMessage) else None
                if answered_by and answered_by != model_names[key]:
                    copy = message.model_copy(deep=True)
                    copy.additional_kwargs.pop(SIGNATURES_KEY, None)
                    copy.response_metadata["model_provider"] = "another_model"
                    messages[i] = copy
            return [system] + messages

        choice = state.get("model_choice") or "large"
        reason = state.get("route_reason") or ""

        # Escalation: if a tool rejected a call made by the small model in this turn,
        # the large model takes over for the rest of the turn
        if choice == "small":
            for message in reversed(state["messages"]):
                if isinstance(message, HumanMessage):
                    break
                if isinstance(message, ToolMessage) and '"status": "invalid"' in message.content:
                    choice = "large"
                    reason += " A tool rejected the small model's call, so the large model took over."
                    break

        # Fallback: if the chosen model fails (no key, Ollama not running, rate limit),
        # the other model answers instead
        other = "large" if choice == "small" else "small"
        try:
            response = models[choice].invoke(prompt_for(choice))
            used = choice
        except Exception as error:
            response = models[other].invoke(prompt_for(other))
            used = other
            reason += f" The {choice} model failed ({type(error).__name__}), so the {other} model answered."

        # Remember which model wrote this reply (used by prompt_for above)
        response.response_metadata["answered_by"] = model_names[used]
        return {"messages": [response], "model_choice": choice, "route_reason": reason.strip(),
                "model_used": model_names[used]}

    graph = StateGraph(AgentState)
    graph.add_node("guard", guard_node)
    graph.add_node("router", router_node)
    graph.add_node("agent", agent_node)
    graph.add_node("knowledge_node", knowledge_node)
    graph.add_node("status_node", status_node)
    graph.add_node("resident_node", resident_node)
    graph.add_node("complaints_node", complaints_node)
    graph.add_node("raise_complaint_node", raise_complaint_node)
    graph.add_node("availability_node", availability_node)
    graph.add_node("book_amenity_node", book_amenity_node)
    graph.add_node("account_node", account_node)
    graph.add_node("flat_details_node", flat_details_node)
    graph.add_node("rentals_node", rentals_node)
    graph.add_node("list_flat_node", list_flat_node)

    # Every turn starts at the guard; only allowed messages reach the router and the agent
    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", route_after_guard, ["router", END])
    graph.add_edge("router", "agent")
    graph.add_conditional_edges("agent", route_after_agent, list(TOOL_NODES.values()) + [END])
    # After any tool, go back to the agent so it can read the result
    for node_name in TOOL_NODES.values():
        graph.add_edge(node_name, "agent")

    # MemorySaver keeps each conversation's state between turns (by thread_id)
    return graph.compile(checkpointer=MemorySaver())


# Quick test in the terminal: python -m agent.graph
if __name__ == "__main__":
    setup_database()
    try:
        app = build_graph(create_llm(), create_small_llm())
    except Exception as error:
        print(f"Ollama not available ({error}); using {config.BACKUP_LLM_MODEL} as the small model.")
        app = build_graph(create_llm(), create_backup_llm(), config.BACKUP_LLM_MODEL)
    settings = {"configurable": {"thread_id": "terminal"}}
    while True:
        text = input("You: ")
        if text.lower() in ("quit", "exit"):
            break
        state = app.invoke({"messages": [HumanMessage(text)]}, settings)
        # The graph paused for the confirmation card: ask in the terminal
        while state.get("__interrupt__"):
            card = state["__interrupt__"][0].value
            print("Please confirm:", card.get("complaint") or card.get("booking") or card.get("listing"))
            answer = input("Approve? (y/n): ").strip().lower()
            decision = {"action": "approve"} if answer == "y" else {"action": "cancel"}
            state = app.invoke(Command(resume=decision), settings)
        print(f"Assistant ({state.get('model_used', '')}):", state["messages"][-1].text)
