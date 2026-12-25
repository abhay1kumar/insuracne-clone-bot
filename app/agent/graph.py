"""The LangGraph agent graph.

    START -> agent --(tool calls?)--> tools --(call ending?)--> END
               ^                        |
               +--------- no -----------+
             (no tool calls) -> END

- agent: Claude (LangChain ChatAnthropic) with the tools bound. It decides what to say and which tool to call.
- tools: LangGraph's ToolNode runs the requested tools. A transfer or end_call stops the loop at once,
  so the caller isn't kept waiting for one more model call.

The conversation lives in the state's `messages` (LangGraph's add_messages reducer). The engine
passes the history in each turn and keeps the result on the call session, so voice barge-in can
roll a cancelled turn back with the rest of the session.
"""
from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.agent.tools import TOOLS


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_graph(llm: BaseChatModel):
    model = llm.bind_tools(TOOLS)   # tool_choice stays "auto": Claude decides when to call a tool

    def agent(state: AgentState, config: RunnableConfig) -> dict:
        system = SystemMessage(config["configurable"]["system_prompt"])
        return {"messages": [model.invoke([system, *state["messages"]], config)]}

    def after_agent(state: AgentState) -> str:
        return "tools" if getattr(state["messages"][-1], "tool_calls", None) else END

    def after_tools(state: AgentState, config: RunnableConfig) -> str:
        call = config["configurable"]["call"]
        return END if call.state.get("action") else "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", after_agent, ["tools", END])
    graph.add_conditional_edges("tools", after_tools, ["agent", END])
    return graph.compile()
