"""LangGraph backend for the AI Trip Planner.

Workflow:
    START -> flight_agent -> hotel_agent -> itinerary_agent -> final_agent -> END

State is checkpointed in the PostgreSQL database configured by DB_URL
(trip_planner on port 5433), so conversations persist per thread_id.
"""

import operator
import os
import sys
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app import DB_URL, get_llm
from tools.flight_tool import search_flights
from tools.tavily_tool import tavily_search


llm = get_llm()


class TravelState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    itinerary: str
    llm_calls: int


def flight_agent(state: TravelState):
    try:
        flight_data = search_flights(state["user_query"])
        if not flight_data:
            flight_data = "No flight data returned."
    except Exception as exc:
        flight_data = f"Flight search failed: {exc}"

    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(content="Flight results fetched")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def hotel_agent(state: TravelState):
    query = f"Best hotels for {state['user_query']}"
    try:
        hotel_results = tavily_search(query)
        if not hotel_results:
            hotel_results = "No hotel data returned."
    except Exception as exc:
        hotel_results = f"Hotel search failed: {exc}"

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(content="Hotel information fetched")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def itinerary_agent(state: TravelState):
    prompt = f"""
    Create a travel itinerary.
    User Query:
    {state['user_query']}

    Flight Results:
    {state.get('flight_results', '')}

    Hotel Results:
    {state.get('hotel_results', '')}
    """

    try:
        response = llm.invoke([
            SystemMessage(content="You are an expert travel planner"),
            HumanMessage(content=prompt),
        ])
    except Exception as exc:
        response = AIMessage(content=f"Itinerary generation failed: {exc}")

    return {
        "itinerary": response.content,
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def final_agent(state: TravelState):
    final_prompt = f"""
    Generate final travel response.

    Flights:
    {state.get('flight_results', '')}

    Hotels:
    {state.get('hotel_results', '')}

    Itinerary:
    {state.get('itinerary', '')}
    """

    try:
        response = llm.invoke([
            SystemMessage(content="You are an expert travel assistant"),
            HumanMessage(content=final_prompt),
        ])
    except Exception as exc:
        response = AIMessage(content=f"Final response generation failed: {exc}")

    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def build_graph():
    builder = StateGraph(TravelState)

    builder.add_node("flight_agent", flight_agent)
    builder.add_node("hotel_agent", hotel_agent)
    builder.add_node("itinerary_agent", itinerary_agent)
    builder.add_node("final_agent", final_agent)

    builder.add_edge(START, "flight_agent")
    builder.add_edge("flight_agent", "hotel_agent")
    builder.add_edge("hotel_agent", "itinerary_agent")
    builder.add_edge("itinerary_agent", "final_agent")
    builder.add_edge("final_agent", END)

    return builder


def _to_psycopg_conninfo(db_url: str) -> str:
    """Convert the SQLAlchemy URL in .env to a plain libpq/psycopg URL."""
    if not db_url:
        raise RuntimeError("DB_URL is not set in .env")
    for prefix in ("postgresql+psycopg://", "postgresql+psycopg2://"):
        if db_url.startswith(prefix):
            return "postgresql://" + db_url[len(prefix):]
    return db_url


def create_checkpointer():
    pool = ConnectionPool(
        conninfo=_to_psycopg_conninfo(DB_URL),
        max_size=10,
        open=True,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()
    return checkpointer


checkpointer = create_checkpointer()
graph = build_graph()
app = graph.compile(checkpointer=checkpointer)


def new_state(user_query: str) -> dict:
    """Initial state payload expected by the graph / Streamlit frontend."""
    return {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "flight_results": "",
        "hotel_results": "",
        "itinerary": "",
        "llm_calls": 0,
    }


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]).strip() or "Plan a 3-day trip to Tokyo"
    thread_id = os.getenv("THREAD_ID", "cli_test")
    config = {"configurable": {"thread_id": thread_id}}

    print(f"Query: {query}")
    print(f"Thread: {thread_id}\n")

    for chunk in app.stream(new_state(query), config=config, stream_mode="updates"):
        for node_name, state_update in chunk.items():
            print(f"===== {node_name} =====")
            if isinstance(state_update, dict):
                if state_update.get("flight_results"):
                    print(state_update["flight_results"])
                if state_update.get("hotel_results"):
                    print(state_update["hotel_results"])
                if state_update.get("itinerary"):
                    print(state_update["itinerary"])
                msgs = state_update.get("messages") or []
                if node_name == "final_agent" and msgs:
                    print(msgs[-1].content)
            print()
