import chainlit as cl
from langchain_core.messages import HumanMessage
from main import build_graph, MAX_HISTORY_QUERIES

graph = build_graph()


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history", [])


@cl.on_message
async def on_message(message: cl.Message):
    history = cl.user_session.get("history") or []

    inputs = {
        "messages": history + [HumanMessage(content=message.content)],
        "topic": "",
        "canonical_title": "",
        "aspects": [],
        "questions": [],
        "search_queries": [],
        "search_results": [],
        "draft_answer": "",
        "validation_passed": False,
        "validation_feedback": "",
        "iteration": 0,
    }

    # Запускаем синхронный граф в отдельном потоке
    state = await cl.make_async(graph.invoke)(inputs)

    final_message = state["messages"][-1]
    await cl.Message(content=str(final_message.content)).send()

    new_history = list(state["messages"])
    if len(new_history) > MAX_HISTORY_QUERIES * 2:
        new_history = new_history[-(MAX_HISTORY_QUERIES * 2):]
    cl.user_session.set("history", new_history)