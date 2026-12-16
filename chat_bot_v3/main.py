from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from wiki_tools import search_wikipedia, DUMP_TOOL_OUTPUT_TO_FILE
from llm_agent import (
    AgentState,
    analyze_question,
    build_search_queries,
    synthesize_answer,
    validate_answer,
    route_after_validation,
    finalize_answer,
    fail_response,
    get_current_user_query,
)

MAX_HISTORY_QUERIES = 10


def dispatch_search(state: AgentState) -> list[Send]:
    canonical = state["canonical_title"]
    user_question = get_current_user_query(state)
    return [
        Send("search_wikipedia", {
            "query": q,
            "canonical": canonical,
            "user_question": user_question,
        })
        for q in state["search_queries"]
    ]


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("analyze_question", analyze_question)
    builder.add_node("build_search_queries", build_search_queries)
    builder.add_node("search_wikipedia", search_wikipedia)
    builder.add_node("synthesize_answer", synthesize_answer)
    builder.add_node("validate_answer", validate_answer)
    builder.add_node("finalize_answer", finalize_answer)
    builder.add_node("fail_response", fail_response)

    builder.add_edge(START, "analyze_question")
    builder.add_edge("analyze_question", "build_search_queries")
    builder.add_conditional_edges(
        "build_search_queries", dispatch_search, ["search_wikipedia"]
    )
    builder.add_edge("search_wikipedia", "synthesize_answer")
    builder.add_edge("synthesize_answer", "validate_answer")
    builder.add_conditional_edges(
        "validate_answer",
        route_after_validation,
        {"valid": "finalize_answer", "retry": "analyze_question", "fail": "fail_response"},
    )
    builder.add_edge("finalize_answer", END)
    builder.add_edge("fail_response", END)

    return builder.compile()


def main():
    graph = build_graph()

    with open("graph.mmd", "w", encoding="utf-8") as f:
        f.write(graph.get_graph().draw_mermaid())
    print("Схема графа сохранена в graph.mmd")

    if DUMP_TOOL_OUTPUT_TO_FILE:
        try:
            with open("tool_output.txt", "w", encoding="utf-8") as f:
                f.write("")
        except Exception:
            pass

    print("Чат-агент запущен. Введите 'exit', 'quit' или 'выход' для завершения.\n")
    history: list[BaseMessage] = []

    while True:
        try:
            user_input = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nЗавершение работы...")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "выход"}:
            print("До свидания!")
            break

        inputs = {
            "messages": history + [HumanMessage(content=user_input)],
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

        try:
            state = graph.invoke(inputs)
        except Exception as e:
            print(f"\n[Ошибка выполнения графа]: {e}\n")
            continue

        final_message = state["messages"][-1]
        print(f"\nАгент: {final_message.content}\n")
        print("-" * 80)

        history = list(state["messages"])
        if len(history) > MAX_HISTORY_QUERIES * 2:
            history = history[-(MAX_HISTORY_QUERIES * 2):]


if __name__ == "__main__":
    main()