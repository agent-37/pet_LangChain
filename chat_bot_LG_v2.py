import datetime
import operator
from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage, ToolMessage, SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
import wikipedia
wikipedia.set_user_agent("my-langchain-agent/0.1 (qwtdqafbyd@mail.ru)")

# --------------------------------- State ---------------------------------------
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    number_of_steps: int
    questions: list[str]  # сгенерированные подвопросы / контекст


# --------------------------------- Tools ---------------------------------------
@tool(return_direct=True)
def get_this_year_tool() -> int:
    """Получить текущий год"""
    return datetime.datetime.now().year


class WikiInput(BaseModel):
    query: str = Field(description="Запрос для поиска в Википедия")


wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(lang="ru"))


@tool(return_direct=True, args_schema=WikiInput)
def search_using_wikipedia(query: str) -> str:
    """Позволяет искать что-то в Википедия"""
    return wikipedia.run({"query": query})


tools = [search_using_wikipedia, get_this_year_tool]
tools_by_name = {tool.name: tool for tool in tools}


# ---------------------- Structured output для вопросов -------------------------
class GeneratedQuestions(BaseModel):
    questions: list[str] = Field(
        description="Список из 3-5 уточняющих/исследовательских подвопросов для полного раскрытия темы"
    )


# --------------------------------- Nodes ---------------------------------------
def generate_questions(state: AgentState):
    """Прослойка: генерирует возможные подвопросы по исходному запросу."""
    user_messages = [
        m for m in state["messages"] if isinstance(m, HumanMessage)
    ]
    user_query = str(user_messages[0].content) if user_messages else str(state["messages"][-1].content)

    llm = ChatOllama(
        model="qwen2.5:3b",
        temperature=0.2,
        num_predict=250,
    ).with_structured_output(GeneratedQuestions)

    result: GeneratedQuestions = llm.invoke([
        (
            "system",
            "Ты аналитик-помощник. Разбей запрос пользователя на 3-5 конкретных "
            "подвопросов, которые помогут собрать полный контекст и ответить на "
            "исходный запрос. Не отвечай на сам запрос — только сгенерируй вопросы."
        ),
        ("human", f"Исходный запрос пользователя:\n{user_query}"),
    ])

    print("\n[Сгенерированные вопросы]:")
    for i, q in enumerate(result.questions, 1):
        print(f"  {i}. {q}")
    print("=" * 80)

    return {
        "questions": result.questions,
        "number_of_steps": state["number_of_steps"] + 1,
    }


def call_tool(state: AgentState):
    outputs = []
    for tool_call in state["messages"][-1].tool_calls:
        tool_result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
        outputs.append(
            ToolMessage(
                content=str(tool_result),  # int -> str для валидности ToolMessage
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
            )
        )
    return {
        "messages": outputs,
        "number_of_steps": state["number_of_steps"] + 1,
    }


def call_model(
    state: AgentState,
    config: RunnableConfig,
):
    model = ChatOllama(
        model="qwen2.5:3b",
        temperature=0,
        num_predict=350,  # чуть больше, чтобы хватило на развёрнутый ответ
    )
    model = model.bind_tools(tools)

    messages = list(state["messages"])
    questions = state.get("questions", [])

    if questions:
        questions_block = "\n".join(f"- {q}" for q in questions)
        messages.insert(
            0,
            SystemMessage(
                content=(
                    "Для более полного ответа на запрос пользователя учитывай "
                    "следующие сгенерированные подвопросы (контекст):\n"
                    f"{questions_block}"
                )
            ),
        )

    response = model.invoke(messages, config)
    return {
        "messages": [response],
        "number_of_steps": state["number_of_steps"] + 1,
    }


# --------------------------------- Edge ---------------------------------------
def should_continue(state: AgentState):
    messages = state["messages"]
    if not messages[-1].tool_calls:
        return "end"
    return "continue"


# ---------------------------- Graph Building -----------------------------------
builder = StateGraph(AgentState)

builder.add_node("generate_questions", generate_questions)
builder.add_node("llm", call_model)
builder.add_node("tools", call_tool)

builder.add_edge(START, "generate_questions")
builder.add_edge("generate_questions", "llm")

builder.add_conditional_edges(
    "llm",
    should_continue,
    {
        "continue": "tools",
        "end": END,
    },
)
builder.add_edge("tools", "llm")

graph = builder.compile()

# ------------------------ Graph Visualization ---------------------------------
with open("chat_bot_v3/graph.png", "wb") as f:
    f.write(graph.get_graph().draw_mermaid_png())


# ------------------------ Graph Invoke ---------------------------------
inputs = {
    "messages": [
        (
            "user",
            "Сколько сезонов в сериале Фарго? Сколько серий в каждом сезоне? Отвечай на русском.",
        )
    ],
    "number_of_steps": 0,
    "questions": [],
}
state = graph.invoke(inputs)

for message in state["messages"]:
    message.pretty_print()
    print("=" * 80 + "\n\n")