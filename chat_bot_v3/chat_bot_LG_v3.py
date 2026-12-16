import re
from typing import Annotated, Sequence, TypedDict

import wikipedia as wiki_lib
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Send

wiki_lib.set_user_agent("pet-langchain-agent/0.1 (your-email@example.com)")
wiki_lib.set_lang("ru")

MAX_ITERATIONS = 5
NUM_CTX = 8192
# --- Debug: вывод результатов поиска в консоль ---
SHOW_TOOL_OUTPUT = True          # печатать результаты каждого запроса
PREVIEW_CHARS = 800              # сколько символов превью показывать на экране
DUMP_TOOL_OUTPUT_TO_FILE = True  # дублировать всё в файл tool_output.txt


# --------------------------------- State ---------------------------------------
def merge_results(existing: list[str], new: list[str]) -> list[str]:
    if new == []:
        return []
    return existing + new


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    topic: str
    canonical_title: str
    aspects: list[str]
    questions: list[str]
    search_queries: list[str]
    search_results: Annotated[list[str], merge_results]
    draft_answer: str
    validation_passed: bool
    validation_feedback: str
    iteration: int


# ------------------------- Structured Output Models ----------------------------
class QuestionAnalysis(BaseModel):
    topic: str = Field(
        description=(
            "Основная тема вопроса — название шоу/сериала/человека/города, 1-4 слова. "
            "Пиши с ПРАВИЛЬНОЙ орфографией. Например: 'Поле чудес' (не 'Поли-чудес'), "
            "'Фарго (телесериал)'. Если это фильм/сериал — добавь '(телесериал)' или '(фильм)'."
        )
    )
    aspects: list[str] = Field(
        description=(
            "2-5 КОРОТКИХ аспектов (1-2 слова), которые нужно найти. "
            "Пример: ['ведущий', 'дата выхода', 'количество серий']. "
            "НЕ пиши целые вопросы — только ключевые слова."
        )
    )
    questions: list[str] = Field(
        description="3-5 гипотетических подвопросов для внутреннего планирования (полные предложения)."
    )


class ValidationResult(BaseModel):
    is_valid: bool = Field(description="True, только если черновик прямо отвечает на исходный вопрос и факт подтверждён поиском")
    feedback: str = Field(description="Если is_valid=False — что именно не так и что искать иначе")


def make_llm(temperature: float = 0, num_predict: int = 300) -> ChatOllama:
    return ChatOllama(
        model="qwen2.5:3b",
        temperature=temperature,
        num_predict=num_predict,
        num_ctx=NUM_CTX,
    )


def get_current_user_query(state: AgentState) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


# ----------------------------- Wikipedia helpers -------------------------------
def resolve_wikipedia_title(topic: str) -> str:
    """Ищет каноническое название страницы, исправляя опечатки и пунктуацию."""
    candidates = [topic]
    if "-" in topic:
        candidates.append(topic.replace("-", " "))
        candidates.append(topic.replace("-", ""))
    # убираем скобочное уточнение как альтернативу
    base = re.sub(r"\s*\(.*?\)\s*", "", topic).strip()
    if base and base != topic:
        candidates.append(base)

    for c in candidates:
        try:
            results = wiki_lib.search(c, results=3)
            if results:
                return results[0]
        except Exception:
            pass
        try:
            suggestions = wiki_lib.suggest(c)
            if suggestions:
                return suggestions[0]
        except Exception:
            pass
    return topic


def extract_snippet(content: str, aspect: str | None, max_chars: int = 2500) -> str:
    """Достаёт лид-секцию статьи + строки, релевантные аспекту/числам."""
    lines = content.splitlines()

    lead_lines = []
    for line in lines:
        if re.match(r"^==+.*==+\s*$", line.strip()):
            break
        lead_lines.append(line)
    lead = "\n".join(lead_lines[:50])

    body = []
    if aspect:
        aspect_low = aspect.lower()
        aspect_stem = aspect_low[:5] if len(aspect_low) >= 5 else aspect_low
        for line in lines:
            if aspect_stem in line.lower():
                body.append(line.strip())

    number_lines = []
    for line in lines:
        if re.search(r"\b\d{1,4}\b", line) and len(line.strip()) < 200:
            number_lines.append(line.strip())

    body_text = "\n".join(body[:20] + number_lines[:10])
    result = lead + ("\n---\n" + body_text if body_text else "")
    if len(result) > max_chars:
        result = result[:max_chars] + "..."
    return result


# --------------------------------- Nodes ---------------------------------------
def analyze_question(state: AgentState):
    query = get_current_user_query(state)
    feedback = state.get("validation_feedback") or ""

    feedback_block = ""
    if feedback:
        feedback_block = (
            f"\n\nПРЕДЫДУЩАЯ ПОПЫТКА НЕ УДАЛАСЬ. Причина: {feedback}\n"
            "Попробуй другое написание темы или другие, более простые аспекты."
        )

    llm = make_llm(temperature=0.2, num_predict=350).with_structured_output(QuestionAnalysis)
    result: QuestionAnalysis = llm.invoke([
        SystemMessage(content=(
            "Ты аналитик. Проанализируй вопрос пользователя и выдели:\n"
            "1) topic — название темы (1-4 слова), с ПРАВИЛЬНОЙ орфографией. "
            "Если пользователь написал с опечаткой ('Поли-чудес' → 'Поле чудес'; "
            "'Фарго' → 'Фарго (телесериал)'), исправь.\n"
            "2) aspects — 2-5 КОРОТКИХ ключевых слов (1-2 слова): "
            "'ведущий', 'дата выхода', 'количество серий', 'жанр', 'создатель'.\n"
            "3) questions — 3-5 гипотетических подвопросов (полные предложения).\n"
            "НЕ используй историю диалога — работай только с текущим запросом."
        )),
        HumanMessage(content=f"{query}{feedback_block}"),
    ])

    canonical = resolve_wikipedia_title(result.topic)

    print("\n[Анализ вопроса]:")
    print(f"  Тема (LLM): {result.topic}")
    print(f"  Каноническое название в Википедии: {canonical}")
    print(f"  Аспекты: {result.aspects}")
    print("\n[Гипотетические вопросы]:")
    for i, q in enumerate(result.questions, 1):
        print(f"  {i}. {q}")
    print("=" * 80)

    return {
        "topic": result.topic,
        "canonical_title": canonical,
        "aspects": result.aspects,
        "questions": result.questions,
    }


def build_search_queries(state: AgentState):
    canonical = state["canonical_title"]
    aspects = state["aspects"]

    queries = [canonical]
    for a in aspects[:4]:
        a_clean = a.strip().rstrip("?").lower()
        if len(a_clean.split()) <= 3:
            queries.append(f"{canonical} {a_clean}")

    seen = set()
    unique = []
    for q in queries:
        if q.lower() not in seen:
            seen.add(q.lower())
            unique.append(q)

    print("\n[Поисковые запросы]:")
    for i, q in enumerate(unique, 1):
        print(f"  {i}. {q}")
    print("=" * 80)

    return {"search_queries": unique[:5], "search_results": []}


def dispatch_search(state: AgentState) -> list[Send]:
    canonical = state["canonical_title"]
    return [
        Send("search_wikipedia", {"query": q, "canonical": canonical})
        for q in state["search_queries"]
    ]


def get_page_text(page) -> str:
    """Возвращает полный викитекст статьи.
    page.content — свойство (str), page.summary() — метод."""
    try:
        text = page.content  # БЕЗ скобок
        if isinstance(text, str) and text.strip():
            return text
    except Exception:
        pass
    try:
        return page.summary()  # метод — со скобками
    except Exception:
        return ""


def search_wikipedia(state: dict):
    query = state["query"]
    canonical = state.get("canonical", "")
    aspect = query.replace(canonical, "").strip() if canonical and query != canonical else None

    try:
        titles = wiki_lib.search(query, results=3)
        used_suggest = False
        if not titles:
            try:
                titles = wiki_lib.suggest(query)
                used_suggest = bool(titles)
            except Exception:
                pass

        if not titles:
            result_text = "Ничего не найдено."
            if SHOW_TOOL_OUTPUT:
                print(f"\n[Tool] Запрос: {query!r} | найдено: 0 статей")
            _dump_to_file(f"Запрос: {query}\nРезультат: {result_text}\n{'=' * 80}\n")
            return {"search_results": [f"### Запрос: {query}\n{result_text}"]}

        chunks = []
        found_titles = []
        for title in titles[:2]:
            try:
                page = wiki_lib.page(title, auto_suggest=False, redirect=True)
                content = get_page_text(page)
            except Exception as e:
                chunks.append(f"### Статья: {title}\nОшибка: {e}")
                found_titles.append(f"{title} (ошибка: {e})")
                continue

            snippet = extract_snippet(content, aspect)
            chunks.append(f"### Статья: {title}\n{snippet}")
            found_titles.append(f"{title} ({len(content)} симв.)")

        result_body = f"### Запрос: {query}\n" + "\n\n".join(chunks)

        if SHOW_TOOL_OUTPUT:
            print(
                f"\n[Tool] Запрос: {query!r} | "
                f"статьи: {', '.join(found_titles)} | "
                f"длина результата: {len(result_body)} симв. | "
                f"{'через suggest' if used_suggest else 'через search'}"
            )
            preview = result_body[:PREVIEW_CHARS].replace("\n", " ⏎ ")
            print(f"[Tool] Превью: {preview}{'…' if len(result_body) > PREVIEW_CHARS else ''}")
            print("-" * 80)

        _dump_to_file(f"Запрос: {query}\n{result_body}\n{'=' * 80}\n")

        return {"search_results": [result_body]}
    except Exception as e:
        if SHOW_TOOL_OUTPUT:
            print(f"\n[Tool] Запрос: {query!r} | ОШИБКА: {e}")
        return {"search_results": [f"### Запрос: {query}\nОшибка: {e}"]}

def _dump_to_file(text: str):
    if DUMP_TOOL_OUTPUT_TO_FILE:
        try:
            with open("../tool_output.txt", "a", encoding="utf-8") as f:
                f.write(text)
        except Exception:
            pass
def synthesize_answer(state: AgentState):
    query = get_current_user_query(state)
    results_block = "\n\n".join(state["search_results"]) if state["search_results"] else "Результатов поиска нет."

    # Оценка размера контекста. Для русского ~2-3 символа на токен.
    approx_tokens = len(results_block) // 2
    print(
        f"\n[synthesize] Вход: вопрос + {len(results_block)} симв. результатов "
        f"(~{approx_tokens} токенов, num_ctx={NUM_CTX})"
    )
    if approx_tokens > NUM_CTX - 1500:
        print(
            f"[synthesize] ⚠ ВНИМАНИЕ: контекст почти заполнен! "
            f"LLM может обрезать результаты или не найти в них ответ."
        )

    llm = make_llm(temperature=0, num_predict=400)
    response = llm.invoke([
        SystemMessage(content=(
            "Ты извлекаешь точный ответ из результатов поиска в Википедии. "
            "Найди в тексте предложение, которое ПРЯМО отвечает на вопрос. "
            "Если такого предложения нет — верни ровно строку: NO_ANSWER_FOUND. "
            "Не отвечай про соседние факты (жанр, награды, создатель), если о них не спрашивали. "
            "Не придумывай. Отвечай кратко на русском."
        )),
        HumanMessage(content=f"Вопрос:\n{query}\n\nРезультаты поиска:\n{results_block}"),
    ])
    draft = str(response.content).strip()
    print(f"[synthesize] Черновик ({len(draft)} симв.): {draft[:500]}")
    print("=" * 80)
    return {"draft_answer": draft}

def validate_answer(state: AgentState):
    query = get_current_user_query(state)
    draft = state.get("draft_answer", "")
    results_block = "\n\n".join(state["search_results"]) if state["search_results"] else "Результатов поиска нет."
    new_iteration = state["iteration"] + 1

    # Детерминированные проверки
    if "NO_ANSWER_FOUND" in draft:
        feedback = "Прямого ответа в результатах поиска нет. Нужно уточнить тему или аспекты."
        print(f"\n[Валидация] {new_iteration}/{MAX_ITERATIONS} | valid=False | {feedback}")
        print("=" * 80)
        return {"validation_passed": False, "validation_feedback": feedback, "iteration": new_iteration}

    if "сколько" in query.lower() and not re.search(r"\d+", draft):
        feedback = "Вопрос про количество, но в ответе нет числа."
        print(f"\n[Валидация] {new_iteration}/{MAX_ITERATIONS} | valid=False | {feedback}")
        print("=" * 80)
        return {"validation_passed": False, "validation_feedback": feedback, "iteration": new_iteration}

    llm = make_llm(temperature=0, num_predict=250).with_structured_output(ValidationResult)
    result: ValidationResult = llm.invoke([
        SystemMessage(content=(
            "Ты строгий проверяющий. Проверь:\n"
            "1. Прямо ли черновик отвечает на вопрос (не про соседние факты)?\n"
            "2. Подтверждён ли факт текстом результатов поиска?\n"
            "3. Нет ли подмены темы?\n"
            "Если всё ок — is_valid=true. Иначе is_valid=false и подробный feedback."
        )),
        HumanMessage(content=(
            f"Вопрос:\n{query}\n\n"
            f"Результаты поиска:\n{results_block}\n\n"
            f"Черновик ответа:\n{draft}"
        )),
    ])

    print(
        f"\n[Валидация] {new_iteration}/{MAX_ITERATIONS} | "
        f"valid={result.is_valid} | feedback={result.feedback}"
    )
    print("=" * 80)

    return {
        "validation_passed": result.is_valid,
        "validation_feedback": "" if result.is_valid else result.feedback,
        "iteration": new_iteration,
    }


def route_after_validation(state: AgentState):
    if state["validation_passed"]:
        return "valid"
    if state["iteration"] >= MAX_ITERATIONS:
        return "fail"
    return "retry"


def finalize_answer(state: AgentState):
    return {"messages": [AIMessage(content=state["draft_answer"])]}


def fail_response(state: AgentState):
    return {
        "messages": [AIMessage(content=(
            "Извините, я не смог найти достаточно надёжной информации, чтобы "
            f"ответить на ваш вопрос за {MAX_ITERATIONS} попыток. "
            "Попробуйте переформулировать вопрос."
        ))]
    }


# ---------------------------- Graph Building -----------------------------------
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
builder.add_conditional_edges("build_search_queries", dispatch_search, ["search_wikipedia"])
builder.add_edge("search_wikipedia", "synthesize_answer")
builder.add_edge("synthesize_answer", "validate_answer")
builder.add_conditional_edges(
    "validate_answer",
    route_after_validation,
    {"valid": "finalize_answer", "retry": "analyze_question", "fail": "fail_response"},
)
builder.add_edge("finalize_answer", END)
builder.add_edge("fail_response", END)

graph = builder.compile()

# ------------------------ Graph Visualization ---------------------------------
with open("graph.mmd", "w", encoding="utf-8") as f:
    f.write(graph.get_graph().draw_mermaid())
print("Схема графа сохранена в graph.mmd")


# ------------------------ Terminal Chat Loop -----------------------------------
MAX_HISTORY_QUERIES = 10


def main():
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
    if DUMP_TOOL_OUTPUT_TO_FILE:
        try:
            with open("../tool_output.txt", "w", encoding="utf-8") as f:
                f.write("")
        except Exception:
            pass
    main()