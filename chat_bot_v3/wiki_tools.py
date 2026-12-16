import re
import numpy as np

import wikipedia as wiki_lib
from sentence_transformers import SentenceTransformer


# --- Chunking config ---
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
TOP_K_CHUNKS_PER_QUERY = 3

# --- Embedding model ---
# multilingual-e5-small (~118 МБ) хорошо работает для русского.
# Если качество недостаточно — замените на "intfloat/multilingual-e5-large" (~1.2 ГБ).
EMBED_MODEL_NAME = "intfloat/multilingual-e5-small"

# --- Debug ---
SHOW_TOOL_OUTPUT = True
PREVIEW_CHARS = 800
DUMP_TOOL_OUTPUT_TO_FILE = True

wiki_lib.set_user_agent("pet-langchain-agent/0.1 (your-email@example.com)")
wiki_lib.set_lang("ru")

_embed_model = None


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        print(f"[wiki_tools] Загружаю модель эмбеддингов: {EMBED_MODEL_NAME} ...")
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        print("[wiki_tools] Модель загружена.")
    return _embed_model


def _dump_to_file(text: str):
    if DUMP_TOOL_OUTPUT_TO_FILE:
        try:
            with open("tool_output.txt", "a", encoding="utf-8") as f:
                f.write(text)
        except Exception:
            pass


def resolve_wikipedia_title(topic: str) -> str:
    """Ищет каноническое название страницы, исправляя опечатки и пунктуацию."""
    candidates = [topic]
    if "-" in topic:
        candidates.append(topic.replace("-", " "))
        candidates.append(topic.replace("-", ""))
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


def get_page_text(page) -> str:
    """Возвращает полный викитекст статьи.
    page.content — свойство (str), page.summary() — метод."""
    try:
        text = page.content
        if isinstance(text, str) and text.strip():
            return text
    except Exception:
        pass
    try:
        return page.summary()
    except Exception:
        return ""


def clean_wikitext(text: str) -> str:
    """Лёгкая чистка вики-разметки. Шаблоны {{...}} НЕ удаляем,
    так как в инфобоксах часто лежат нужные факты (ведущий, число_эпизодов)."""
    # Убираем ссылки на файлы/изображения целиком
    text = re.sub(r"\[\[(?:File|Изображение|Файл):[^\]]+\]\]", " ", text)
    # [[Ссылка|текст]] → текст, [[Ссылка]] → Ссылка
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)
    # HTML-теги
    text = re.sub(r"<[^>]+>", " ", text)
    # Внешние ссылки [http://... текст] → текст
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    # Нормализация пробелов
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Разбивает текст на перекрывающиеся чанки."""
    if not text:
        return []
    if overlap >= chunk_size:
        overlap = max(0, chunk_size - 1)
    chunks = []
    start = 0
    step = chunk_size - overlap
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step
    return chunks


def semantic_rank_chunks(query: str, chunks: list[str], top_k: int = TOP_K_CHUNKS_PER_QUERY) -> list[tuple[float, int]]:
    """Возвращает список (score, chunk_index), отсортированный по убыванию сходства.
    E5 требует префиксы 'query:' и 'passage:'."""
    if not chunks:
        return []
    model = get_embed_model()
    query_vec = model.encode(f"query: {query}", normalize_embeddings=True)
    chunk_vecs = model.encode([f"passage: {c}" for c in chunks], normalize_embeddings=True)
    scores = chunk_vecs @ query_vec  # косинус = скалярное произведение для нормированных векторов
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), int(i)) for i in top_indices]


def search_wikipedia(state: dict):
    """Узел графа. state — локальный словарь {"query", "canonical", "user_question"}."""
    query = state["query"]
    canonical = state.get("canonical", "")
    user_question = state.get("user_question") or query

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
            if SHOW_TOOL_OUTPUT:
                print(f"\n[Tool] Запрос: {query!r} | найдено: 0 статей")
            _dump_to_file(f"Запрос: {query}\nНичего не найдено.\n{'=' * 80}\n")
            return {"search_results": [f"### Запрос: {query}\nНичего не найдено."]}

        # Собираем все чанки со всех найденных статей
        all_chunks = []  # (chunk_text, title, idx, total)
        stats = []

        for title in titles[:2]:
            try:
                page = wiki_lib.page(title, auto_suggest=False, redirect=True)
                content = get_page_text(page)
                content = clean_wikitext(content)
            except Exception as e:
                stats.append(f"{title} (ошибка: {e})")
                continue

            chunks = chunk_text(content, CHUNK_SIZE, CHUNK_OVERLAP)
            if not chunks:
                stats.append(f"{title} (пустая)")
                continue

            stats.append(f"{title}: {len(chunks)} чанков")
            for i, c in enumerate(chunks):
                all_chunks.append((c, title, i, len(chunks)))

        if not all_chunks:
            if SHOW_TOOL_OUTPUT:
                print(f"\n[Tool] Запрос: {query!r} | {', '.join(stats)} | чанков нет")
            _dump_to_file(f"Запрос: {query}\nНет чанков.\n{'=' * 80}\n")
            return {"search_results": [f"### Запрос: {query}\nСтатьи пусты."]}

        chunk_texts = [c[0] for c in all_chunks]
        ranked = semantic_rank_chunks(user_question, chunk_texts, top_k=TOP_K_CHUNKS_PER_QUERY)

        parts = [f"### Запрос: {query}"]
        for score, idx in ranked:
            ch_text, title, i, total = all_chunks[idx]
            parts.append(
                f"### Статья: {title} (чанк {i + 1}/{total}, сходство {score:.3f})\n{ch_text}"
            )

        result_body = "\n\n".join(parts)

        if SHOW_TOOL_OUTPUT:
            print(
                f"\n[Tool] Запрос: {query!r} | {', '.join(stats)} | "
                f"выбрано {len(ranked)} чанков, длина {len(result_body)} симв. | "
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