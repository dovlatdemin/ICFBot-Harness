import uuid
from pathlib import Path

import streamlit as st

from api import MODELS, complete, configured
from chat_input import MAX_BYTES, MAX_TEXT, prepare, redact
from harness import Harness
from streamlit_ui import (apply_style, coding_toggle, icon_button, icon_popover, logo, message_actions, microphone,
                          open_sidebar, response_title, review_document, room_menu, sidebar)

st.set_page_config(page_title="Клинический чат", layout="wide", initial_sidebar_state="expanded")
state = st.session_state


def new_chat():
    ident = uuid.uuid4().hex
    state.rooms[ident] = dict(title="Новый диалог", messages=[], docs=[], mapping={},
                              model="deepseek", question="", opened=None, revision=0,
                              project=state.get("active_project"))
    state.room = ident
    state.mobile_sidebar_open = False


def chat_history(room, stop=None):
    return [{"role": msg["role"], "content": msg["content"]} for msg in room["messages"][:stop]]


state.setdefault("projects", {})
state.setdefault("active_project", None)
state.setdefault("sidebar_view", "chats")
state.setdefault("rail_only", False)
state.setdefault("mobile_sidebar_open", False)
if "rooms" not in state:
    state.rooms = {}
    new_chat()

room = state.rooms[state.room]
sidebar(room, new_chat)
coding = room.get("coding", False)
run = room.get("harness_run")
paused = coding and run is not None and run.stage == "paused"
prefix = f"{state.room}_{room['revision']}"
empty = not (run if coding else room["messages"])
apply_style(empty=empty, compact=state.rail_only, drawer=state.mobile_sidebar_open)

with st.container(horizontal=True, vertical_alignment="center", key="lc_top"):
    if icon_button(st, "Sidebar", "Открыть боковую панель", "mobile_sidebar"):
        state.mobile_sidebar_open = True
        st.rerun()
    choices = list(MODELS)
    with st.container(width=166, key="lc_model_deepseek" if room["model"] == "deepseek" else "lc_model"):
        room["model"] = st.selectbox("Модель", choices, index=choices.index(room["model"]),
                                     format_func=MODELS.__getitem__, label_visibility="collapsed",
                                     key="model_" + state.room)
    if icon_button(st, "Bookmark", "Убрать из закладок" if room.get("bookmarked") else "В закладки", "top_bookmark"):
        room["bookmarked"] = not room.get("bookmarked", False)
        st.rerun()
    with icon_popover(st, "CirclePlus", "Режим чата", "mode"):
        coding_toggle(room, "top")
    st.space("stretch")
    room_menu(st, state.room, room, "top", new_chat)

with st.container(key="lc_chat_content"):
    if empty:
        title = "МКФ-кодирование" if coding else "Чем могу помочь?"
        st.html(f'<h1 class="lc-chat-heading">{logo(room["model"])}{title}</h1>')
    for index, msg in enumerate([] if coding else room["messages"]):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                model = msg.get("model", room["model"])
                response_title(model, MODELS[model])
                st.markdown(msg["content"])
                with st.container(horizontal=True, gap=None, vertical_alignment="center", key=f"lc_actions_{index}"):
                    message_actions(msg["content"])
                    if icon_button(st, "Pencil", "Редактировать запрос", f"edit_{index}", type="tertiary"):
                        room.update(question=room["messages"][index - 1]["content"], edit_at=index - 1,
                                    revision=room["revision"] + 1)
                        st.rerun()
                    if icon_button(st, "GitFork", "Продолжить в новом диалоге", f"fork_{index}", type="tertiary"):
                        new_chat()
                        state.rooms[state.room].update(title=f"Ветвь: {room['title']}"[:80], model=room["model"],
                                                       messages=[dict(entry) for entry in room["messages"][:index + 1]])
                        st.rerun()
                    for mark, glyph, label in [
                        ("up", "ThumbsUp", "Полезно"), ("down", "ThumbsDown", "Не помогло"),
                    ]:
                        selected = msg.get("feedback") == mark
                        if icon_button(st, glyph, label, f"feedback_{mark}_{index}",
                                       type="primary" if selected else "tertiary"):
                            msg["feedback"] = None if selected else mark
                            st.rerun()
                    if icon_button(st, "RefreshCw", "Повторить ответ", f"retry_{index}", type="tertiary",
                                   disabled=index != len(room["messages"]) - 1):
                        try:
                            with st.spinner("Модель отвечает…"):
                                reply = complete(chat_history(room, index), model=room["model"])
                        except Exception:
                            st.error("Не удалось повторить ответ.")
                        else:
                            msg.update(content=reply, feedback=None, model=room["model"])
                            st.rerun()
            else:
                st.text(msg["content"])
    if error := room.pop("error", None):
        st.error(error)
    if coding and run is not None:
        if run.stop_reason != "pii_detected" and room.get("harness_question"):
            with st.chat_message("user"):
                st.text(room["harness_question"])
        response_title(room["harness_model"], "МКФ · Harness")
        if run.stage == "stopped":
            explanations = {
                "red_flag": "Обнаружен тревожный признак.",
                "out_of_scope": "Запрос выходит за рамки МКФ-кодирования.",
                "pii_detected": "Обнаружены персональные данные.",
                "no_functional_facts": "Дополните выписку сведениями о функционировании.",
                "not_in_base": "Нет в базе.",
                "max_steps": "Исчерпан лимит шагов.",
                "tool_unavailable": "Справочник МКФ недоступен. Проверьте подключение и параметры ВОЗ.",
            }
            st.warning(f"Остановка на шаге {run.step} · `{run.stop_reason}`\n\n"
                       + explanations.get(run.stop_reason, "Прогон остановлен."))
        elif paused:
            pending = run.pending_action
            st.warning(f"Пауза на шаге {pending['step']} · `ask`")
            if pending["kind"] == "tool":
                st.text(f"Разрешить {pending['tool']}? "
                        + ", ".join(pending["arguments"].get("queries", [])))
            else:
                st.text("Верификатор отклонил следующие варианты. Включить их в результат?")
                for case in run.disputed:
                    row = run.candidates[case["fact"]][case["index"]]
                    st.text(f"{row['code']} — {row['title']}")
                    st.text(case["reason"])
                    st.text(run.facts[case["fact"]]["evidence"])
                    for fragment in case["evidence"]:
                        st.text(f"[{fragment['fragment_id']}] {fragment['text']}")
            yes, no = st.columns(2)
            key = f"{run.id}_{pending['step']}"
            allow = yes.button("Разрешить", key="allow_" + key)
            deny = no.button("Отклонить", key="deny_" + key)
            if allow or deny:
                try:
                    with st.spinner("Продолжается МКФ-кодирование…"):
                        Harness(model=room["harness_model"]).resume(run, allow)
                except OSError:
                    Harness.stop(run, "trace_error")
                st.rerun()
        elif run.stage == "done":
            for result in run.answer:
                st.text(result["fact"])
                for i, row in enumerate(result["codes"]):
                    ids = ", ".join(f"[{ident}]" for ident in row["fragment_ids"])
                    label = "Основной" if i == 0 else "Альтернатива"
                    st.text(f"{label} · {row['code']} — {row['title']}  {ids}")
                if result["status"] == "not_in_base":
                    st.caption("Нет в базе.")
                elif result["status"] == "no_code":
                    st.caption("Подходящий код не подтверждён.")
        with st.expander("Трасса Harness"):
            for entry in run.trace:
                st.json(entry, expanded=False)

if room["opened"] is not None:
    review_document(room, prefix)

with st.bottom:
    with st.container(border=True, key="composer"):
        with st.container(horizontal=True, vertical_alignment="center"):
            with icon_popover(st, "Paperclip", "Документ", "upload_" + prefix, inline=True):
                uploads = st.file_uploader("Прикрепить документы", type=["pdf","png","jpg","jpeg","txt","json"],
                                           accept_multiple_files=True, key="files_" + prefix)
            if icon_button(st, "Search", "Поиск", "search", inline=True, type="tertiary"):
                open_sidebar("research")
                st.rerun()
            for idx, doc in enumerate(room["docs"]):
                if icon_button(st, "Paperclip", doc["label"], f"doc_{prefix}_{idx}", inline=True):
                    room["opened"] = idx
                    st.rerun()
        room["question"] = st.text_area("Сообщение", value=room["question"],
                                        placeholder=f"Сообщение {MODELS[room['model']]}", height=68,
                                        label_visibility="collapsed", key="input_"+prefix)
        ready = configured(room["model"])
        with st.container(horizontal=True, vertical_alignment="center", key="lc_composer_actions"):
            with icon_popover(st, "Plus", "Инструменты", "tools"):
                if icon_button(st, "Brain", "МКФ · Harness", "from_composer", inline=True, type="tertiary"):
                    room["coding"] = not coding
                    st.rerun()
                if icon_button(st, "Calculator", "Шкалы MCP", "from_composer", inline=True, type="tertiary"):
                    open_sidebar("scales")
                    st.rerun()
            if coding:
                st.caption("МКФ · Harness")
            elif "edit_at" in room:
                if icon_button(st, "X", "Отменить редактирование", "cancel_edit", inline=True, type="tertiary"):
                    room.pop("edit_at")
                    room.update(question="", revision=room["revision"] + 1)
                    st.rerun()
            st.space("stretch")
            microphone()
            send = icon_button(st, "ArrowUp", "↑", "send", type="primary",
                               disabled=paused or not ready or not (room["docs"] or room["question"].strip()))
        if not ready:
            st.caption("Укажите ключ выбранной модели в локальном .env.")

if uploads:
    mapping = room["mapping"].copy()
    try:
        with st.spinner("Распознавание и обезличивание…"):
            if sum(f.size for f in uploads) > MAX_BYTES:
                raise ValueError
            batch = []
            for f in uploads:
                text = prepare("", [(f.name, f.getvalue())], mapping)
                label = f"Документ {1+len(room['docs'])+len(batch)} · {Path(f.name).suffix[1:].upper()}"
                batch.append(dict(label=label, text=text, reviewed=text))
    except Exception:
        room["error"] = "Не удалось обработать вложение. Проверьте формат, размер и читаемость документа."
    else:
        room["opened"] = len(room["docs"])
        room["docs"].extend(batch)
        room["mapping"] = mapping
    room["revision"] += 1
    st.rerun()

if send:
    try:
        mapping = room["mapping"].copy()
        changed = False
        for idx, doc in enumerate(room["docs"]):
            if doc["text"] != doc["reviewed"]:
                clean = redact(doc["text"], mapping)
                if clean != doc["text"]:
                    changed = True
                    room["opened"] = idx
                doc.update(text=clean, reviewed=clean)
        question = room["question"].strip()
        clean = redact(question, mapping) if question else ""
        room["mapping"] = mapping
        if changed or clean != question:
            room["question"] = clean
            room["revision"] += 1
            st.rerun()
        body = "\n\n".join(filter(None,[clean, *(d["text"] for d in room["docs"])]))
        if not body or len(body)>MAX_TEXT:
            raise ValueError
        message = {"role":"user","content":body}
        if coding:
            with st.spinner("МКФ-кодирование…"):
                room["harness_model"] = room["model"]
                room["harness_run"] = Harness(model=room["model"]).start(body)
                room["harness_question"] = clean if room["harness_run"].stop_reason != "pii_detected" else ""
        else:
            with st.spinner("Модель отвечает…"):
                answer = complete([*chat_history(room, room.get("edit_at")), message], model=room["model"])
    except Exception:
        st.error("Не удалось отправить сообщение. Проверьте объём текста, ключ и соединение.")
    else:
        if room["title"] == "Новый диалог" and not room["messages"]:
            room["title"] = (clean or room["docs"][0]["label"])[:48]
        if not coding:
            if "edit_at" in room:
                del room["messages"][room.pop("edit_at"):]
            room["messages"].extend([message, {"role":"assistant","content":answer,"model":room["model"]}])
        room.update(question="",docs=[],opened=None,revision=room["revision"]+1)
        st.rerun()
