"""LibreChat icon outlines and Streamlit presentation helpers."""

import json
from html import escape
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import streamlit as st


ASSETS = Path(__file__).with_name("streamlit_ui")
ICONS = json.loads((ASSETS / "icons.json").read_text(encoding="utf-8"))
CSS = (ASSETS / "chat.css").read_text(encoding="utf-8")


def icon_styles():
    rules = []
    for name, svg in ICONS.items():
        url = f'url("data:image/svg+xml,{quote(svg, safe="")}")'
        rules.append(
            f'[class*="st-key-i_{name}_"], .lc-static-{name} {{ --lc-icon: {url}; }}'
        )
    return "\n".join(rules)


ICON_STYLES = icon_styles()


def apply_style(*, empty, compact, drawer):
    classes = "lc-layout " + ("lc-empty " if empty else "") + ("lc-compact " if compact else "")
    if drawer:
        classes += "lc-drawer-open"
    provider = quote(ICONS["DeepSeek"], safe="")
    st.html(f'<style>:root{{--lc-provider:url("data:image/svg+xml,{provider}")}}'
            f'{CSS}\n{ICON_STYLES}</style><span class="{classes}" hidden></span>')


def icon_button(target, icon, label, key, *, inline=False, **options):
    return target.button(label, key=f"i_{icon}_{'text' if inline else 'only'}_{key}",
                         help=label, **options)


def icon_popover(target, icon, label, key, *, inline=False):
    return target.popover(label, key=f"i_{icon}_{'text' if inline else 'only'}_{key}", help=label)


def logo(name):
    glyph = "DeepSeek" if name == "deepseek" else "Bot"
    return f'<span class="lc-glyph lc-static-{glyph}" aria-hidden="true"></span>'


def response_title(model, title):
    st.html(f'<div class="lc-response-title">{logo(model)}{escape(title)}</div>')


def message_actions(text):
    # The browser reads the escaped text from a DOM node for copy/read-aloud.
    st.html(
        '<div class="lc-message-actions">'
        f'<span hidden>{escape(text)}</span>'
        '<button class="lc-static-Volume2" type="button" aria-label="Прочитать вслух" title="Прочитать вслух"></button>'
        '<button class="lc-static-Copy" type="button" aria-label="Копировать ответ" title="Копировать ответ"></button>'
        '<script>{for (const area of document.querySelectorAll(".lc-message-actions:not([data-bound])")) {'
        'area.dataset.bound = "true"; const [read, copy] = area.querySelectorAll("button");'
        'const text = area.querySelector("span").textContent;'
        'read.addEventListener("click", () => {const synth = window.speechSynthesis;'
        'if (!synth) return; if (synth.speaking) {synth.cancel(); return;}'
        'const voice = new SpeechSynthesisUtterance(text); voice.lang = "ru-RU";'
        'const local = synth.getVoices().find(v => v.localService && v.lang.startsWith("ru"));'
        'if (local) {voice.voice = local; synth.speak(voice);} else {read.title = "Локальный русский голос недоступен";}});'
        'copy.addEventListener("click", async () => {try {await navigator.clipboard.writeText(text);'
        'copy.title = "Скопировано";} catch {copy.title = "Копирование недоступно";}});}}</script></div>',
        unsafe_allow_javascript=True,
    )


def microphone():
    st.html(ASSETS / "microphone.html", width="content", unsafe_allow_javascript=True)


def open_sidebar(view):
    st.session_state.sidebar_view = view
    st.session_state.rail_only = False


def coding_toggle(room, key):
    key = f"coding_{key}_{st.session_state.room}"
    if key in st.session_state and st.session_state[key] != room.get("coding", False):
        st.session_state[key] = room.get("coding", False)
    st.checkbox("МКФ · Harness", value=room.get("coding", False), key=key,
                on_change=lambda: room.update(coding=st.session_state[key]))


@st.dialog("Новый проект")
def create_project(new_chat):
    state = st.session_state
    with st.form("project_form"):
        title = st.text_input("Название")
        if st.form_submit_button("Создать", type="primary") and title.strip():
            project = uuid4().hex
            state.projects[project] = title.strip()[:80]
            state.active_project = project
            new_chat()
            st.rerun()


@st.dialog("Клинический документ", width="medium", dismissible=False)
def review_document(room, prefix):
    idx = room["opened"]
    doc = room["docs"][idx]
    st.html(f'<div class="lc-review-title">{escape(doc["label"])}</div>')
    doc["text"] = st.text_area("Обезличенный текст", value=doc["text"], height=305,
                               key=f"review_{prefix}_{idx}")
    st.caption("Проверьте имена, учреждения, адреса и номера.")
    remove, close, insert = st.columns([1.2, 1, 1.6])
    if remove.button("Убрать вложение"):
        room["docs"].pop(idx)
        room.update(opened=None, revision=room["revision"] + 1)
        st.rerun()
    closed = close.button("Закрыть")
    saved = insert.button("Вставить в сообщение", type="primary")
    if closed or saved:
        room["opened"] = None
        st.rerun()


def room_menu(container, ident, chat, suffix, new_chat):
    with icon_popover(container, "Ellipsis", "Действия с диалогом", suffix):
        title = st.text_input("Название", value=chat["title"], key=f"rename_{suffix}",
                              label_visibility="collapsed")
        if icon_button(st, "Pencil", "Переименовать", f"rename_{suffix}", inline=True) and title.strip():
            chat["title"] = title.strip()[:80]
            st.rerun()
        bookmark = "Убрать из закладок" if chat.get("bookmarked") else "В закладки"
        if icon_button(st, "Bookmark", bookmark, f"bookmark_{suffix}", inline=True):
            chat["bookmarked"] = not chat.get("bookmarked", False)
            st.rerun()
        archived = chat.get("archived", False)
        if icon_button(st, "Archive", "Восстановить" if archived else "Архивировать",
                       f"archive_{suffix}", inline=True):
            chat["archived"] = not archived
            if not archived and st.session_state.room == ident:
                new_chat()
            st.rerun()


def chat_list(view, new_chat):
    state = st.session_state
    filtered = ""
    archived = False
    if view == "chats":
        projects, tools = st.columns([4, 1])
        projects.html('<div class="lc-section">Проекты <span class="lc-static-ChevronDown"></span></div>')
        with icon_popover(tools, "FolderOpen", "Проекты", "projects"):
            if st.button("Все диалоги", disabled=state.active_project is None):
                state.active_project = None
                st.rerun()
        if icon_button(st, "FolderPlus", "Новый проект", "new_project", inline=True, type="tertiary"):
            create_project(new_chat)
        for key, title in state.projects.items():
            if icon_button(st, "Folder", title, "project_" + key, inline=True, type="tertiary",
                           width="stretch"):
                state.active_project = None if state.active_project == key else key
                st.rerun()
        chats, search = st.columns([4, 1])
        chats.html('<div class="lc-section">Диалоги <span class="lc-static-ChevronDown"></span></div>')
        with icon_popover(search, "ListFilter", "Фильтр диалогов", "history_filter"):
            filtered = st.text_input("Поиск по названию").strip().casefold()
            archived = st.checkbox("Показать архив")
    else:
        st.subheader("Закладки")

    chats = [(ident, chat) for ident, chat in reversed(state.rooms.items())
             if bool(chat.get("archived")) == archived
             and (view != "bookmarks" or chat.get("bookmarked"))
             and (view == "bookmarks" or state.active_project is None
                  or chat.get("project") == state.active_project)
             and filtered in chat["title"].casefold()
             and (chat["messages"] or chat.get("harness_run") or chat.get("bookmarked") or archived)]
    if not chats:
        empty_text = "Нет закладок" if view == "bookmarks" else "Нет диалогов"
        st.html('<div class="lc-empty-history">'
                f'<span class="lc-static-MessageSquareDashed"></span>{empty_text}</div>')
        return
    if view == "chats" and not archived:
        st.caption("Сегодня")
    for ident, chat in chats:
        item, more = st.columns([7, 1])
        if icon_button(item, "DeepSeek" if chat["model"] == "deepseek" else "Bot", chat["title"],
                       "room_" + ident, inline=True, width="stretch",
                       type="primary" if ident == state.room else "tertiary"):
            state.room = ident
            state.mobile_sidebar_open = False
            st.rerun()
        room_menu(more, ident, chat, "row_" + ident, new_chat)


def sidebar(room, new_chat):
    state = st.session_state
    with st.sidebar, st.container(key="lc_rail"):
        label = "Закрыть боковую панель" if state.mobile_sidebar_open else "Свернуть или раскрыть панель"
        if icon_button(st, "Sidebar", label, "sidebar", type="tertiary"):
            if state.mobile_sidebar_open:
                state.mobile_sidebar_open = False
            else:
                state.rail_only = not state.rail_only
            st.rerun()
        icon_button(st, "SquarePen", "Новый диалог", "new_chat", type="tertiary", on_click=new_chat)
        for view, icon, label in [
            ("chats", "MessagesSquare", "История диалогов"),
            ("scales", "Calculator", "Шкалы MCP"),
            ("research", "ScrollText", "Поиск по справочникам"),
            ("coding", "Brain", "МКФ · Harness"),
            ("bookmarks", "Bookmark", "Закладки"),
            ("documents", "Paperclip", "Вложения"),
        ]:
            icon_button(st, icon, label, f"nav_{view}", type="primary" if state.sidebar_view == view
                        else "tertiary", on_click=open_sidebar, args=(view,))

    if state.rail_only:
        return
    with st.sidebar, st.container(key="lc_navigation"):
        if state.sidebar_view in {"chats", "bookmarks"}:
            chat_list(state.sidebar_view, new_chat)
        elif state.sidebar_view == "coding":
            st.subheader("МКФ · Harness")
            coding_toggle(room, "sidebar")
        elif state.sidebar_view == "documents":
            st.subheader("Вложения")
            if not room["docs"]:
                st.caption("Добавьте документ под полем ввода.")
            for idx, doc in enumerate(room["docs"]):
                if icon_button(st, "Paperclip", doc["label"], f"sidebar_doc_{idx}", inline=True):
                    room["opened"] = idx
                    st.rerun()
        elif state.sidebar_view == "research":
            research_panel()
        elif state.sidebar_view == "scales":
            scales_panel()


def research_panel():
    from hooks import PIIDetected, post_read
    from librechat.research_tools import search_catalog

    st.subheader("Поиск")
    source = st.segmented_control("Справочник", ["МКФ", "PubMed"], default="МКФ")
    with st.form("research"):
        query = st.text_input("Поисковый запрос", max_chars=180)
        if st.form_submit_button("Найти", type="primary") and query.strip():
            try:
                post_read(query)
                st.session_state.research_result = post_read(
                    search_catalog("pubmed" if source == "PubMed" else "icf", query)
                )
            except PIIDetected:
                st.session_state.research_result = {"message": "Обнаружены персональные данные."}
            except ValueError:
                st.session_state.research_result = {"message": "Проверьте формулировку запроса."}
    result = st.session_state.get("research_result")
    if not result:
        return
    if result.get("status") == "verified":
        st.text(f'{result["code"]} — {result["title"]}')
    elif result.get("articles"):
        for article in result["articles"]:
            with st.expander(f'PMID {article["pmid"]}'):
                st.text(article["title"] or "")
                st.text(article["abstract"])
    elif result.get("candidates"):
        for row in result["candidates"]:
            st.text(f'{row["code"]} — {row["title"]}')
    else:
        st.caption(result.get("message", "Ничего не найдено."))


def scales_panel():
    from librechat.rehab_tools import explain_shrm, list_rehab_scales, score_mrs, score_rmi

    st.subheader("Шкалы MCP")
    catalogue = list_rehab_scales()
    scale = st.radio("Шкала", ["mrs", "rmi", "shrm"], format_func=lambda key: catalogue[key]["title"])
    options = {None: "Нет данных", True: "Да", False: "Нет"}
    reported = scale == "mrs" and st.toggle("Баллы уже указаны в выписке", key="reported_mrs")
    with st.form(f"scale_{scale}"):
        if scale == "mrs":
            value = st.selectbox("Оценка mRS", range(7), disabled=not reported)
            arguments = {
                key: st.radio(prompt, options, format_func=options.__getitem__,
                              horizontal=True, key=f"mrs_{key}", disabled=reported)
                for key, prompt in catalogue["mrs"]["questions"].items()
            }
        elif scale == "rmi":
            answers = [st.radio(prompt, options, format_func=options.__getitem__,
                                horizontal=True, key=f"rmi_{i}")
                       for i, prompt in enumerate(catalogue["rmi"]["items"])]
        else:
            value = st.selectbox("Подтверждённая оценка ШРМ", range(7))
        submitted = st.form_submit_button("Показать результат", type="primary")
    if submitted:
        if scale == "mrs":
            result = score_mrs(reported_score=value) if reported else score_mrs(**arguments)
        elif scale == "rmi":
            result = score_rmi(answers)
        else:
            result = explain_shrm(value)
        if result["status"] == "ok":
            st.text(f'{result["score"]} / {result["maximum"]} · {result["description"]}')
            st.link_button("Источник", result["source"])
        else:
            st.warning("Нужны дополнительные сведения")
            for question in result["questions"]:
                st.text(question)
