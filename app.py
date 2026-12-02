"""Streamlit 应用：上传建库 + 问问助教 + 刷题模式。

- 上传 PDF / Word → 解析 → 切片 → 向量化 → 入库；
- TAB1 问问助教：RAG 流式问答；
- TAB2 刷题模式：输入主题出单选题并作答。
"""

import asyncio
import re
import tempfile
from pathlib import Path

import streamlit as st

from core.parse import parse_pdf, parse_word, ParseError, EmptyTextError
from core.chunk import split_text
from core.embed import get_embedding
from core.store import add_to_chroma
from core.rag import ask_agent
from core.quize import generate_quize

# ---------- 页面配置 ----------
st.set_page_config(
    page_title="课程资料复习 Agent",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    '<h1 style="color:#1a56db; margin-bottom:0;">📚 课程资料复习 Agent</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p style="color:#6b7280; margin-top:0;">上传资料建库 → 问问助教 / 刷题模式</p>',
    unsafe_allow_html=True,
)
st.divider()


# ---------- 工具函数 ----------
async def _embed_chunks(chunks: list[dict], on_progress=None) -> list[list[float]]:
    """批量向量化切片（内部按 10 条一批、多批并发）。"""
    texts = [c["content"] for c in chunks]
    return await get_embedding(texts, on_progress=on_progress)


def _run_stream(question: str) -> str:
    """流式显示 ask_agent 的回答，返回完整文本（供持久化）。"""
    placeholder = st.empty()
    full = ""
    try:

        async def _run():
            nonlocal full
            async for chunk in ask_agent(question):
                full += chunk
                placeholder.markdown(full + " ▍")
            placeholder.markdown(full)

        asyncio.run(_run())
    except Exception as exc:
        full = f"出错了：{exc}"
        placeholder.error(full)
    return full


def _answer_index(answer: str, options: list):
    """把 A/B/C/D 答案转成选项下标；不是单字母时返回 None。"""
    a = (answer or "").strip().upper()
    if len(a) == 1 and "A" <= a <= "Z":
        idx = ord(a) - ord("A")
        if 0 <= idx < len(options):
            return idx
    return None


def _render_quiz(questions: list, gen: int) -> None:
    """把题目渲染成可点选的单选题。"""
    for i, q in enumerate(questions, start=1):
        st.markdown(f"#### 第 {i} 题")
        st.markdown(f"**{q['stem']}**")
        choice = st.radio(
            "选择你的答案",
            options=q["options"],
            key=f"quiz_{gen}_q{i}",
            index=None,
        )
        if choice is not None:
            idx = _answer_index(q["answer"], q["options"])
            if idx is not None:
                if choice == q["options"][idx]:
                    st.success(f"✅ 回答正确！答案：{q['answer']}")
                else:
                    st.error(f"❌ 回答错误，正确答案：{q['answer']}")
            else:
                st.info(f"参考答案：{q['answer']}")
            with st.expander("查看解析"):
                st.write(q["explanation"])
                refs = q.get("source_refs")
                if refs:
                    st.caption("参考来源：" + "、".join(str(r) for r in refs))


# ---------- 上传建库 ----------
st.subheader("第一步：上传资料建库")
uploaded = st.file_uploader(
    "选择资料文件",
    type=["pdf", "docx", "doc"],
    accept_multiple_files=False,
)

if uploaded is not None:
    name = uploaded.name
    suffix = Path(name).suffix.lower()
    data = uploaded.getvalue()

    st.markdown(f"**文件名：** {name} 　·　 **大小：** {len(data) / 1024 / 1024:.2f} MB")

    if st.button("开始建库"):
        text = None
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, mode="wb") as tmp:
                tmp.write(data)
                tmp_path = tmp.name

            with st.spinner("正在解析文本…"):
                if suffix == ".pdf":
                    text = parse_pdf(tmp_path)
                elif suffix in (".docx", ".doc"):
                    text = parse_word(tmp_path)
                else:
                    raise ParseError(f"不支持的文件格式：{suffix or '未知'}，仅支持 .pdf / .docx。")

            with st.spinner("正在切片…"):
                prefix = re.sub(r"\W+", "_", Path(name).stem) or "doc"
                chunks = split_text(text, prefix=prefix)

            # 向量化进度条 + 状态提示
            progress_bar = st.progress(0.0)
            st.caption("正在请求向量化…")

            def _on_progress(done: int, total: int) -> None:
                progress_bar.progress(done / total)

            embeddings = asyncio.run(_embed_chunks(chunks, on_progress=_on_progress))
            progress_bar.progress(1.0)

            with st.spinner("正在写入向量库…"):
                stored = add_to_chroma(chunks, embeddings)

            st.success("知识库创建成功！")
            st.info(f"共解析 {len(text)} 字 → 切成 {len(chunks)} 块 → 入库 {stored} 条向量。")

        except EmptyTextError as exc:
            st.error(f"解析失败或文件为空：{exc}")
        except ParseError as exc:
            st.error(f"解析失败：{exc}")
        except Exception as exc:
            st.error(f"建库失败：{exc}")
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)

st.divider()


# ---------- 两个标签页 ----------
tab1, tab2 = st.tabs(["💬 问问助教", "📝 刷题模式"])

with tab1:
    st.markdown("基于你上传的资料提问，回答会标注引用来源。")
    question = st.text_input(
        "输入你的问题",
        key="ask_input",
        placeholder="例如：这门课第三章讲了什么？",
    )

    if st.button("提问", key="ask_btn"):
        if not question.strip():
            st.warning("请先输入问题。")
        else:
            st.session_state["ask_pending"] = question.strip()
            st.session_state["ask_answer"] = None

    # 有待处理的问题：流式回答并保存；否则展示已保存的回答
    if st.session_state.get("ask_pending"):
        q = st.session_state["ask_pending"]
        st.session_state["ask_pending"] = None
        st.session_state["ask_answer"] = _run_stream(q)
    elif st.session_state.get("ask_answer"):
        st.markdown(st.session_state["ask_answer"])


with tab2:
    st.markdown("输入章节 / 主题，生成基于资料的单选题并作答。")
    topic = st.text_input(
        "输入要出题的章节 / 主题",
        key="quiz_topic",
        placeholder="例如：微积分第三章 导数",
    )
    num = st.number_input("出题数量", min_value=1, max_value=10, value=3, step=1, key="quiz_num")

    if st.button("出题", key="quiz_btn"):
        if not topic.strip():
            st.warning("请先输入要出题的主题。")
        else:
            with st.spinner("正在生成题目…"):
                result = asyncio.run(generate_quize(topic.strip(), int(num)))
            if isinstance(result, str):
                st.session_state["quiz_error"] = result
                st.session_state["quiz_questions"] = None
            else:
                st.session_state["quiz_questions"] = result
                st.session_state["quiz_error"] = None
                st.session_state["quiz_gen"] = st.session_state.get("quiz_gen", 0) + 1

    # 每次 rerun 都渲染，保证选中选项后题目不消失
    if st.session_state.get("quiz_error"):
        st.error(st.session_state["quiz_error"])
    elif st.session_state.get("quiz_questions"):
        gen = st.session_state.get("quiz_gen", 0)
        st.success(f"已生成 {len(st.session_state['quiz_questions'])} 道题")
        _render_quiz(st.session_state["quiz_questions"], gen)
