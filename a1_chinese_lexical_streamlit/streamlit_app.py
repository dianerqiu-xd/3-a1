from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

from nlp_core import (
    POS_GROUPS,
    count_words,
    normalize_text,
    pos_tag,
    segment_with_algorithms,
    summarize_tokens,
)


SAMPLE_TEXT = (
    "ＡＩ正在改变中文ＮＬＰ的学习方式！南京市长江大桥欢迎游客，"
    "繁體中文也可以轉成简体中文。大学生活动中心正在研究生命起源。"
)

AMBIGUOUS_TEXT = "南京市长江大桥欢迎游客。研究生命起源。大学生活动中心很热闹。"


st.set_page_config(
    page_title="多面手中文词法分析 Web 应用",
    page_icon="🔎",
    layout="wide",
)


st.markdown(
    """
    <style>
      :root {
        --ink: #172033;
        --muted: #607087;
        --line: #dbe3ef;
        --panel: #ffffff;
        --paper: #f6f8fb;
      }
      .stApp {
        background:
          linear-gradient(120deg, rgba(45, 212, 191, .12), transparent 34%),
          linear-gradient(240deg, rgba(245, 158, 11, .10), transparent 32%),
          var(--paper);
      }
      .main .block-container {
        padding-top: 1.5rem;
        max-width: 1280px;
      }
      .app-title {
        color: var(--ink);
        font-size: 2.25rem;
        font-weight: 800;
        line-height: 1.12;
        margin: 0 0 .25rem 0;
      }
      .app-subtitle {
        color: var(--muted);
        font-size: 1rem;
        margin-bottom: 1.1rem;
      }
      .metric-strip {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: .75rem;
        margin: .6rem 0 1rem;
      }
      .metric-card {
        border: 1px solid var(--line);
        background: rgba(255,255,255,.84);
        border-radius: 8px;
        padding: .7rem .85rem;
      }
      .metric-card small {
        color: var(--muted);
      }
      .metric-card strong {
        color: var(--ink);
        display: block;
        font-size: 1.35rem;
      }
      .text-panel {
        border: 1px solid var(--line);
        background: rgba(255,255,255,.88);
        border-radius: 8px;
        padding: .85rem;
        min-height: 112px;
        line-height: 1.9;
        color: var(--ink);
        word-break: break-word;
      }
      .tag-token {
        display: inline-flex;
        align-items: center;
        gap: .3rem;
        margin: .18rem .22rem .18rem 0;
        padding: .18rem .48rem;
        border-radius: 7px;
        border: 1px solid var(--tag-color);
        background: color-mix(in srgb, var(--tag-color) 14%, white);
      }
      .tag-token small {
        color: var(--tag-color);
        font-weight: 700;
      }
      .legend-chip {
        display: inline-block;
        margin: .16rem .32rem .16rem 0;
        padding: .16rem .5rem;
        border-radius: 999px;
        color: white;
        font-size: .78rem;
      }
      @media (max-width: 760px) {
        .metric-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .app-title { font-size: 1.7rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_metrics(original: str, normalized: str, tokens: list[str], pos_items: list[dict[str, str]]) -> None:
    unique_pos = len({item["group"] for item in pos_items})
    st.markdown(
        f"""
        <div class="metric-strip">
          <div class="metric-card"><small>原文字符数</small><strong>{len(original)}</strong></div>
          <div class="metric-card"><small>规范化字符数</small><strong>{len(normalized)}</strong></div>
          <div class="metric-card"><small>精确模式词数</small><strong>{len(tokens)}</strong></div>
          <div class="metric-card"><small>词性类别数</small><strong>{unique_pos}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pos_html(pos_items: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for item in pos_items:
        group = item["group"]
        color = POS_GROUPS[group]["color"]
        parts.append(
            f'<span class="tag-token" style="--tag-color:{color}">'
            f'{html.escape(item["word"])} <small>{html.escape(item["flag"])}</small>'
            f"</span>"
        )
    return "".join(parts)


def render_bar_chart(freq_rows: list[dict[str, int | str]]) -> None:
    if not freq_rows:
        st.info("没有可统计的词频。")
        return
    df = pd.DataFrame(freq_rows)
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("词语:N", sort="-y", title="词语"),
            y=alt.Y("频次:Q", title="频次"),
            color=alt.Color("词语:N", legend=None, scale=alt.Scale(scheme="tableau10")),
            tooltip=["词语", "频次"],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, width="stretch")


st.markdown('<h1 class="app-title">多面手中文词法分析 Web 应用</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">把文本规范化、中文分词、词频统计与词性标注串联起来，直观看见计算机如何拆解中文。</div>',
    unsafe_allow_html=True,
)

if "input_text" not in st.session_state:
    st.session_state.input_text = SAMPLE_TEXT

button_col1, button_col2, button_col3 = st.columns([1, 1, 4])
with button_col1:
    if st.button("课堂示例", width="stretch"):
        st.session_state.input_text = SAMPLE_TEXT
with button_col2:
    if st.button("歧义示例", width="stretch"):
        st.session_state.input_text = AMBIGUOUS_TEXT

text = st.text_area(
    "输入中文长文本",
    key="input_text",
    height=155,
    placeholder="请输入一段中文文本，例如：南京市长江大桥欢迎游客。",
)

norm = normalize_text(text)
segments = segment_with_algorithms(norm.final)
accurate_tokens = segments["jieba 精确模式"]
pos_items = pos_tag(norm.final)

render_metrics(norm.original, norm.final, accurate_tokens, pos_items)

tab1, tab2, tab3, tab4 = st.tabs(["文本规范化", "分词与词频", "算法对比", "词性标注"])

with tab1:
    left, right = st.columns(2)
    with left:
        st.subheader("原始输入")
        st.markdown(f'<div class="text-panel">{html.escape(norm.original)}</div>', unsafe_allow_html=True)
        st.subheader("全角转半角 / Unicode 规范化")
        st.markdown(f'<div class="text-panel">{html.escape(norm.width_normalized)}</div>', unsafe_allow_html=True)
    with right:
        st.subheader("简繁转换")
        st.markdown(f'<div class="text-panel">{html.escape(norm.simplified)}</div>', unsafe_allow_html=True)
        st.subheader("清洗特殊符号后的结果")
        st.markdown(f'<div class="text-panel">{html.escape(norm.final)}</div>', unsafe_allow_html=True)

with tab2:
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("jieba 精确模式分词")
        st.markdown(
            f'<div class="text-panel">{" ".join(html.escape(token) for token in accurate_tokens)}</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(pd.DataFrame(count_words(accurate_tokens, top_n=12)), width="stretch", hide_index=True)
    with right:
        st.subheader("高频词 Top 5")
        render_bar_chart(count_words(accurate_tokens, top_n=5))

with tab3:
    st.subheader("多种分词算法效果对比")
    compare_rows = [summarize_tokens(name, tokens) for name, tokens in segments.items()]
    st.dataframe(pd.DataFrame(compare_rows), width="stretch", hide_index=True)
    chart_df = pd.DataFrame(
        {
            "算法": name,
            "词数": len(tokens),
            "单字词数量": sum(1 for token in tokens if len(token) == 1),
        }
        for name, tokens in segments.items()
    ).melt("算法", var_name="指标", value_name="数量")
    compare_chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("算法:N", title=None),
            y=alt.Y("数量:Q", title="数量"),
            color=alt.Color("指标:N", scale=alt.Scale(range=["#0f766e", "#f97316"])),
            tooltip=["算法", "指标", "数量"],
        )
        .properties(height=280)
    )
    st.altair_chart(compare_chart, width="stretch")

with tab4:
    st.subheader("词性标注高亮")
    st.markdown(f'<div class="text-panel">{render_pos_html(pos_items)}</div>', unsafe_allow_html=True)
    legend = "".join(
        f'<span class="legend-chip" style="background:{config["color"]}">{group}</span>'
        for group, config in POS_GROUPS.items()
    )
    st.markdown(legend, unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(pos_items), width="stretch", hide_index=True)
