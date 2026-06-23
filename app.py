import html

import pandas as pd
import streamlit as st

from core.comparison_engine import ComparisonEngine
from utils.chart_builder import (
    create_average_length_chart,
    create_max_length_chart,
    create_speed_chart,
    create_token_count_chart,
    create_token_length_distribution_chart,
)
from utils.dataframe_builder import build_comparison_dataframe
from utils.metrics import (
    build_token_length_distribution,
    calculate_text_statistics,
)


RARE_WORDS = [
    "hihowareyou",
    "tellmeyourself",
    "supercalifragilisticexpialidocious",
]


st.set_page_config(
    page_title="Tokenizer Comparison Dashboard",
    page_icon="T",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1350px; padding-top: 2rem; padding-bottom: 3rem; }
    .token-card { display: flex; flex-wrap: wrap; gap: .45rem; margin: .5rem 0 1rem; }
    .token-pill { background: rgba(75, 139, 245, .16); border: 1px solid rgba(75, 139, 245, .45);
                  border-radius: 999px; color: inherit; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                  font-size: .85rem; padding: .28rem .62rem; }
    .section-note { color: #8b95a7; margin-top: -.55rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_token_cards(tokens):
    """Render token strings as readable, safely escaped pill cards."""
    if not tokens:
        st.caption("No tokens were produced for this input.")
        return

    token_html = "".join(
        f'<span class="token-pill">{html.escape(token)}</span>'
        for token in tokens
    )
    st.markdown(f'<div class="token-card">{token_html}</div>', unsafe_allow_html=True)


with st.sidebar:
    st.header("Controls")
    st.caption("Choose the tokenizers to include in this comparison.")
    use_bert = st.checkbox("BERT (WordPiece)", value=True)
    use_gpt = st.checkbox("GPT (BPE)", value=True)
    use_sentencepiece = st.checkbox("SentencePiece", value=True)
    st.divider()
    st.caption("Speed measures only the primary tokenization call. First runs can be slower while models warm up.")


selected_tokenizers = [
    name
    for name, enabled in {
        "bert": use_bert,
        "gpt": use_gpt,
        "sentencepiece": use_sentencepiece,
    }.items()
    if enabled
]

st.title("Tokenizer Comparison Dashboard")
st.write("Compare WordPiece, byte-pair encoding, and SentencePiece on the same text.")

st.subheader("1. Input")
text = st.text_area(
    "Enter text to tokenize",
    value="Generative AI is changing the world.",
    height=150,
)

if not selected_tokenizers:
    st.warning("Select at least one tokenizer in the sidebar.")

compare_clicked = st.button(
    "Compare Tokenizers",
    type="primary",
    disabled=not selected_tokenizers,
)
demo_mode = st.query_params.get("demo") == "1"

if compare_clicked or demo_mode:
    engine = ComparisonEngine()
    result = engine.compare(text, selected_tokenizers)
    df = build_comparison_dataframe(result)
    text_stats = calculate_text_statistics(text)

    st.divider()
    st.subheader("2. Text Statistics")
    stat_columns = st.columns(4)
    for column, (label, value) in zip(stat_columns, [
        ("Characters", text_stats["characters"]),
        ("Words", text_stats["words"]),
        ("Sentences", text_stats["sentences"]),
        ("Lines", text_stats["lines"]),
    ]):
        column.metric(label, value)

    st.subheader("3. Quick Metrics")
    metric_columns = st.columns(len(result))
    for column, (tokenizer_name, tokenizer_data) in zip(metric_columns, result.items()):
        column.metric(
            f"{tokenizer_name.upper()} Tokens",
            tokenizer_data["metrics"]["token_count"],
        )

    st.subheader("4. Token Output")
    st.caption("Each token is shown as a separate card to make subword boundaries easy to scan.")
    token_columns = st.columns(len(result))
    for column, (tokenizer_name, tokenizer_data) in zip(token_columns, result.items()):
        with column:
            st.markdown(f"#### {tokenizer_name.upper()}")
            render_token_cards(tokenizer_data["tokens"])

    st.subheader("5. Metrics Comparison")
    st.dataframe(df, width="stretch", hide_index=True)

    st.subheader("6. Analytics")
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.plotly_chart(create_token_count_chart(df), width="stretch")
    with chart_right:
        st.plotly_chart(create_speed_chart(df), width="stretch")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.plotly_chart(create_average_length_chart(df), width="stretch")
    with chart_right:
        st.plotly_chart(create_max_length_chart(df), width="stretch")

    distribution = pd.DataFrame(build_token_length_distribution(result))
    if not distribution.empty:
        st.plotly_chart(
            create_token_length_distribution_chart(distribution),
            width="stretch",
        )

    st.subheader("7. Vocabulary Statistics")
    vocabulary_df = pd.DataFrame(engine.vocabulary_statistics(selected_tokenizers))
    st.dataframe(vocabulary_df, width="stretch", hide_index=True)

    st.subheader("8. Rare Word Analysis")
    st.caption("See how each algorithm splits words that are uncommon or not present as one vocabulary entry.")
    requested_rare_word = st.query_params.get("rare_word", RARE_WORDS[0])
    rare_word = st.selectbox(
        "Choose a word",
        RARE_WORDS,
        index=RARE_WORDS.index(requested_rare_word)
        if requested_rare_word in RARE_WORDS else 0,
    )
    oov_result = engine.compare(rare_word, selected_tokenizers)
    oov_columns = st.columns(len(oov_result))
    for column, (tokenizer_name, tokenizer_data) in zip(oov_columns, oov_result.items()):
        with column:
            st.markdown(f"#### {tokenizer_name.upper()}")
            render_token_cards(tokenizer_data["tokens"])

    st.subheader("9. Export")
    st.download_button(
        label="Download comparison CSV",
        data=df.to_csv(index=False),
        file_name="tokenizer_comparison.csv",
        mime="text/csv",
    )
