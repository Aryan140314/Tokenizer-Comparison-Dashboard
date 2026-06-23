import plotly.express as px


def create_token_count_chart(df):
    """
    Create Token Count Comparison Chart
    """

    fig = px.bar(
        df,
        x="Tokenizer",
        y="Token Count",
        title="Token Count Comparison",
        text="Token Count"
    )

    fig.update_traces(
        textposition="outside"
    )

    fig.update_layout(
        xaxis_title="Tokenizer",
        yaxis_title="Number of Tokens",
        height=500
    )

    return fig


def create_average_length_chart(df):
    """
    Create Average Token Length Chart
    """

    fig = px.bar(
        df,
        x="Tokenizer",
        y="Average Length",
        title="Average Token Length Comparison",
        text="Average Length"
    )

    fig.update_traces(
        textposition="outside"
    )

    fig.update_layout(
        xaxis_title="Tokenizer",
        yaxis_title="Average Token Length",
        height=500
    )

    return fig


def create_max_length_chart(df):
    """
    Create Maximum Token Length Chart
    """

    fig = px.bar(
        df,
        x="Tokenizer",
        y="Max Length",
        title="Maximum Token Length Comparison",
        text="Max Length"
    )

    fig.update_traces(
        textposition="outside"
    )

    fig.update_layout(
        xaxis_title="Tokenizer",
        yaxis_title="Maximum Token Length",
        height=500
    )

    return fig


def create_speed_chart(df):
    """
    Create Tokenizer Speed Comparison Chart
    """

    fig = px.bar(
        df,
        x="Tokenizer",
        y="Speed (ms)",
        title="Tokenizer Speed Comparison",
        text="Speed (ms)"
    )

    fig.update_traces(
        textposition="outside"
    )

    fig.update_layout(
        xaxis_title="Tokenizer",
        yaxis_title="Milliseconds",
        height=420
    )

    return fig


def create_token_length_distribution_chart(distribution_df):
    """Create a histogram of token lengths grouped by tokenizer."""
    fig = px.histogram(
        distribution_df,
        x="Token Length",
        color="Tokenizer",
        barmode="group",
        title="Token Length Distribution",
        labels={"Token Length": "Token Length", "count": "Frequency"}
    )

    fig.update_layout(
        yaxis_title="Frequency",
        height=420
    )

    return fig
