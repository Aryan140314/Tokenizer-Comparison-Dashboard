def calculate_metrics(tokens):

    cleaned_tokens = []

    for token in tokens:

        token = token.strip()

        if token:
            cleaned_tokens.append(token)

    if not cleaned_tokens:
        return {
            "token_count": 0,
            "avg_length": 0,
            "max_length": 0,
            "min_length": 0
        }

    token_lengths = [
        len(token)
        for token in cleaned_tokens
    ]

    return {
        "token_count": len(cleaned_tokens),
        "avg_length": round(
            sum(token_lengths) / len(token_lengths),
            2
        ),
        "max_length": max(token_lengths),
        "min_length": min(token_lengths)
    }


def calculate_speed(start_time, end_time):

    speed_ms = (end_time - start_time) * 1000

    return round(speed_ms, 4)


def calculate_text_statistics(text):
    """Return lightweight, tokenizer-independent text statistics."""
    import re

    return {
        "characters": len(text),
        "words": len(re.findall(r"\S+", text)),
        "sentences": len(
            [sentence for sentence in re.split(r"[.!?]+", text) if sentence.strip()]
        ),
        "lines": len(text.splitlines()) or 1
    }


def build_token_length_distribution(result):
    """Build records suitable for a token-length histogram."""
    records = []

    for tokenizer_name, tokenizer_data in result.items():
        for token in tokenizer_data["tokens"]:
            cleaned_token = token.strip()
            if cleaned_token:
                records.append({
                    "Tokenizer": tokenizer_name.upper(),
                    "Token Length": len(cleaned_token)
                })

    return records
