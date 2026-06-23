from transformers import AutoTokenizer


class SentencePieceTokenizer:

    def __init__(self):

        self.tokenizer = AutoTokenizer.from_pretrained(
            "google/mt5-small"
        )

    def tokenize(self, text):

        tokens = self.tokenizer.tokenize(text)

        token_ids = self.tokenizer.convert_tokens_to_ids(
            tokens
        )

        return {
            "tokens": tokens,
            "token_ids": token_ids,
            "token_count": len(tokens)
        }


if __name__ == "__main__":

    tokenizer = SentencePieceTokenizer()

    text = "Generative AI is changing the world"

    result = tokenizer.tokenize(text)

    print(result)