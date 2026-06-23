from transformers import AutoTokenizer
import tiktoken
import time

from custom_tokenizers.sentencepiece_tokenizer import (
    SentencePieceTokenizer
)

from utils.metrics import calculate_metrics, calculate_speed


class ComparisonEngine:

    def __init__(self):

        # BERT
        self.bert = AutoTokenizer.from_pretrained(
            "bert-base-uncased"
        )

        # GPT
        self.gpt = tiktoken.get_encoding(
            "cl100k_base"
        )

        # SentencePiece
        self.sentencepiece = (
            SentencePieceTokenizer()
        )

    def compare(self, text, selected_tokenizers=None):

        selected_tokenizers = set(
            selected_tokenizers or ["bert", "gpt", "sentencepiece"]
        )
        result = {}

        # ==========================
        # BERT
        # ==========================

        if "bert" in selected_tokenizers:
            bert_start = time.perf_counter()

            bert_tokens = self.bert.tokenize(text)

            bert_end = time.perf_counter()

            bert_metrics = calculate_metrics(bert_tokens)
            bert_metrics["speed_ms"] = calculate_speed(
                bert_start, bert_end
            )
            result["bert"] = {
                "tokens": bert_tokens,
                "metrics": bert_metrics
            }

        # ==========================
        # GPT
        # ==========================

        if "gpt" in selected_tokenizers:
            gpt_start = time.perf_counter()

            gpt_ids = self.gpt.encode(text)

            gpt_end = time.perf_counter()

            gpt_tokens = [
                self.gpt.decode([token])
                for token in gpt_ids
            ]

            gpt_metrics = calculate_metrics(gpt_tokens)
            gpt_metrics["speed_ms"] = calculate_speed(
                gpt_start, gpt_end
            )
            result["gpt"] = {
                "tokens": gpt_tokens,
                "metrics": gpt_metrics
            }

        # ==========================
        # SentencePiece
        # ==========================

        if "sentencepiece" in selected_tokenizers:
            sp_start = time.perf_counter()

            sentencepiece_result = self.sentencepiece.tokenize(text)

            sp_end = time.perf_counter()

            sentencepiece_tokens = sentencepiece_result["tokens"]

            sentencepiece_metrics = calculate_metrics(sentencepiece_tokens)
            sentencepiece_metrics["speed_ms"] = calculate_speed(
                sp_start, sp_end
            )
            result["sentencepiece"] = {
                "tokens": sentencepiece_tokens,
                "metrics": sentencepiece_metrics
            }

        return result

    def vocabulary_statistics(self, selected_tokenizers=None):
        """Return the algorithm and vocabulary size for each enabled tokenizer."""
        selected_tokenizers = set(
            selected_tokenizers or ["bert", "gpt", "sentencepiece"]
        )
        statistics = []

        if "bert" in selected_tokenizers:
            statistics.append({
                "Tokenizer": "BERT",
                "Algorithm Type": "WordPiece",
                "Vocabulary Size": len(self.bert)
            })
        if "gpt" in selected_tokenizers:
            statistics.append({
                "Tokenizer": "GPT",
                "Algorithm Type": "Byte Pair Encoding (BPE)",
                "Vocabulary Size": self.gpt.n_vocab
            })
        if "sentencepiece" in selected_tokenizers:
            statistics.append({
                "Tokenizer": "SentencePiece",
                "Algorithm Type": "SentencePiece (Unigram)",
                "Vocabulary Size": len(self.sentencepiece.tokenizer)
            })

        return statistics


if __name__ == "__main__":

    engine = ComparisonEngine()

    result = engine.compare(
        "Generative AI is changing the world"
    )

    print(result)
