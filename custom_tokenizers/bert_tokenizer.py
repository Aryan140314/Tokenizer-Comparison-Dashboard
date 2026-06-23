from transformers import AutoTokenizer

# Load BERT tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

text = "ChatGPT is awesome"

# Convert text -> tokens
tokens = tokenizer.tokenize(text)

# Convert tokens -> ids
token_ids = tokenizer.convert_tokens_to_ids(tokens)

print("=" * 50)
print("Input Text:")
print(text)

print("\nTokens:")
print(tokens)

print("\nToken IDs:")
print(token_ids)

print("\nToken Count:")
print(len(tokens))
print("=" * 50)
