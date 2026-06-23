import tiktoken

# Load GPT tokenizer
tokenizer = tiktoken.get_encoding("cl100k_base")

text = "Generative AI is changing the world"

# Text -> Token IDs
token_ids = tokenizer.encode(text)

# Token IDs -> Tokens
tokens = [
    tokenizer.decode([token_id])
    for token_id in token_ids
]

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