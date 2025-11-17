import tiktoken
enc = tiktoken.get_encoding("gpt2")
text = "lowest lowestly low  <|endoftext|>"
tokens = enc.encode(text, allowed_special={"<|endoftext|>"})
decoded = enc.decode(tokens)
print("Text:", text)
## Text: lowest lowestly low <|endoftext|>
print("Tokens:", tokens)
## Tokens: [9319, 395, 9016, 306, 1877 ,50256]
print("Decoded:", decoded)
## Decoded: lowest lowestly low  <|endoftext|>
