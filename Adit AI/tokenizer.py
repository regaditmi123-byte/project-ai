"""Character tokenizer: every different character gets a number."""


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        if not self.chars:
            raise ValueError("Tokenizer needs at least one character")
        self.stoi = {character: index for index, character in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        if not text:
            raise ValueError("Cannot build a tokenizer from empty text")
        return cls(sorted(set(text)))

    def encode(self, text):
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.chars[index] for index in ids if 0 <= index < len(self.chars))
