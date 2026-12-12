"""
partitioner.py - Split a large text into roughly equal chunks.

Rule: a chunk boundary is ONLY ever placed on a whitespace character.
Because `tokenize()` never matches across whitespace, this guarantees that
no word is split between two chunks, so

    tokens(chunk_1) + tokens(chunk_2) + ... == tokens(whole_text)
"""


from __future__ import annotations


def find_split_point(text: str, position: int) -> int:
    """
    Return the first index >= position that is a whitespace character
    (or len(text) if there is none). Cutting the text there cannot split a word.
    """
    length = len(text)
    while position < length and not text[position].isspace():
        position += 1
    return position


def split_text(text: str, num_chunks: int) -> list[str]:
    """
    Divide `text` into `num_chunks` pieces of approximately equal size.

    Always returns exactly `num_chunks` strings (some may be empty when the
    text is tiny), so every worker in a fixed assignment receives a task.
    """
    if num_chunks < 1:
        raise ValueError("num_chunks must be at least 1")

    chunks: list[str] = []
    start = 0
    length = len(text)
    for index in range(1, num_chunks):
        # Ideal (character-based) boundary for this chunk ...
        target = (length * index) // num_chunks
        # ... moved forward to the next whitespace so no word is cut.
        end = find_split_point(text, max(target, start))
        chunks.append(text[start:end])
        start = end
    chunks.append(text[start:])  # the last chunk takes whatever is left
    return chunks
