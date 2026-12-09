"""HW05 - Tokenization.

Implement the spec in spec.pdf. The public API of this file is:

    tokenize(text)
    build_vocabulary(token_lists, max_size)
    texts_to_indices(token_lists, word_to_idx)
    pad_sequences(index_lists, max_len, pad_value)
    count_pairs(sequences)
    most_frequent_pair(counts)
    merge_pair(symbols, pair)
    learn_merges(texts, num_merges)
    encode(text, merges)
    decode(tokens)

Restrictions: no numpy, no tokenizer libraries (tokenizers, transformers,
sentencepiece, tiktoken).

Run tests:   uv run pytest
Check score: uv run python score.py
"""

from __future__ import annotations

import string

import torch

UNK_TOKEN = "<unk>"

# -- Part 1: The word-level pipeline -------------------------------------------


def tokenize(text: str) -> list[str]:
    """See spec.pdf."""
    raise NotImplementedError("Implement tokenize()")


def build_vocabulary(
    token_lists: list[list[str]],
    max_size: int,
) -> tuple[dict[str, int], dict[int, str]]:
    """See spec.pdf."""
    raise NotImplementedError("Implement build_vocabulary()")


def texts_to_indices(
    token_lists: list[list[str]],
    word_to_idx: dict[str, int],
) -> list[list[int]]:
    """See spec.pdf."""
    raise NotImplementedError("Implement texts_to_indices()")


def pad_sequences(
    index_lists: list[list[int]],
    max_len: int,
    pad_value: int = 0,
) -> torch.Tensor:
    """See spec.pdf."""
    raise NotImplementedError("Implement pad_sequences()")


# -- Part 2: Byte pair encoding -------------------------------------------------


def count_pairs(sequences: list[list[str]]) -> dict[tuple[str, str], int]:
    """See spec.pdf."""
    raise NotImplementedError("Implement count_pairs()")


def most_frequent_pair(counts: dict[tuple[str, str], int]) -> tuple[str, str] | None:
    """See spec.pdf."""
    raise NotImplementedError("Implement most_frequent_pair()")


def merge_pair(symbols: list[str], pair: tuple[str, str]) -> list[str]:
    """See spec.pdf."""
    raise NotImplementedError("Implement merge_pair()")


def learn_merges(texts: list[str], num_merges: int) -> list[tuple[str, str]]:
    """See spec.pdf."""
    raise NotImplementedError("Implement learn_merges()")


def encode(text: str, merges: list[tuple[str, str]]) -> list[str]:
    """See spec.pdf."""
    raise NotImplementedError("Implement encode()")


def decode(tokens: list[str]) -> str:
    """See spec.pdf."""
    raise NotImplementedError("Implement decode()")
