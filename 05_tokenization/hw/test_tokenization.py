"""Tests for HW05 - tokenization.py and analysis.py.

Tests are organized in three layers (see spec.pdf section 5):

    @pytest.mark.wordlevel   - Part 1 word-level pipeline (35 pts)
    @pytest.mark.bpe         - Part 2 byte pair encoding (40 pts)
    @pytest.mark.experiments - Part 3 analysis helpers (15 pts)

Each test class corresponds to one scoring bucket. All tests in a class must
pass to earn the bucket's credit.

Run with: uv run pytest
"""

from __future__ import annotations

import pytest
import torch

from analysis import compare_token_counts, tokens_per_character
from tokenization import (
    build_vocabulary,
    count_pairs,
    decode,
    encode,
    learn_merges,
    merge_pair,
    most_frequent_pair,
    pad_sequences,
    texts_to_indices,
    tokenize,
)

# A merge list small enough to trace by hand, used across several classes.
AB_MERGES: list[tuple[str, str]] = [("a", "b")]


# ===============================================================================
# Unit tests - Part 1 word-level pipeline (35 pts)
# ===============================================================================


@pytest.mark.wordlevel
class TestTokenize:
    """tokenize() free function. spec.pdf section 2."""

    def test_lowercase_and_split(self) -> None:
        assert tokenize("Hello World") == ["hello", "world"], (
            "tokenize must lowercase the text and split on whitespace"
        )

    def test_punctuation_removed(self) -> None:
        assert tokenize("Hello, World! This is a test.") == [
            "hello",
            "world",
            "this",
            "is",
            "a",
            "test",
        ], "tokenize must strip all punctuation characters"

    def test_apostrophe(self) -> None:
        assert tokenize("It's a good day.") == ["its", "a", "good", "day"], (
            "apostrophes are punctuation too: \"it's\" becomes 'its'"
        )

    def test_empty_string(self) -> None:
        assert tokenize("") == [], "tokenizing the empty string must give an empty list"

    def test_no_empty_tokens(self) -> None:
        result = tokenize("  ...  !!  ")
        assert result == [], (
            f"punctuation-only input must give an empty list, got {result}. "
            "Make sure no empty-string tokens slip through."
        )

    def test_returns_list_of_str(self) -> None:
        result = tokenize("The MOVIE was great!!!")
        assert isinstance(result, list) and all(isinstance(t, str) for t in result), (
            "tokenize must return a list of strings"
        )
        assert result == ["the", "movie", "was", "great"]


@pytest.mark.wordlevel
class TestBuildVocabulary:
    """build_vocabulary() free function. spec.pdf section 2."""

    TOKEN_LISTS = [["the", "cat", "sat"], ["the", "dog", "sat"], ["the", "cat"]]

    def test_returns_two_dicts(self) -> None:
        result = build_vocabulary(self.TOKEN_LISTS, max_size=10)
        assert isinstance(result, tuple) and len(result) == 2, (
            "build_vocabulary must return a tuple (word_to_idx, idx_to_word)"
        )
        w2i, i2w = result
        assert isinstance(w2i, dict) and isinstance(i2w, dict)

    def test_unk_at_zero(self) -> None:
        w2i, i2w = build_vocabulary(self.TOKEN_LISTS, max_size=10)
        assert w2i.get("<unk>") == 0, "'<unk>' must be at index 0"
        assert i2w.get(0) == "<unk>", "idx_to_word[0] must be '<unk>'"

    def test_all_words_when_room(self) -> None:
        w2i, _ = build_vocabulary(self.TOKEN_LISTS, max_size=10)
        for word in ("the", "cat", "sat", "dog"):
            assert word in w2i, f"'{word}' appears in the corpus and there is room for it"
        assert len(w2i) == 5, (
            f"vocabulary should be <unk> + 4 distinct words = 5 entries, got {len(w2i)}"
        )

    def test_indices_contiguous(self) -> None:
        w2i, _ = build_vocabulary(self.TOKEN_LISTS, max_size=10)
        assert sorted(w2i.values()) == list(range(len(w2i))), (
            "indices must be contiguous integers starting at 0"
        )

    def test_frequency_order(self) -> None:
        w2i, _ = build_vocabulary(self.TOKEN_LISTS, max_size=10)
        # counts: the=3, cat=2, sat=2, dog=1; ties broken alphabetically
        assert w2i["the"] == 1, "most frequent word must get index 1 (after <unk>)"
        assert w2i["cat"] == 2 and w2i["sat"] == 3, (
            "ties in frequency must be broken alphabetically (cat before sat)"
        )
        assert w2i["dog"] == 4

    def test_max_size_cap(self) -> None:
        w2i, _ = build_vocabulary(self.TOKEN_LISTS, max_size=4)
        assert len(w2i) == 4, f"max_size=4 means at most 4 entries INCLUDING <unk>, got {len(w2i)}"
        assert "dog" not in w2i, "with max_size=4 the least frequent word (dog) must be dropped"
        for word in ("<unk>", "the", "cat", "sat"):
            assert word in w2i, f"'{word}' should survive the max_size=4 cap"

    def test_inverse_mapping(self) -> None:
        w2i, i2w = build_vocabulary(self.TOKEN_LISTS, max_size=10)
        for word, idx in w2i.items():
            assert i2w.get(idx) == word, (
                f"idx_to_word[{idx}] should be '{word}' - the two dicts must be inverses"
            )


@pytest.mark.wordlevel
class TestTextsToIndices:
    """texts_to_indices() free function. spec.pdf section 2."""

    W2I = {"<unk>": 0, "the": 1, "cat": 2, "sat": 3}

    def test_known_words(self) -> None:
        result = texts_to_indices([["the", "cat", "sat"]], self.W2I)
        assert result == [[1, 2, 3]], f"['the','cat','sat'] should map to [[1, 2, 3]], got {result}"

    def test_unknown_maps_to_unk(self) -> None:
        result = texts_to_indices([["the", "dog"]], self.W2I)
        assert result == [[1, 0]], f"unknown words must map to the <unk> index (0), got {result}"

    def test_structure_preserved(self) -> None:
        token_lists = [["cat"], ["the", "sat"], []]
        result = texts_to_indices(token_lists, self.W2I)
        assert isinstance(result, list) and len(result) == 3, (
            "output must have one inner list per input list"
        )
        assert [len(inner) for inner in result] == [1, 2, 0], (
            "each inner list must keep its original length"
        )


@pytest.mark.wordlevel
class TestPadSequences:
    """pad_sequences() free function. spec.pdf section 2."""

    def test_tensor_shape_and_dtype(self) -> None:
        result = pad_sequences([[1, 2, 3], [4, 5]], max_len=4)
        assert isinstance(result, torch.Tensor), (
            f"pad_sequences must return a torch.Tensor, got {type(result)}"
        )
        assert result.shape == (2, 4), f"expected shape (2, 4), got {tuple(result.shape)}"
        assert result.dtype == torch.long, (
            f"indices feed nn.Embedding, so dtype must be torch.long, got {result.dtype}"
        )

    def test_right_padding(self) -> None:
        result = pad_sequences([[1, 2, 3], [4, 5]], max_len=4, pad_value=0)
        expected = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.long)
        assert torch.equal(result, expected), (
            f"short sequences must be padded on the RIGHT with pad_value.\n"
            f"expected:\n{expected}\ngot:\n{result}"
        )

    def test_truncation(self) -> None:
        result = pad_sequences([[6, 7, 8, 9, 10]], max_len=3)
        expected = torch.tensor([[6, 7, 8]], dtype=torch.long)
        assert torch.equal(result, expected), (
            "sequences longer than max_len must be truncated, keeping the FIRST max_len entries"
        )

    def test_custom_pad_value(self) -> None:
        result = pad_sequences([[1, 2]], max_len=4, pad_value=99)
        expected = torch.tensor([[1, 2, 99, 99]], dtype=torch.long)
        assert torch.equal(result, expected), "use the pad_value argument - do not hardcode 0"

    def test_empty_sequence(self) -> None:
        result = pad_sequences([[], [3]], max_len=2, pad_value=0)
        expected = torch.tensor([[0, 0], [3, 0]], dtype=torch.long)
        assert torch.equal(result, expected), "an empty sequence becomes a row of pure padding"


# ===============================================================================
# BPE tests - Part 2 byte pair encoding (40 pts)
# ===============================================================================


@pytest.mark.bpe
class TestCountPairs:
    """count_pairs() free function. spec.pdf section 3."""

    def test_simple_sequence(self) -> None:
        result = count_pairs([list("abab")])
        assert result == {("a", "b"): 2, ("b", "a"): 1}, (
            f"'abab' contains a+b, b+a, a+b, so the counts are "
            f"{{('a','b'): 2, ('b','a'): 1}}, got {result}"
        )

    def test_counts_across_sequences(self) -> None:
        result = count_pairs([list("ab"), list("ab"), list("cd")])
        assert result == {("a", "b"): 2, ("c", "d"): 1}, (
            f"counts must be pooled over every sequence in the list, got {result}"
        )

    def test_repeated_symbol(self) -> None:
        result = count_pairs([list("aaa")])
        assert result == {("a", "a"): 2}, (
            f"'aaa' has an adjacent pair starting at position 0 and another at "
            f"position 1, so ('a','a') is counted twice, got {result}"
        )

    def test_multi_character_symbols(self) -> None:
        result = count_pairs([["ab", "c", "ab"]])
        assert result == {("ab", "c"): 1, ("c", "ab"): 1}, (
            f"after a few merges the symbols are no longer single characters - "
            f"pair them exactly as they come, got {result}"
        )

    def test_short_and_empty_sequences(self) -> None:
        assert count_pairs([]) == {}, "no sequences means no pairs"
        assert count_pairs([[], ["a"]]) == {}, (
            "a sequence with fewer than two symbols contributes no pairs"
        )

    def test_keys_are_tuples(self) -> None:
        result = count_pairs([list("hi")])
        assert isinstance(result, dict), f"count_pairs must return a dict, got {type(result)}"
        for key, value in result.items():
            assert isinstance(key, tuple) and len(key) == 2, (
                f"each key must be a (left, right) tuple of two symbols, got {key}"
            )
            assert isinstance(value, int), f"each value must be an int count, got {type(value)}"


@pytest.mark.bpe
class TestMostFrequentPair:
    """most_frequent_pair() free function. spec.pdf section 3."""

    def test_clear_winner(self) -> None:
        counts = {("a", "b"): 5, ("b", "c"): 2, ("c", "d"): 1}
        assert most_frequent_pair(counts) == ("a", "b"), "the pair with the highest count wins"

    def test_tie_broken_alphabetically(self) -> None:
        counts = {("a", "b"): 3, ("a", "a"): 3}
        assert most_frequent_pair(counts) == ("a", "a"), (
            "when two pairs tie, take the alphabetically smaller pair so the "
            "result is the same on every machine: ('a','a') < ('a','b')"
        )

    def test_tie_on_first_symbol(self) -> None:
        counts = {("b", "a"): 4, ("a", "z"): 4}
        assert most_frequent_pair(counts) == ("a", "z"), (
            "compare the pairs as tuples: ('a','z') sorts before ('b','a')"
        )

    def test_empty_counts(self) -> None:
        assert most_frequent_pair({}) is None, (
            "with no pairs left there is nothing to merge - return None"
        )

    def test_returns_pair(self) -> None:
        result = most_frequent_pair({("x", "y"): 1})
        assert isinstance(result, tuple) and len(result) == 2, (
            f"must return the pair itself (a 2-tuple), not its count, got {result}"
        )


@pytest.mark.bpe
class TestMergePair:
    """merge_pair() free function. spec.pdf section 3."""

    def test_merges_every_occurrence(self) -> None:
        result = merge_pair(list("abab"), ("a", "b"))
        assert result == ["ab", "ab"], (
            f"every occurrence of the pair becomes one symbol, got {result}"
        )

    def test_merged_symbol_is_concatenation(self) -> None:
        result = merge_pair(list("xaby"), ("a", "b"))
        assert result == ["x", "ab", "y"], (
            f"the new symbol is the two old symbols glued together, got {result}"
        )

    def test_non_overlapping_left_to_right(self) -> None:
        result = merge_pair(list("aaa"), ("a", "a"))
        assert result == ["aa", "a"], (
            f"scan left to right and never reuse a symbol you just merged: "
            f"'aaa' becomes ['aa', 'a'], got {result}"
        )

    def test_pair_absent(self) -> None:
        symbols = list("xyz")
        result = merge_pair(symbols, ("a", "b"))
        assert result == ["x", "y", "z"], (
            f"a pair that does not occur leaves the sequence unchanged, got {result}"
        )

    def test_does_not_modify_input(self) -> None:
        symbols = list("abab")
        merge_pair(symbols, ("a", "b"))
        assert symbols == ["a", "b", "a", "b"], (
            "merge_pair must return a NEW list and leave its argument alone - "
            "build a fresh list instead of editing in place"
        )

    def test_multi_character_symbols(self) -> None:
        result = merge_pair(["ab", "c", "ab", "c"], ("ab", "c"))
        assert result == ["abc", "abc"], (
            f"symbols are strings of any length, not single characters, got {result}"
        )


@pytest.mark.bpe
class TestLearnMerges:
    """learn_merges() free function. spec.pdf section 3."""

    def test_first_two_merges(self) -> None:
        result = learn_merges(["ababab"], num_merges=2)
        assert result == [("a", "b"), ("ab", "ab")], (
            f"'ababab' has 3 a+b pairs and 2 b+a pairs, so the first merge is "
            f"('a','b'), leaving ['ab','ab','ab'] whose best pair is "
            f"('ab','ab'). Expected [('a','b'), ('ab','ab')], got {result}"
        )

    def test_counts_pooled_over_texts(self) -> None:
        result = learn_merges(["ab", "ab", "cd"], num_merges=1)
        assert result == [("a", "b")], (
            f"the pair counts come from ALL the texts together, so ('a','b') "
            f"(2 occurrences) beats ('c','d') (1), got {result}"
        )

    def test_no_merges_requested(self) -> None:
        assert learn_merges(["hello world"], num_merges=0) == [], (
            "asking for zero merges gives an empty merge list"
        )

    def test_stops_when_nothing_left(self) -> None:
        result = learn_merges(["ab"], num_merges=5)
        assert result == [("a", "b")], (
            f"after merging 'a'+'b' the sequence is a single symbol with no "
            f"pairs left, so learning stops early instead of failing, got {result}"
        )

    def test_length_and_types(self) -> None:
        result = learn_merges(["the cat sat on the mat"], num_merges=6)
        assert isinstance(result, list) and len(result) == 6, (
            f"expected an ordered list of 6 merges, got {result}"
        )
        for item in result:
            assert isinstance(item, tuple) and len(item) == 2, (
                f"each merge is a (left, right) pair of symbols, got {item}"
            )
            assert isinstance(item[0], str) and isinstance(item[1], str)

    def test_most_frequent_pair_goes_first(self) -> None:
        # In "banana bandana": a+n occurs 4 times, n+a 3 times, b+a twice.
        result = learn_merges(["banana bandana"], num_merges=1)
        assert result == [("a", "n")], (
            f"the FIRST merge must be the most frequent pair in the starting "
            f"corpus ('a' followed by 'n' occurs 4 times), got {result}"
        )


@pytest.mark.bpe
class TestEncodeDecode:
    """encode() and decode() free functions. spec.pdf section 3."""

    def test_encode_without_merges(self) -> None:
        assert encode("hi!", []) == ["h", "i", "!"], (
            "with an empty merge list every character is its own token"
        )

    def test_spaces_are_symbols(self) -> None:
        assert encode("a b", []) == ["a", " ", "b"], (
            "the space character is a symbol like any other - do not drop it, "
            "or decode could never put it back"
        )

    def test_applies_merges_in_order(self) -> None:
        merges = [("a", "b"), ("ab", "c")]
        assert encode("abc", merges) == ["abc"], (
            "apply the merges one after another in the order they were learned"
        )

    def test_order_of_merges_matters(self) -> None:
        merges = [("ab", "c"), ("a", "b")]
        result = encode("abc", merges)
        assert result == ["ab", "c"], (
            f"('ab','c') cannot fire yet - at that moment the symbols are still "
            f"'a','b','c'. Expected ['ab', 'c'], got {result}"
        )

    def test_decode_is_a_string(self) -> None:
        assert decode(["ab", "c"]) == "abc", "decode glues the tokens back together"
        assert decode([]) == "", "decoding no tokens gives the empty string"

    def test_round_trip_is_lossless(self) -> None:
        merges = learn_merges(["the cat sat on the mat", "the mat was flat"], num_merges=10)
        for text in [
            "the cat sat on the mat",
            "The Cat, SAT!",
            "a  b\tc",
            "",
            "zzz???",
        ]:
            tokens = encode(text, merges)
            assert decode(tokens) == text, (
                f"decode(encode(text)) must give back the ORIGINAL text exactly, "
                f"including capitals, punctuation and spacing.\n"
                f"  original: {text!r}\n  round trip: {decode(tokens)!r}"
            )

    def test_unseen_characters_survive(self) -> None:
        merges = learn_merges(["aaaa bbbb"], num_merges=3)
        tokens = encode("Q9%", merges)
        assert decode(tokens) == "Q9%", (
            "characters the merge list never saw stay as single-character "
            "tokens - a BPE tokenizer has no <unk>"
        )

    def test_returns_list_of_str(self) -> None:
        tokens = encode("hello", [("l", "l")])
        assert isinstance(tokens, list) and all(isinstance(t, str) for t in tokens), (
            f"encode must return a list of strings, got {tokens}"
        )
        assert tokens == ["h", "e", "ll", "o"]


# ===============================================================================
# Analysis tests - Part 3 analysis helpers (15 pts)
# ===============================================================================


@pytest.mark.experiments
class TestTokensPerCharacter:
    """analysis.tokens_per_character. spec.pdf section 4."""

    def test_no_merges_is_one(self) -> None:
        result = tokens_per_character("hello world", [])
        assert abs(result - 1.0) < 1e-9, (
            f"with no merges there is one token per character, so the rate is "
            f"exactly 1.0, got {result}"
        )

    def test_known_value(self) -> None:
        result = tokens_per_character("abab", AB_MERGES)
        assert abs(result - 0.5) < 1e-9, (
            f"'abab' becomes ['ab', 'ab'] - 2 tokens for 4 characters, so the "
            f"rate is 0.5, got {result}"
        )

    def test_empty_text(self) -> None:
        assert tokens_per_character("", AB_MERGES) == 0.0, (
            "the empty text has no characters - return 0.0 rather than dividing by zero"
        )

    def test_returns_float(self) -> None:
        result = tokens_per_character("aabb", AB_MERGES)
        assert isinstance(result, float), f"must return a float, got {type(result)}"
        # 'aabb' -> ['a', 'ab', 'b'] = 3 tokens over 4 characters
        assert abs(result - 0.75) < 1e-9

    def test_more_merges_never_hurts(self) -> None:
        text = "the cat sat on the mat"
        few = tokens_per_character(text, learn_merges([text], num_merges=3))
        many = tokens_per_character(text, learn_merges([text], num_merges=15))
        assert many <= few <= 1.0, (
            f"a longer merge list can only make sequences shorter, so the rate "
            f"must not go up: got {few:.3f} with 3 merges and {many:.3f} with 15"
        )


@pytest.mark.experiments
class TestCompareTokenCounts:
    """analysis.compare_token_counts. spec.pdf section 4."""

    def test_known_counts(self) -> None:
        result = compare_token_counts("abab", "aabb", AB_MERGES)
        assert result == (2, 3), (
            f"'abab' -> ['ab','ab'] is 2 tokens and 'aabb' -> ['a','ab','b'] is "
            f"3 tokens, so the answer is (2, 3), got {result}"
        )

    def test_no_merges_counts_characters(self) -> None:
        result = compare_token_counts("hello", "hi", [])
        assert result == (5, 2), (
            f"with no merges the token count is just the number of characters, got {result}"
        )

    def test_returns_two_ints(self) -> None:
        result = compare_token_counts("ab", "ba", AB_MERGES)
        assert isinstance(result, tuple) and len(result) == 2, (
            f"must return a (count_a, count_b) tuple, got {result}"
        )
        assert all(isinstance(count, int) for count in result), (
            "both entries must be integer token counts, not rates"
        )

    def test_order_of_arguments(self) -> None:
        first, second = compare_token_counts("aaaa", "ab", AB_MERGES)
        assert (first, second) == (4, 1), (
            f"the first count belongs to text_a and the second to text_b - "
            f"do not swap them, got {(first, second)}"
        )
