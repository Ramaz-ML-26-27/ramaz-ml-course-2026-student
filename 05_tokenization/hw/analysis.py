"""HW05 - Analysis: how vocabulary size changes the way text is split.

Implement the two helpers below (see spec.pdf section 4), then run this script
to generate the numbers and the plot you reference in writeup.md:

    uv run python analysis.py

It trains merge lists of several sizes on data/corpus.txt, measures how many
tokens each one needs per character of held-out text, prints the unseen-word
and round-trip demos, and saves one plot:

    tokens_per_character.png   - tokens per character vs. vocabulary size
"""

from __future__ import annotations

from pathlib import Path

from tokenization import decode, encode, learn_merges, tokenize

DATA_DIR = Path(__file__).parent / "data"
CORPUS_PATH = DATA_DIR / "corpus.txt"


# -- Student-implemented helpers -------------------------------------------------


def tokens_per_character(text: str, merges: list[tuple[str, str]]) -> float:
    """See spec.pdf."""
    raise NotImplementedError("Implement tokens_per_character()")


def compare_token_counts(
    text_a: str,
    text_b: str,
    merges: list[tuple[str, str]],
) -> tuple[int, int]:
    """See spec.pdf."""
    raise NotImplementedError("Implement compare_token_counts()")


# -- Teacher-provided experiment script (do not modify) --------------------------
# Everything below is provided for you. It calls your functions above (and your
# Part 2 functions) to produce the printouts and the plot you discuss in
# writeup.md.

MERGE_COUNTS: list[int] = [0, 20, 50, 100, 200, 400]

# A sentence in the style of the corpus, and one that is not. Both are 77
# characters long, so the token counts are directly comparable.
IN_DOMAIN_TEXT = "The woods are lovely and dark, and the traveler had promises to keep tonight."
OUT_OF_DOMAIN_TEXT = "Kzyx quantized 47 hyperparameters, then rebooted the gpu cluster w/ zsh & jq."

UNSEEN_WORDS: list[str] = ["tokenization", "xylophone", "zzzyzx"]

ROUND_TRIP_TEXT = "Wait -- Dr. O'Neill's 2 cats DON'T like snow!"


def _load_corpus() -> tuple[list[str], str]:
    """Return (training lines, held-out text) from data/corpus.txt.

    Every tenth non-empty line is held out, so the tokens-per-character numbers
    are measured on text the merge list was not trained on.
    """
    lines = [line.strip() for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    train = [line for i, line in enumerate(lines) if i % 10 != 0]
    held_out = " ".join(line for i, line in enumerate(lines) if i % 10 == 0)
    return train, held_out


def _vocabulary_size(train_lines: list[str], num_merges: int) -> int:
    """Distinct characters in the corpus plus one new symbol per merge."""
    base = {char for line in train_lines for char in line}
    return len(base) + num_merges


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_lines, held_out = _load_corpus()
    train_chars = sum(len(line) for line in train_lines)
    print(f"Training corpus: {len(train_lines)} lines, {train_chars} characters")
    print(f"Held-out text:   {len(held_out)} characters\n")

    print(f"Learning {max(MERGE_COUNTS)} merges (this takes a few seconds)...\n")
    all_merges = learn_merges(train_lines, max(MERGE_COUNTS))
    print(f"Learned {len(all_merges)} merges. The first ten, in order:")
    for rank, (left, right) in enumerate(all_merges[:10], start=1):
        print(f"  {rank:>2}. {left!r} + {right!r}  ->  {left + right!r}")
    print()

    print("=" * 64)
    print("Part A: vocabulary size vs. tokens per character (held-out text)")
    print("=" * 64)
    print(f"  {'merges':>7} {'vocab size':>11} {'tokens/char':>13} {'tokens':>8}")
    print("  " + "-" * 43)
    sizes: list[int] = []
    rates: list[float] = []
    for num_merges in MERGE_COUNTS:
        merges = all_merges[:num_merges]
        rate = tokens_per_character(held_out, merges)
        vocab = _vocabulary_size(train_lines, num_merges)
        sizes.append(vocab)
        rates.append(rate)
        print(f"  {num_merges:>7} {vocab:>11} {rate:>13.4f} {len(encode(held_out, merges)):>8}")
    print()
    print("Every merge adds one entry to the vocabulary. Watch what that buys")
    print("you, and notice whether the payoff stays the same. Use this table")
    print("and the plot in Q3.\n")

    print("=" * 64)
    print("Part B: a familiar sentence vs. an unfamiliar one")
    print("=" * 64)
    in_count, out_count = compare_token_counts(IN_DOMAIN_TEXT, OUT_OF_DOMAIN_TEXT, all_merges)
    print(f"  in-domain      ({len(IN_DOMAIN_TEXT):>3} chars): {in_count:>3} tokens")
    print(f"  out-of-domain  ({len(OUT_OF_DOMAIN_TEXT):>3} chars): {out_count:>3} tokens")
    print()

    print("Unseen words, split with the full merge list:")
    for word in UNSEEN_WORDS:
        tokens = encode(word, all_merges)
        print(f"  {word:>14}  ->  {tokens}  ({len(tokens)} tokens)")
    print()
    print("None of these words is in the corpus as a whole word. Use this in Q1 and Q2.\n")

    print("=" * 64)
    print("Part C: what survives a round trip")
    print("=" * 64)
    bpe_tokens = encode(ROUND_TRIP_TEXT, all_merges)
    print(f"  original:            {ROUND_TRIP_TEXT!r}")
    print(f"  Part 2 encode:       {bpe_tokens}")
    print(f"  Part 2 decode:       {decode(bpe_tokens)!r}")
    print(f"  lossless?            {decode(bpe_tokens) == ROUND_TRIP_TEXT}")
    print(f"  Part 1 tokenize:     {tokenize(ROUND_TRIP_TEXT)}")
    print(f"  glued back together: {' '.join(tokenize(ROUND_TRIP_TEXT))!r}")
    print()
    print("Compare the last line to the first. Use this in Q4.\n")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sizes, rates, marker="o", color="#3465A4")
    for vocab, rate, num_merges in zip(sizes, rates, MERGE_COUNTS):
        ax.annotate(
            f"{num_merges} merges", (vocab, rate), textcoords="offset points", xytext=(6, 6)
        )
    ax.set_xlabel("Vocabulary size (distinct characters + merges)")
    ax.set_ylabel("Tokens per character (held-out text)")
    ax.set_title("Bigger vocabulary, shorter token sequences")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("tokens_per_character.png", dpi=150)
    print("Saved: tokens_per_character.png")
    print("All done. Use these results to answer the questions in writeup.md.")
