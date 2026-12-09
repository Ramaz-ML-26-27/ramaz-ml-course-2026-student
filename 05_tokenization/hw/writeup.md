# HW05 Writeup — Tokenization

Run `uv run python analysis.py` to generate your results, then answer the
questions below using **your own printed output** — replace each
`[your answer here]` with your actual response.

---

## Question 1 (3 pts): A Word Your Tokenizer Has Never Seen

**Look at the unseen-word splits that `analysis.py` printed in Part B.**

**a)** Copy the split for two of the three unseen words, exactly as printed
(the token list and the token count).

[your answer here]

**b)** Your Part 1 `tokenize` + `build_vocabulary` pipeline would have turned
both of those words into the same thing: `<unk>`, index 0. Your Part 2 encoder
did something different. Explain what BPE does with a word it has never seen,
why it never needs an `<unk>` token at all, and what a model reading your
Part 2 tokens still knows about those words that a model reading `<unk>`
would not.

[your answer here]

---

## Question 2 (3 pts): Tokenization and Strange Model Behavior

**Look again at the unseen-word splits from Part B.** Some of those
tokens are chunks of several letters and others are single characters. A
tokenizer trained on far more text, with tens of thousands of merges,
represents most common words, and many numbers, as a few multi-letter chunks.

A language model reads a word as a short list of tokens, not as a list of
individual letters. Using that fact, explain why a model
might confidently give the wrong letter count for a word (e.g. "how many
r's are in strawberry?"), or the wrong answer to an ordinary two-digit
addition problem, even though it never struggles with common words or small
numbers it saw constantly in training.

[your answer here]

---

## Question 3 (5 pts): Vocabulary Size Is a Tradeoff

**Look at the Part A table and `tokens_per_character.png` from your run.**

**a)** Copy two rows from your table: the 0-merge row and the 400-merge row.
By what factor did the number of tokens for the held-out text shrink?

[your answer here]

**b)** Going from 0 to 20 merges and going from 200 to 400 merges both cost
you vocabulary entries, but they did not buy you the same thing. Use your own
numbers to describe the difference.

[your answer here]

**c-i)** Your 400 merges were learned from one particular corpus
(`data/corpus.txt`), not from English in general. Using Part B, explain how
spending merge budget on patterns specific to that corpus is a form of
overfitting — who would those 400 merges help the most, and who would they
barely help at all?

[your answer here]

**c-ii)** A bigger vocabulary means shorter token sequences, which is good —
so why not learn a million merges? Section 2 of `spec.pdf` tells you that a
model's embedding table has one row per vocabulary entry. Using that fact,
give one concrete cost of a much larger vocabulary in terms of what the model
has to store or keep track of for every entry it has.

[your answer here]

---

## Question 4 (3 pts): What Your Tokenizer Destroyed

**Look at the Part C round-trip demo that `analysis.py` printed.**

**a)** Copy the original sentence, the `Part 1 tokenize` output, and the
`glued back together` line from your output. List every difference you can
find between the original and the glued-back version — be specific, name the
characters that changed or vanished.

[your answer here]

**b)** Part 2's `decode(encode(text))` gave back the original exactly, and
Part 1's pipeline did not. Which property of each pipeline causes that
difference? Then name one task where the information Part 1 threw away would
actually matter, and explain why.

[your answer here]
