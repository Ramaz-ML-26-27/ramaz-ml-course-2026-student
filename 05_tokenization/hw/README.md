# HW05 — Tokenization

**Prerequisites:** Lesson 5 (tokenization)

You build the two ways of turning text into numbers: the word-level pipeline
(split, count, index, pad) and a byte pair encoding tokenizer that learns its
own subword units from a corpus. Then you measure what a bigger vocabulary
buys you.

The assignment is spec-driven: **`spec.pdf` is the contract.** It describes the
public API, the rules for every function, and the analysis helpers. Read it
end-to-end before opening `tokenization.py`.

---

## Submission

Run this from the `hw/` directory:

```bash
uv run python score.py --zip
```

It creates `hw05_submission.zip` with exactly the right files inside.
Rename it to `lastname_firstname_hw05.zip` and upload it to the
[HW05 submission folder](https://drive.google.com/drive/folders/1r77xlxvCXqO3Z1VFIN57o9jn8LQp7itC).

---

## Setup

Open this folder in your editor. Requires Python 3.11+ and `uv` — see
`00_python_bootcamp/hw/README.md` for the one-time setup if you have not done it yet.

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Run the tests to see where you stand:**
   ```bash
   uv run pytest                  # all tests
   uv run pytest -m wordlevel     # Part 1 only
   uv run pytest -m bpe           # Part 2 only
   uv run pytest -m experiments   # Part 3 only
   ```

3. **Check your score:**
   ```bash
   uv run python score.py         # full report
   uv run python score.py wordlevel # one section only
   ```

Everything the tests need is already in this folder — nothing to download.

---

## Parts

| Section | Pts | What it tests |
|---|---:|---|
| **Unit** | 35 | Part 1 word-level pipeline: `tokenize`, `build_vocabulary`, `texts_to_indices`, `pad_sequences` |
| **BPE** | 40 | Part 2 byte pair encoding: `count_pairs`, `most_frequent_pair`, `merge_pair`, `learn_merges`, `encode`, `decode` |
| **Analysis** | 15 | Part 3: `tokens_per_character`, `compare_token_counts` |
| **Writeup** | 14 | Four questions in `writeup.md` (graded by the teacher) |

Within a section, each test class is **all-or-nothing** — every test in the
class must pass to earn the points for that class.

Suggested order of attack:

1. **Read `spec.pdf`** end-to-end.
2. **Part 1** in `tokenization.py`, one function at a time:
   `tokenize` → `build_vocabulary` → `texts_to_indices` → `pad_sequences`.
3. **Part 2** in `tokenization.py`, in this order — each one uses the one
   before it: `count_pairs` → `most_frequent_pair` → `merge_pair` →
   `learn_merges` → `encode` / `decode`.
4. **Part 3**: `tokens_per_character` and `compare_token_counts` in
   `analysis.py`.
5. **Generate your results** for the writeup:
   ```bash
   uv run python analysis.py
   ```
   Prints the vocabulary-size table, the unseen-word splits, and the
   round-trip demo; saves `tokens_per_character.png`.
6. **Answer the questions in `writeup.md`** using your printed output.

---

## Files

| File | What to do |
|------|------------|
| `tokenization.py` | Implement the Part 1 and Part 2 functions per the spec |
| `analysis.py` | Implement the two Part 3 helpers (the `__main__` block is provided — do not modify it) |
| `writeup.md` | Answer the four questions |

**Do not modify:** `spec.pdf`, `test_tokenization.py`, `conftest.py`,
`score.py`, `pyproject.toml`, `uv.lock`, `data/`

---

## Restrictions

- **No `numpy` anywhere** in `tokenization.py` or `analysis.py`. Every vector
  and matrix in this course is a `torch.Tensor`. The conftest fails the run if
  numpy is imported.
- **No ready-made tokenizers:** `tokenizers`, `transformers`,
  `sentencepiece`, `tiktoken`, `torchtext`, `nltk`, and `spacy` are blocked.
  Part 2 is built from plain Python dicts, lists and loops.

---

## Tips

- Work one test class at a time:
  ```bash
  uv run pytest -k TestCountPairs     # just count_pairs
  uv run pytest -k TestLearnMerges    # just learn_merges
  ```
- The test failure messages are designed to tell you exactly what went wrong — read them.
- Part 2 is easier to debug on paper first. Take `"ababab"`, write out the
  symbol list, and do two merges by hand before you write any code.
- `analysis.py` takes a few seconds to run — it learns 400 merges from
  scratch. That is normal.

---

## Saving your work

Your files are saved on your own machine as you edit. **Commit and push your work to GitHub so
it is backed up and you can pick it up on another machine.**

You can do this entirely from the VS Code sidebar — no terminal needed:

1. Click the **Source Control** icon in the left sidebar (it looks like a branching tree)
2. Click **+** next to each changed file to stage it
3. Type a short commit message (e.g. `"complete part 1"`)
4. Click **Commit**, then **Sync Changes**

Your work is now saved to your GitHub fork. Get into the habit of doing this whenever
you finish a work session.
