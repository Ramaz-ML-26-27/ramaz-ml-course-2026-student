"""Score calculator for HW05.

Run this script to see your current score before submitting.

Usage:
    uv run python score.py                        # full report
    uv run python score.py wordlevel              # word-level tests only
    uv run python score.py bpe                    # BPE tests only
    uv run python score.py experiments            # experiment-helper tests only
    uv run python score.py --zip                  # build hw05_submission.zip for Gradescope
    uv run python score.py --gradescope <path>    # write Gradescope results.json
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from typing import TypedDict

# Published homework and grader archives carry the shared scorer beside this file.
bundled_helper = Path(__file__).with_name("scoring.py")
if bundled_helper.is_file():
    helper_spec = importlib.util.spec_from_file_location("hw05_bundled_scoring", bundled_helper)
    if helper_spec is None or helper_spec.loader is None:
        raise ImportError(f"Cannot load bundled scoring helper: {bundled_helper}")
    scoring_helper = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(scoring_helper)
else:
    teacher_root = str(Path(__file__).resolve().parents[2])
    sys.path.insert(0, teacher_root)
    try:
        scoring_helper = importlib.import_module("course_tools.scoring")
    finally:
        sys.path.remove(teacher_root)
ScoringError = scoring_helper.ScoringError
run_verified_pytest = scoring_helper.run_verified_pytest

# Every test in a class must pass to earn its points.
POINTS: dict[str, int] = {
    "TestTokenize": 9,
    "TestBuildVocabulary": 10,
    "TestTextsToIndices": 7,
    "TestPadSequences": 9,
    "TestCountPairs": 7,
    "TestMostFrequentPair": 6,
    "TestMergePair": 7,
    "TestLearnMerges": 10,
    "TestEncodeDecode": 10,
    "TestTokensPerCharacter": 8,
    "TestCompareTokenCounts": 7,
}

SECTIONS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "wordlevel": (
        "Word-level tests (35 pts)",
        [
            ("TestTokenize", "tokenize"),
            ("TestBuildVocabulary", "build_vocabulary"),
            ("TestTextsToIndices", "texts_to_indices"),
            ("TestPadSequences", "pad_sequences"),
        ],
    ),
    "bpe": (
        "BPE tests (40 pts)",
        [
            ("TestCountPairs", "count_pairs"),
            ("TestMostFrequentPair", "most_frequent_pair"),
            ("TestMergePair", "merge_pair"),
            ("TestLearnMerges", "learn_merges"),
            ("TestEncodeDecode", "encode / decode"),
        ],
    ),
    "experiments": (
        "Experiment tests (15 pts)",
        [
            ("TestTokensPerCharacter", "tokens_per_character"),
            ("TestCompareTokenCounts", "compare_token_counts"),
        ],
    ),
}

# Every scored test node, collected from the reference test file.
EXPECTED_INVENTORY = [
    "test_tokenization.py::TestTokenize::test_lowercase_and_split",
    "test_tokenization.py::TestTokenize::test_punctuation_removed",
    "test_tokenization.py::TestTokenize::test_apostrophe",
    "test_tokenization.py::TestTokenize::test_empty_string",
    "test_tokenization.py::TestTokenize::test_no_empty_tokens",
    "test_tokenization.py::TestTokenize::test_returns_list_of_str",
    "test_tokenization.py::TestBuildVocabulary::test_returns_two_dicts",
    "test_tokenization.py::TestBuildVocabulary::test_unk_at_zero",
    "test_tokenization.py::TestBuildVocabulary::test_all_words_when_room",
    "test_tokenization.py::TestBuildVocabulary::test_indices_contiguous",
    "test_tokenization.py::TestBuildVocabulary::test_frequency_order",
    "test_tokenization.py::TestBuildVocabulary::test_max_size_cap",
    "test_tokenization.py::TestBuildVocabulary::test_inverse_mapping",
    "test_tokenization.py::TestTextsToIndices::test_known_words",
    "test_tokenization.py::TestTextsToIndices::test_unknown_maps_to_unk",
    "test_tokenization.py::TestTextsToIndices::test_structure_preserved",
    "test_tokenization.py::TestPadSequences::test_tensor_shape_and_dtype",
    "test_tokenization.py::TestPadSequences::test_right_padding",
    "test_tokenization.py::TestPadSequences::test_truncation",
    "test_tokenization.py::TestPadSequences::test_custom_pad_value",
    "test_tokenization.py::TestPadSequences::test_empty_sequence",
    "test_tokenization.py::TestCountPairs::test_simple_sequence",
    "test_tokenization.py::TestCountPairs::test_counts_across_sequences",
    "test_tokenization.py::TestCountPairs::test_repeated_symbol",
    "test_tokenization.py::TestCountPairs::test_multi_character_symbols",
    "test_tokenization.py::TestCountPairs::test_short_and_empty_sequences",
    "test_tokenization.py::TestCountPairs::test_keys_are_tuples",
    "test_tokenization.py::TestMostFrequentPair::test_clear_winner",
    "test_tokenization.py::TestMostFrequentPair::test_tie_broken_alphabetically",
    "test_tokenization.py::TestMostFrequentPair::test_tie_on_first_symbol",
    "test_tokenization.py::TestMostFrequentPair::test_empty_counts",
    "test_tokenization.py::TestMostFrequentPair::test_returns_pair",
    "test_tokenization.py::TestMergePair::test_merges_every_occurrence",
    "test_tokenization.py::TestMergePair::test_merged_symbol_is_concatenation",
    "test_tokenization.py::TestMergePair::test_non_overlapping_left_to_right",
    "test_tokenization.py::TestMergePair::test_pair_absent",
    "test_tokenization.py::TestMergePair::test_does_not_modify_input",
    "test_tokenization.py::TestMergePair::test_multi_character_symbols",
    "test_tokenization.py::TestLearnMerges::test_first_two_merges",
    "test_tokenization.py::TestLearnMerges::test_counts_pooled_over_texts",
    "test_tokenization.py::TestLearnMerges::test_no_merges_requested",
    "test_tokenization.py::TestLearnMerges::test_stops_when_nothing_left",
    "test_tokenization.py::TestLearnMerges::test_length_and_types",
    "test_tokenization.py::TestLearnMerges::test_most_frequent_pair_goes_first",
    "test_tokenization.py::TestEncodeDecode::test_encode_without_merges",
    "test_tokenization.py::TestEncodeDecode::test_spaces_are_symbols",
    "test_tokenization.py::TestEncodeDecode::test_applies_merges_in_order",
    "test_tokenization.py::TestEncodeDecode::test_order_of_merges_matters",
    "test_tokenization.py::TestEncodeDecode::test_decode_is_a_string",
    "test_tokenization.py::TestEncodeDecode::test_round_trip_is_lossless",
    "test_tokenization.py::TestEncodeDecode::test_unseen_characters_survive",
    "test_tokenization.py::TestEncodeDecode::test_returns_list_of_str",
    "test_tokenization.py::TestTokensPerCharacter::test_no_merges_is_one",
    "test_tokenization.py::TestTokensPerCharacter::test_known_value",
    "test_tokenization.py::TestTokensPerCharacter::test_empty_text",
    "test_tokenization.py::TestTokensPerCharacter::test_returns_float",
    "test_tokenization.py::TestTokensPerCharacter::test_more_merges_never_hurts",
    "test_tokenization.py::TestCompareTokenCounts::test_known_counts",
    "test_tokenization.py::TestCompareTokenCounts::test_no_merges_counts_characters",
    "test_tokenization.py::TestCompareTokenCounts::test_returns_two_ints",
    "test_tokenization.py::TestCompareTokenCounts::test_order_of_arguments",
]

WRITEUP_POINTS = 14
AUTOGRADED_WEIGHT = 90
WRITEUP_WEIGHT = 10
SUBMISSION_FILES = ["tokenization.py", "analysis.py", "writeup.md"]
ZIP_NAME = "hw05_submission.zip"


class ClassResult(TypedDict):
    passed: int
    total: int
    failures: list[str]
    first_failure: str


def weighted_autograded(earned: int, possible: int) -> float:
    """Scale raw autograded points to the 90-point grade weight."""
    return round(AUTOGRADED_WEIGHT * earned / possible, 1)


def build_zip() -> None:
    """Bundle the files to submit into ZIP_NAME."""
    missing = [name for name in SUBMISSION_FILES if not Path(name).is_file()]
    if missing:
        print("Cannot build the submission zip. Missing files:")
        for name in missing:
            print(f"  - {name}")
        raise SystemExit(
            "Run this command from your project folder (the one containing score.py), "
            "with all files present."
        )
    with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in SUBMISSION_FILES:
            archive.write(name)
    print(f"Created {ZIP_NAME} containing: {', '.join(SUBMISSION_FILES)}")
    print("Upload this file to Gradescope (HW05).")


def class_results(report: dict, marker: str | None) -> dict[str, ClassResult]:
    """Check the scoring map and group completed tests by class."""
    section_classes = [name for _, classes in SECTIONS.values() for name, _ in classes]
    if len(section_classes) != len(POINTS) or set(section_classes) != set(POINTS):
        raise ScoringError("Scored class inventory does not match POINTS")
    selected_classes = {name for name, _ in SECTIONS[marker][1]} if marker else set(section_classes)
    expected = {node for node in EXPECTED_INVENTORY if node.split("::")[1] in selected_classes}
    if set(report["verification"]["inventory"]) != expected:
        raise ScoringError("Selected test inventory does not match the scoring section")

    results: dict[str, ClassResult] = {}
    for test in report["tests"]:
        _, name, method = test["nodeid"].split("::", 2)
        result = results.setdefault(
            name, {"passed": 0, "total": 0, "failures": [], "first_failure": ""}
        )
        result["total"] += 1
        if test["outcome"] == "passed":
            result["passed"] += 1
        else:
            result["failures"].append(method)
            if len(result["failures"]) == 1:
                result["first_failure"] = str(test["call"].get("longrepr", ""))[:1200]
    if set(results) != selected_classes:
        raise ScoringError("Executed tests do not cover all scored classes")
    return results


def earned_points(class_name: str, result: ClassResult) -> int:
    return POINTS[class_name] if result["passed"] == result["total"] else 0


def print_score(results: dict[str, ClassResult], marker: str | None, earned: int) -> None:
    print()
    print(f"{'Test class':<40} {'Status':<14} {'Points':>7}")
    print("-" * 65)
    for section, (heading, classes) in SECTIONS.items():
        if marker and marker != section:
            continue
        print(f"\n{heading}")
        for name, label in classes:
            result = results[name]
            passed, total = result["passed"], result["total"]
            status = "PASS" if passed == total else f"FAIL ({passed}/{total})"
            print(f"  {label:<38} {status:<14} {earned_points(name, result):>3}/{POINTS[name]}")
    print()
    print("-" * 65)
    possible = sum(POINTS[name] for name in results)
    if marker:
        print(f"{'Section score':<40} {earned:>3}/{possible}")
    else:
        print(f"{'TOTAL SCORE (autograded)':<40} {earned:>3}/{possible}")
        weighted = weighted_autograded(earned, possible)
        print(f"{'Weighted (90% of grade)':<40} {weighted:>5}/{AUTOGRADED_WEIGHT}")
        print(f"Writeup graded separately ({WRITEUP_POINTS} raw pts, {WRITEUP_WEIGHT}% of grade).")
    print()


def write_gradescope_results(results: dict[str, ClassResult], output: Path, earned: int) -> None:
    tests = []
    for _, classes in SECTIONS.values():
        for name, label in classes:
            result = results[name]
            passed, total = result["passed"], result["total"]
            detail = f"All {passed} test(s) passed."
            if result["failures"]:
                failures = ", ".join(result["failures"][:5])
                detail = f"{passed}/{total} test(s) passed.\nFailing: {failures}"
                if result["first_failure"]:
                    detail += f"\n\n{result['first_failure']}"
            tests.append(
                {
                    "score": earned_points(name, result),
                    "max_score": POINTS[name],
                    "name": label,
                    "output": detail,
                    "visibility": "visible",
                }
            )

    possible = sum(POINTS.values())
    weighted = weighted_autograded(earned, possible)
    data = {
        "score": weighted,
        "output": (
            f"Raw autograded score: {earned}/{possible}\n"
            f"Scaled to {AUTOGRADED_WEIGHT}% of the grade: "
            f"{AUTOGRADED_WEIGHT} x ({earned}/{possible}) = {weighted}/{AUTOGRADED_WEIGHT}\n"
            f"(writeup graded separately, worth {WRITEUP_WEIGHT}% of the grade)"
        ),
        "tests": tests,
    }
    output.write_text(json.dumps(data, indent=2))
    print(f"Wrote {output}  (raw {earned}/{possible} -> {weighted}/{AUTOGRADED_WEIGHT})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score HW05 or build the submission zip.")
    parser.add_argument("marker", nargs="?", choices=tuple(SECTIONS))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--zip", action="store_true")
    modes.add_argument("--gradescope", type=Path, metavar="PATH")
    modes.add_argument("--verification-json", type=Path, metavar="PATH", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.gradescope or args.verification_json
    if args.marker and (args.zip or output):
        parser.error("A section can only be selected when printing a local score.")
    if args.zip:
        build_zip()
        return
    if output:
        output.unlink(missing_ok=True)

    try:
        report = run_verified_pytest(EXPECTED_INVENTORY, args.marker)
        results = class_results(report, args.marker)
    except ScoringError as exc:
        print(f"Scoring could not complete: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    earned = sum(earned_points(name, result) for name, result in results.items())
    if args.gradescope:
        write_gradescope_results(results, args.gradescope, earned)
    elif args.verification_json:
        possible = sum(POINTS.values())
        receipt = dict(
            report["verification"],
            raw_score=earned,
            raw_max=possible,
            weighted_score=weighted_autograded(earned, possible),
            classes=results,
        )
        args.verification_json.write_text(json.dumps(receipt, indent=2))
    else:
        print_score(results, args.marker, earned)


if __name__ == "__main__":
    main()
