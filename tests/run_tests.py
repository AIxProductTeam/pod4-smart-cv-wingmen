"""Run repeated-score consistency and synthetic degradation checks on CV files."""
import argparse
import csv
import re
import sys
import time
from pathlib import Path

from services.ai_scoring import extract_jd_keywords, llm_score
from services.cv_reader import read_cv
from services.scoring import score_cv
from services.ai_scoring import extract_jd_keywords, llm_score


_SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
_WEAK_NAME_PATTERN = re.compile(r"^(?P<base>.+)_weak\d+$", re.IGNORECASE)
_REPETITIONS = 5
_INTER_CV_WAIT_SECONDS = 4


def _supported_files(directory):
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in _SUPPORTED_EXTENSIONS
    )


def _degradation_pairs(directory, files):
    originals = {}
    weak_files = []
    for path in files:
        if path.stem.lower().endswith("_original"):
            originals.setdefault(path.stem[:-len("_original")].lower(), []).append(path)
        else:
            match = _WEAK_NAME_PATTERN.match(path.stem)
            if match:
                weak_files.append((path, match.group("base").lower()))

    pairs = []
    for weak_path, base in weak_files:
        candidates = originals.get(base, [])
        same_extension = [path for path in candidates if path.suffix.lower() == weak_path.suffix.lower()]
        original_path = same_extension[0] if len(same_extension) == 1 else (
            candidates[0] if len(candidates) == 1 else None
        )
        expected_original = original_path or directory / f"{base}_original{weak_path.suffix}"
        pairs.append((weak_path, original_path, expected_original))
    return pairs


def _clear_ai_caches():
    extract_jd_keywords.clear()
    llm_score.clear()


def _score_file(path, jd_text, role, repetitions):
    try:
        with path.open("rb") as cv_file:
            cv_text = read_cv(cv_file)
    except Exception as error:
        print(
            f"Could not read {path.name}: {type(error).__name__}",
            file=sys.stderr,
        )
        return [None] * repetitions

    scores = []
    for run_number in range(1, repetitions + 1):
        try:
            _clear_ai_caches()
            llm_score.clear()
            extract_jd_keywords.clear()
            result = score_cv(cv_text, jd_text, role)
            score = result["total"]
            if score is None:
                raise ValueError("score_cv returned no total")
            scores.append(score)
        except Exception as error:
            print(
                f"Could not score {path.name} (run {run_number}): {type(error).__name__}",
                file=sys.stderr,
            )
            scores.append(None)
    return scores


def _relative_name(path, root):
    return path.relative_to(root).as_posix()


def _score_text(scores):
    return ";".join("" if score is None else str(score) for score in scores)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run CV scoring consistency and degradation tests.")
    parser.add_argument("test_cv_folder", type=Path)
    parser.add_argument("jd_file", type=Path)
    parser.add_argument("role")
    args = parser.parse_args(argv)

    cv_folder = args.test_cv_folder.expanduser().resolve()
    jd_file = args.jd_file.expanduser().resolve()
    consistency_dir = cv_folder / "consistency"
    degradation_dir = cv_folder / "degradation"
    for required_path in (consistency_dir, degradation_dir, jd_file):
        if not required_path.exists():
            parser.error(f"Required path does not exist: {required_path}")
    if not jd_file.is_file():
        parser.error(f"Job description must be a file: {jd_file}")

    consistency_files = _supported_files(consistency_dir)
    degradation_files = _supported_files(degradation_dir)
    pairs = _degradation_pairs(degradation_dir, degradation_files)
    if not consistency_files:
        parser.error(f"No PDF or DOCX test CVs found in {consistency_dir}")
    if not pairs:
        parser.error(f"No *_weakN.pdf or *_weakN.docx test CVs found in {degradation_dir}")

    jd_text = jd_file.read_text(encoding="utf-8-sig")
    degradation_paths = list(dict.fromkeys(
        path
        for weak_path, original_path, _ in pairs
        for path in (original_path, weak_path)
        if path is not None
    ))
    jobs = (
        [("consistency", path) for path in consistency_files]
        + [("degradation", path) for path in degradation_paths]
    )
    consistency_scores = {}
    degradation_scores = {}
    for index, (test_type, path) in enumerate(jobs):
        repetitions = _REPETITIONS if test_type == "consistency" else 1
        scores = _score_file(path, jd_text, args.role, repetitions)
        if test_type == "consistency":
            consistency_scores[path] = scores
        else:
            degradation_scores[path] = scores[0]
        if index + 1 < len(jobs):
            time.sleep(_INTER_CV_WAIT_SECONDS)

    rows = []
    consistency_passed = 0
    for path in consistency_files:
        scores = consistency_scores[path]
        passed = (
            len(scores) == _REPETITIONS
            and all(score is not None for score in scores)
            and max(scores) - min(scores) <= 3
        )
        if passed:
            consistency_passed += 1
        rows.append([
            _relative_name(path, cv_folder),
            _score_text(scores),
            "PASS" if passed else "FAIL",
        ])

    degradation_passed = 0
    for weak_path, original_path, expected_original in pairs:
        weak_score = degradation_scores.get(weak_path)
        original_score = degradation_scores.get(original_path) if original_path else None
        passed = (
            weak_score is not None
            and original_score is not None
            and weak_score < original_score
        )
        if passed:
            degradation_passed += 1
        rows.append([
            ";".join((
                _relative_name(expected_original, cv_folder),
                _relative_name(weak_path, cv_folder),
            )),
            _score_text([original_score, weak_score]),
            "PASS" if passed else "FAIL",
        ])

    results_path = cv_folder / "results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as results_file:
        writer = csv.writer(results_file)
        writer.writerow(["file_names", "scores", "pass_fail"])
        writer.writerows(rows)

    print(
        f"Consistency: {consistency_passed}/{len(consistency_files)} passed, "
        f"Degradation: {degradation_passed}/{len(pairs)} passed"
    )
    return 0 if consistency_passed == len(consistency_files) and degradation_passed == len(pairs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
