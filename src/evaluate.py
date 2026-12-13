#!/usr/bin/env python3
"""Score one essay per DeepSeek request and compare totals with a golden CSV."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from getpass import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, pvariance
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ENDPOINT = "https://api.deepseek.com/chat/completions"
DEFAULT_PROMPT = Path(__file__).resolve().parents[1] / "prompts/system_prompt.txt"
SCORE_PATTERN = re.compile(r"(?:[0-9]|1[0-9]|20)(?:\.[05])?")
PREDICTION_FIELDS = ("sample_id", "gold", "prediction", "error")
DIMENSIONS = {"content": 8, "language": 8, "structure": 4}
DIAGNOSTIC_OUTPUT = (
    "For this diagnostic run, return four comma-separated bare numbers in this "
    "order: Content, Language, Structure, final total after any cap. "
    "Use half-point increments. Return only those four numbers."
)


def parse_score(text):
    if isinstance(text, str) and SCORE_PATTERN.fullmatch(text.strip()):
        score = float(text)
        if score <= 20:
            return score
    raise ValueError("expected one bare score from 0 to 20 in half-point increments")


def parse_result(text, diagnostic):
    if not diagnostic:
        return {"prediction": parse_score(text)}
    if not isinstance(text, str) or len(parts := text.split(",")) != 4:
        raise ValueError("expected Content, Language, Structure, and total")
    content, language, structure, total = map(parse_score, parts)
    scores = dict(zip(DIMENSIONS, (content, language, structure)))
    if any(scores[name] > maximum for name, maximum in DIMENSIONS.items()):
        raise ValueError("diagnostic dimension score exceeds its maximum")
    raw_total = sum(scores.values())
    if (content == 0 and raw_total != 0) or total not in (raw_total, min(raw_total, 11.5)):
        raise ValueError("diagnostic total does not match the dimension scores")
    return {"prediction": total, **scores}


def grade(row, system_prompt, options, key, diagnostic=False):
    request = Request(
        ENDPOINT,
        data=json.dumps({
            **options,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps({
                    "question": row["prompt"],
                    "essay": row["essay"],
                }, ensure_ascii=False)},
            ],
        }, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=90) as response:
                result = json.load(response)
            usage = result.get("usage", {})
            choice = result["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError(f"unexpected completion status: {choice['finish_reason']}")
            parsed = parse_result(choice["message"]["content"], diagnostic)
            parsed["_usage"] = usage
            return parsed
        except HTTPError as exc:
            status = exc.code
            exc.close()
            if attempt == 2 or (status != 429 and status < 500):
                raise RuntimeError(f"DeepSeek returned HTTP {status}") from None
        except (URLError, TimeoutError):
            if attempt == 2:
                raise RuntimeError("DeepSeek connection failed after three attempts") from None
        time.sleep(2 ** attempt)


def read_dataset(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"sample_id", "prompt", "essay", "overall_score"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} is missing required columns")
        rows = list(reader)
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("the dataset must be nonempty with unique sample IDs")
    for row in rows:
        if not row["sample_id"] or not row["prompt"] or row["essay"] is None:
            raise ValueError("each row needs a sample ID, question, and essay field")
        row["gold"] = parse_score(row["overall_score"])
    return rows


def summarize(rows, predictions):
    pairs = [(row["gold"], predictions[row["sample_id"]])
             for row in rows if row["sample_id"] in predictions]
    count = len(pairs)
    metrics = {"samples": len(rows), "scored": count, "pending": len(rows) - count}
    if count:
        gold, predicted = zip(*pairs)
        errors = [p - g for g, p in pairs]
        mse = mean(e * e for e in errors)
        # Quadratic weights on evenly spaced scores use the same scale
        # for observed and expected squared disagreement.
        expected_mse = pvariance(gold) + pvariance(predicted) + mean(errors) ** 2
        metrics.update(
            mae=round(mean(abs(e) for e in errors), 4),
            rmse=round(math.sqrt(mse), 4),
            qwk=round(1 - mse / expected_mse, 6) if expected_mse else None,
            mean_error=round(mean(errors), 4),
            exact_match_pct=round(100 * errors.count(0) / count, 2),
            within_1_pct=round(100 * sum(abs(e) <= 1 for e in errors) / count, 2),
            within_2_pct=round(100 * sum(abs(e) <= 2 for e in errors) / count, 2),
        )
    return metrics


def run(args):
    rows = read_dataset(args.dataset)
    if args.limit is not None:
        rows = rows[:args.limit]
    system_prompt = args.prompt.read_text(encoding="utf-8")
    fields = PREDICTION_FIELDS
    if args.diagnostic:
        rubric, _, output = system_prompt.strip().rpartition("\n\n")
        if not rubric or not output.startswith("Return only the total"):
            raise ValueError("diagnostic mode expects a final single-score output paragraph")
        system_prompt = rubric + "\n\n" + DIAGNOSTIC_OUTPUT + "\n"
        fields += tuple(DIMENSIONS)
    options = {
        "model": args.model,
        "thinking": {"type": "disabled"},
        "temperature": 0,
        "max_tokens": 32 if args.diagnostic else 16,
        "stream": False,
    }
    metadata = {
        "dataset": args.dataset.name,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
        "request_options": options,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output / "run.json"
    predictions_path = args.output / "predictions.csv"
    if metadata_path.exists():
        if json.loads(metadata_path.read_text()) != metadata:
            raise ValueError("existing run uses different data, prompt, or model settings")
    elif predictions_path.exists():
        raise ValueError("existing predictions have no run metadata")
    else:
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    predictions = {}
    if predictions_path.exists():
        with predictions_path.open(newline="") as file:
            for record in csv.DictReader(file):
                if record["prediction"]:
                    predictions[record["sample_id"]] = parse_score(record["prediction"])

    pending = [row for row in rows if row["sample_id"] not in predictions]
    if pending:
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        env_file = Path(__file__).resolve().parents[1] / ".env"
        if not key and env_file.is_file():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                name, sep, value = line.partition("=")
                if sep and name.strip() == "DEEPSEEK_API_KEY":
                    key = value.strip().strip("'\"")
                    break
        if not key and sys.stdin.isatty():
            key = getpass("DeepSeek API key: ").strip()
        if not key:
            raise ValueError("set DEEPSEEK_API_KEY or run interactively to enter a key")

        with predictions_path.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if file.tell() == 0:
                writer.writeheader()

            def save(row, result=None, error=""):
                sample_id = row["sample_id"]
                if result is not None and "_usage" in result:
                    record = dict(sample_id=sample_id, timestamp=time.time(),
                                  model=args.model, usage=result.pop("_usage"))
                    with (args.output / "usage.jsonl").open("a", encoding="utf-8") as log:
                        log.write(json.dumps(record) + "\n")
                writer.writerow(dict(sample_id=sample_id, gold=row["gold"],
                                     error=error, **(result or {})))
                file.flush()
                if result is not None:
                    predictions[sample_id] = result["prediction"]

            # Confirm authentication and the response contract before sending the rest.
            first, *remaining = pending
            save(first, grade(first, system_prompt, options, key, args.diagnostic))
            print(f"{args.dataset.name}: first new response validated", flush=True)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(grade, row, system_prompt, options, key, args.diagnostic): row
                           for row in remaining}
                for completed, future in enumerate(as_completed(futures), start=2):
                    row = futures[future]
                    try:
                        save(row, future.result())
                    except (RuntimeError, ValueError, KeyError, IndexError) as exc:
                        save(row, error=str(exc))
                    if completed % 25 == 0:
                        print(f"{args.dataset.name}: {completed}/{len(pending)} attempted",
                              flush=True)

    metrics = summarize(rows, predictions)
    report = json.dumps(metrics, indent=2)
    (args.output / "metrics.json").write_text(report + "\n")
    print(report)
    return int(metrics["pending"] > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--diagnostic", action="store_true",
                        help="replace a v2-style output paragraph and request dimension scores")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    try:
        return run(args)
    except (RuntimeError, ValueError, OSError, KeyError, IndexError) as exc:
        print(f"Evaluation stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
