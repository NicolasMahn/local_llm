"""Whether a serving setting costs accuracy: the same exact-answer questions for every server compared.

Arithmetic, sorting, reversing and counting letters, generated from a fixed
seed, with thinking off and temperature 0: hard enough that a healthy model
misses some, so a setting that damages its output shows as a lower score.
Small differences are noise: 140 questions put two backends 8 apart that 420
questions put 1 apart.

    python3 benchmarks/exact_answers.py 8027 as-served --scale 3 --out logs/qwen4

Talks to the model server's own port and never starts or stops one.
"""

import argparse
import concurrent.futures
import json
import random
import urllib.request
from pathlib import Path

WORDS = ("lantern harbor violet granite meadow copper falcon ribbon cedar anchor marble thistle "
         "orchid pepper saddle timber walnut zephyr quartz bramble").split()
# kind -> questions per unit of scale
KINDS = {"multiply": 40, "add": 25, "sort": 25, "reverse": 25, "count": 25}


def questions(scale, seed=20261206):
    """(kind, prompt, expected answer) triples; the same for a given scale and seed."""
    rng = random.Random(seed)
    result = []
    for _ in range(KINDS["multiply"] * scale):
        a, b = rng.randint(112, 987), rng.randint(112, 987)
        result.append(("multiply", f"What is {a} * {b}? Answer with the number only.", str(a * b)))
    for _ in range(KINDS["add"] * scale):
        a, b, c = (rng.randint(1000, 99999) for _ in range(3))
        result.append(("add", f"What is {a} + {b} - {c}? Answer with the number only.", str(a + b - c)))
    for _ in range(KINDS["sort"] * scale):
        numbers = rng.sample(range(100, 9999), 9)
        result.append(("sort", f"Sort these numbers from smallest to largest, comma separated, nothing else: {numbers}",
                       ", ".join(map(str, sorted(numbers)))))
    for _ in range(KINDS["reverse"] * scale):
        words = rng.sample(WORDS, 7)
        result.append(("reverse", "Write these words in reverse order, separated by single spaces, nothing else: "
                       + " ".join(words), " ".join(reversed(words))))
    for _ in range(KINDS["count"] * scale):
        word = "".join(rng.choice("abcdeilnorst") for _ in range(rng.randint(14, 22)))
        letter = rng.choice(sorted(set(word)))
        result.append(("count", f"How many times does the letter '{letter}' occur in '{word}'? "
                       "Answer with the number only.", str(word.count(letter))))
    return result


def grade(kind, expected, answer):
    """Judge the last line without Markdown emphasis: models often show their work first and bold the result."""
    lines = [line.strip().strip("*`").rstrip(".") for line in answer.replace("**", "").splitlines()]
    last = next((line for line in reversed(lines) if line), "")
    if kind == "sort":
        return [part.strip() for part in last.strip("[]").split(",")] == expected.split(", ")
    if kind == "reverse":
        return last.split() == expected.split()
    return last.split("=")[-1].strip().replace(",", "") == expected


def ask(port, question, timeout):
    kind, prompt, expected = question
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 96, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        answer = json.load(response)["choices"][0]["message"].get("content") or ""
    return {"kind": kind, "prompt": prompt, "expected": expected, "answer": answer, "ok": grade(kind, expected, answer)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("port", type=int, help="The model server's own port, not the gateway's")
    parser.add_argument("label", help="Names the setting; the report is OUT/exact-LABEL.json")
    parser.add_argument("--scale", type=int, default=1, help="Times 140 questions")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(lambda question: ask(args.port, question, args.timeout), questions(args.scale)))
    summary = {kind: sum(row["ok"] for row in rows if row["kind"] == kind) for kind in KINDS}
    summary["total"] = f"{sum(row['ok'] for row in rows)}/{len(rows)}"
    print(args.label, json.dumps(summary))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"exact-{args.label}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
