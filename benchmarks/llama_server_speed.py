"""Measure one llama-server the same way for every setting that is compared.

The serving suite (added_models.py) cannot audit a llama.cpp model, so this
is what its settings are compared with: the same prompts sent to the
server's own port, read from its `timings`, which count reading and writing
separately and say how many drafted tokens were accepted. Nothing checks for
other clients, so run it on an otherwise idle machine. It never starts or
stops a server.

    python3 benchmarks/llama_server_speed.py 8027 as-served --out logs/qwen4
    python3 benchmarks/llama_server_speed.py 8027 as-served --out logs/qwen4 --cases copy,repeat4,read120k

Cases: prose, code, think (writing), copy (editing a file), copyN and repeatN
(N at once), readNk (a fresh prompt of about N thousand tokens with a fact
hidden in the middle), followup (the read24k prompt again with a sentence
added, which is what a cached prompt saves, and writing behind it), batchN (N
short requests at once).

Every repeat of a writing case asks something else. A server that drafts
from what it has seen also remembers its own answers: the same request
asked again ran up to 60% faster than the first time (2026-12-06).
"""

import argparse
import ast
import concurrent.futures
import json
import re
import statistics
import time
import urllib.request
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROSE = [f"{task} Use full paragraphs." for task in (
    "Explain how a compiler works in detail, from source text to machine code.",
    "Explain how the internet carries a packet from one continent to another.",
    "Describe how a relational database executes a SQL query, step by step.",
    "Explain how the caches of a modern CPU work and why they matter.",
    "Describe how a web browser turns HTML, CSS and JavaScript into pixels.")]
CODE = [f"Write a complete Python module {task}, with type hints, docstrings and a small unittest suite." for task in (
    "implementing an LRU cache with time-based expiry",
    "implementing a token-bucket rate limiter that several threads can share",
    "that parses and evaluates arithmetic expressions with + - * / and parentheses",
    "implementing a trie with insert, search and listing by prefix",
    "implementing a priority job queue with retries and exponential backoff")]
THINK = [f"{puzzle} Explain." for puzzle in (
    "A train leaves A at 08:15 going 84 km/h. Another leaves B, 390 km away, at 09:00 going 96 km/h "
    "towards A. At what time do they meet, and how far from A?",
    "A tank holds 2,400 litres. One pipe fills it in 6 hours, another empties it in 9 hours. Both are "
    "opened when the tank is one third full. When is it full?",
    "Five friends sit in a row. Ana is not at either end. Ben sits directly right of Cy. Dee is next to "
    "Eli, who is at an end. Cy is in the middle. Give a seating that fits, and say whether it is the only one.",
    "A shop marks a coat up 40% over cost, then sells it at 25% off the marked price for 126 euros. "
    "What did it cost, and what is the profit in percent?",
    "How many integers from 1 to 1,000 are divisible by 6 or 15 but not by 10?")]
EDIT = ("Add a one-line docstring to every function that has none, change nothing else, and output "
        "the complete file in one code block.\n\n```python\n")
EDITED = ["keys.py", "control.py", "benchmark.py", "monitor.py", "benchmarks/api_smoke.py"]
TOPICS = ["how TCP congestion control works", "how a B-tree index speeds up queries",
          "how garbage collection works in a managed runtime", "how public-key cryptography works",
          "how a transformer language model generates text", "how an operating system schedules processes",
          "how a database transaction stays atomic", "how HTTPS establishes a secure connection",
          "how a CPU executes instructions out of order", "how virtual memory works",
          "how git stores history", "how a compiler optimizes loops",
          "how DNS resolves a name", "how a hash table handles collisions",
          "how a video codec compresses frames", "how consensus works in Raft"]
# This repository's prose and code run about 9% over four characters a token.
CHARACTERS_PER_TOKEN = 4 / 1.09


def document(tokens):
    """Real prose and code from this repository, repeated to the length asked for."""
    sources = [REPO / "README.md", REPO / "benchmarks/README.md", REPO / "health.py",
               REPO / "gateway.py", REPO / "monitor.py", REPO / "test_gateway.py"]
    text = "\n\n".join(path.read_text() for path in sources)
    wanted = int(tokens * CHARACTERS_PER_TOKEN)
    while len(text) < wanted:
        text += "\n\n" + text
    return text[:wanted]


def hidden_fact_prompt(tokens):
    """A prompt no cache has seen, its question and the answer that proves it was read."""
    nonce = uuid.uuid4().hex
    code = str(int(nonce[:6], 16) % 900000 + 100000)
    text = document(tokens)
    middle = len(text) // 2
    prompt = (f"Notes {nonce}.\n\n{text[:middle]}\n\nThe maintenance code for the east door is {code}.\n\n"
              f"{text[middle:]}\n\nWhat is the maintenance code for the east door? Answer with the number only.")
    return prompt, code


def file_start(name, characters=4000):
    """The leading whole statements of one of this repository's files, up to about a thousand tokens.

    Whole, so that the file the model is asked to give back complete is one.
    """
    lines = (REPO / name).read_text().splitlines(keepends=True)
    end = 0
    for statement in ast.parse("".join(lines)).body:
        if sum(map(len, lines[:statement.end_lineno])) > characters:
            break
        end = statement.end_lineno
    return "".join(lines[:end])


def chat(port, body, timeout):
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        answer = json.load(response)
    choice = answer["choices"][0]
    return {"wall_s": round(time.perf_counter() - started, 3), "usage": answer.get("usage"),
            "timings": answer.get("timings", {}), "finish": choice.get("finish_reason"),
            "content": choice["message"].get("content"), "reasoning": choice["message"].get("reasoning_content")}


def body(prompt, max_tokens, thinking=False):
    result = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0,
              "chat_template_kwargs": {"enable_thinking": thinking}}
    if thinking:
        # Qwen's recommended sampling for thinking; the seed keeps settings comparable.
        result.update(temperature=1.0, top_p=0.95, top_k=20, seed=42)
    return result


def summarize(rows):
    def median(key):
        values = [row["timings"][key] for row in rows if row["timings"].get(key) is not None]
        return round(statistics.median(values), 2) if values else None

    return {"write_tokens_per_s": median("predicted_per_second"), "read_tokens_per_s": median("prompt_per_second"),
            "prompt_n": median("prompt_n"), "predicted_n": median("predicted_n"),
            "draft_n": median("draft_n"), "draft_n_accepted": median("draft_n_accepted"),
            "wall_s": round(statistics.median(row["wall_s"] for row in rows), 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("port", type=int, help="The llama-server's own port, not the gateway's")
    parser.add_argument("label", help="Names the setting; the report is OUT/LABEL.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", default="prose,code,think,copy,read8k,read24k,followup,batch4,batch16")
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, len(PROSE) + 1),
                        help="Different prompts per writing case")
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    cases = args.cases.split(",")
    if "followup" in cases and "read24k" not in cases:
        parser.error("followup extends the read24k prompt; ask for read24k too")
    report = {"label": args.label, "port": args.port, "cases": {}, "rows": {}}

    def ask(prompt, max_tokens, thinking=False):
        return chat(args.port, body(prompt, max_tokens, thinking), args.timeout)

    def record(name, rows, **more):
        report["rows"][name] = rows
        report["cases"][name] = summarize(rows) | more
        print(name, json.dumps(report["cases"][name]), flush=True)

    def at_once(name, prompts, max_tokens):
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
            rows = list(pool.map(lambda prompt: ask(prompt, max_tokens), prompts))
        wall = time.perf_counter() - started
        tokens = sum(row["timings"].get("predicted_n", 0) for row in rows)
        record(name, rows, total_tokens_per_s=round(tokens / wall, 2), batch_wall_s=round(wall, 2))

    # The first decode after loading pays for warm-up.
    ask("Say OK.", 8)

    for name, prompts, thinking in (("prose", PROSE, False), ("code", CODE, False), ("think", THINK, True)):
        if name in cases:
            record(name, [ask(prompt, args.max_tokens, thinking) for prompt in prompts[:args.repeats]])
    if "copy" in cases:
        # Editing a file is mostly repeating it, which is where drafting from the prompt pays.
        record("copy", [ask(EDIT + file_start(name) + "```", 1400) for name in EDITED[:args.repeats]])
    for name in cases:
        if re.fullmatch(r"copy\d+", name):
            sources = [path.read_text()[:3600] for path in sorted(REPO.glob("*.py"))][:int(name[4:])]
            at_once(name, [EDIT + source + "\n```" for source in sources], 1200)
        elif re.fullmatch(r"repeat\d+", name):
            # Pure copying in every slot: each one drafts its longest run on every step.
            text = (REPO / "README.md").read_text()
            at_once(name, ["Repeat the following text exactly, with nothing before or after it.\n\n"
                           + text[index * 3000:index * 3000 + 6000] for index in range(int(name[6:]))], 1500)

    conversation = None
    for name in sorted((case for case in cases if re.fullmatch(r"read\d+k", case)), key=lambda case: int(case[4:-1])):
        prompt, code = hidden_fact_prompt(int(name[4:-1]) * 1000)
        row = ask(prompt, 24)
        record(name, [row], hidden_fact_found=code in (row["content"] or ""))
        if name == "read24k":
            conversation = prompt
    if "followup" in cases:
        # The same prompt with one more sentence: only what follows the cached part is read.
        record("followup", [ask(f"{conversation} Then say '{index}'.", 24) for index in range(2)])
        # Writing behind a long prompt is how these servers are mostly used.
        record("write_behind_24k", [ask(conversation + " Then explain in three paragraphs what the notes are about.",
                                        args.max_tokens)])

    for name in cases:
        if re.fullmatch(r"batch\d+", name):
            at_once(name, [f"Explain {TOPICS[index % len(TOPICS)]} in detail. Use full paragraphs."
                           for index in range(int(name[5:]))], args.max_tokens)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.label}.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
