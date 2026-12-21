import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import requests

from src.ner.data import load_splits
from src.ner.metrics import evaluate_tags, print_scores
from src.ner.utils import load_json, save_json

PROVIDERS = {
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key": "GEMINI_API_KEY",
    },
    "groq": {
        "url": "https://api.groq.com/openai/v1",
        "key": "GROQ_API_KEY",
    },
}
ENTITY_TYPES = {
    "per": "person: names of people, including titles that are part of a name",
    "org": "organization: companies, institutions, political parties, armed groups, agencies, sports teams",
    "geo": "geographical entity: countries, cities, regions, continents, rivers, mountains when used as locations",
    "gpe": "geopolitical entity: mostly nationality or country adjectives and peoples (words derived from a country or group)",
    "tim": "time expression: dates, days of the week, months, years, decades, times of day, holidays",
    "art": "artifact: titles of works, products, vehicles, documents, named objects",
    "eve": "event: named events such as wars, conferences, festivals, tournaments, elections with a name",
    "nat": "natural phenomenon: named storms, hurricanes, diseases and viruses",
}
RETRY_STATUS = {429, 500, 502, 503, 504}


def read_env(path=".env"):
    values = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() and not name.strip().startswith("#"):
                values[name.strip()] = value.strip()
    return values


def get_api_key(name, env_path=".env"):
    key = os.environ.get(name) or read_env(env_path).get(name)
    if not key:
        raise SystemExit(f"{name} not found in the environment or in {env_path}")
    return key


def sample_indices(n_total, n, seed):
    return sorted(random.Random(seed).sample(range(n_total), min(n, n_total)))


def system_prompt():
    types = "\n".join(f"- {name}: {description}" for name, description in ENTITY_TYPES.items())
    return (
        "You are a named entity recognition system for English news text.\n"
        "Find every named entity in each sentence and give its type, using only these types:\n"
        f"{types}\n\n"
        "Rules:\n"
        "- Copy the entity text exactly as it appears in the sentence, with the same tokens and spaces.\n"
        "- An entity is a contiguous span of tokens; do not merge separate entities.\n"
        "- Do not return common nouns, pronouns or anything not in the list of types.\n"
        "- If a sentence has no entities, return an empty list for it.\n"
        'Answer only with JSON of the form {"sentences": [{"id": 1, "entities": [{"text": "...", "type": "per"}]}]}, '
        "with one item for every sentence id."
    )


def user_prompt(sentences):
    lines = [f"{i}: {' '.join(tokens)}" for i, tokens in enumerate(sentences, 1)]
    return "Sentences (one per line, tokens separated by spaces):\n" + "\n".join(lines)


def parse_response(content):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    items = data.get("sentences") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return None
    parsed = {}
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("entities", []), list):
            continue
        try:
            sentence_id = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        parsed[sentence_id] = [e for e in item.get("entities", []) if isinstance(e, dict)]
    return parsed


def find_span(tokens, words, used):
    for match in (lambda a, b: a == b, lambda a, b: a.lower() == b.lower()):
        for start in range(len(tokens) - len(words) + 1):
            span = range(start, start + len(words))
            if not any(i in used for i in span) and all(match(tokens[i], w) for i, w in zip(span, words)):
                return start
    return None


def entities_to_tags(tokens, entities):
    tags = ["O"] * len(tokens)
    used = set()
    stats = {"entities": 0, "invalid_type": 0, "not_found": 0}
    for entity in entities:
        stats["entities"] += 1
        entity_type = str(entity.get("type", "")).strip().lower()
        words = str(entity.get("text", "")).split()
        if entity_type not in ENTITY_TYPES:
            stats["invalid_type"] += 1
            continue
        start = find_span(tokens, words, used) if words else None
        if start is None:
            stats["not_found"] += 1
            continue
        for offset in range(len(words)):
            tags[start + offset] = ("B-" if offset == 0 else "I-") + entity_type
            used.add(start + offset)
    return tags, stats


def call_api(url, key, body, timeout, retries):
    for attempt in range(retries + 1):
        start = time.time()
        try:
            response = requests.post(f"{url}/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body, timeout=timeout)
        except requests.RequestException as error:
            status, message = None, type(error).__name__
        else:
            if response.ok:
                data = response.json()
                return data["choices"][0]["message"]["content"] or "", data.get("usage", {}), time.time() - start
            status, message = response.status_code, response.text
            if status == 429 and "per day" in message:
                raise SystemExit("daily free-tier quota reached for this model; run the same command again after the reset to resume")
            if status not in RETRY_STATUS:
                raise SystemExit(f"API error {status}: {message[:300]}")
        wait = min(120, 10 * 2 ** attempt)
        print(f"  attempt {attempt + 1} failed ({status or message}), waiting {wait}s")
        time.sleep(wait)
    raise SystemExit("API still failing after all retries; run the same command again to resume")


def load_cache(path):
    cache = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            cache[record["batch"]] = record
    return cache


def list_models(url, key):
    response = requests.get(f"{url}/models", headers={"Authorization": f"Bearer {key}"}, timeout=30)
    response.raise_for_status()
    for model in sorted(m["id"] for m in response.json()["data"]):
        print(model)


def run_name_for(model):
    return "llm_" + re.sub(r"[^a-z0-9]+", "_", model.lower().split("/")[-1]).strip("_")


def main():
    parser = argparse.ArgumentParser(description="Zero-shot NER with an LLM through an OpenAI-compatible API, evaluated like the other models.")
    parser.add_argument("--provider", choices=list(PROVIDERS), default="gemini")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--split-dir", default="data/splits")
    parser.add_argument("--n-sentences", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--sleep", type=float, default=4.0)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--parse-retries", type=int, default=2)
    parser.add_argument("--compare", default="distilbert_crf,bert_crf,distilbert_softmax,bilstm_crf")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    provider = PROVIDERS[args.provider]
    run_name = args.run_name or run_name_for(args.model)
    output_dir = Path(args.output_dir or f"models/llm/{run_name}")

    if args.dry_run:
        key = None
    else:
        key = get_api_key(provider["key"], args.env_file)
    if args.list_models:
        list_models(provider["url"], key)
        return

    splits, _, _ = load_splits(args.split_dir)
    test = splits["test"]
    indices = sample_indices(len(test), args.n_sentences, args.seed)
    subset = [test[i] for i in indices]
    batches = [list(range(s, min(s + args.batch_size, len(subset)))) for s in range(0, len(subset), args.batch_size)]
    system = system_prompt()

    if args.dry_run:
        print(system)
        print()
        print(user_prompt([subset[i]["tokens"] for i in batches[0]]))
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "responses.jsonl"
    cache = load_cache(cache_path)
    print(f"{run_name}: {len(subset)} sentences, {len(batches)} batches, {len(cache)} already done")

    for b, batch in enumerate(batches):
        if b in cache and cache[b]["parsed"]:
            continue
        body = {"model": args.model, "response_format": {"type": "json_object"}, "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt([subset[i]["tokens"] for i in batch])},
        ]}
        if args.reasoning_effort:
            body["reasoning_effort"] = args.reasoning_effort
        for attempt in range(args.parse_retries + 1):
            content, usage, seconds = call_api(provider["url"], key, body, args.timeout, args.retries)
            parsed = parse_response(content)
            if parsed is not None:
                break
            print(f"  batch {b}: invalid JSON (attempt {attempt + 1})")
        record = {"batch": b, "indices": [indices[i] for i in batch], "content": content, "usage": usage,
                  "seconds": seconds, "attempts": attempt + 1, "parsed": parsed is not None}
        with cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        cache[b] = record
        print(f"batch {b + 1}/{len(batches)}  {seconds:.1f}s  tokens {usage.get('total_tokens')}")
        time.sleep(args.sleep)

    predictions, stats = [], {"entities": 0, "invalid_type": 0, "not_found": 0, "missing_sentences": 0, "failed_batches": 0}
    for b, batch in enumerate(batches):
        parsed = parse_response(cache[b]["content"]) if cache[b]["parsed"] else None
        stats["failed_batches"] += parsed is None
        for position, i in enumerate(batch, 1):
            if parsed is None or position not in parsed:
                stats["missing_sentences"] += 1
                predictions.append(["O"] * len(subset[i]["tokens"]))
                continue
            tags, sentence_stats = entities_to_tags(subset[i]["tokens"], parsed[position])
            predictions.append(tags)
            for name, value in sentence_stats.items():
                stats[name] += value

    gold = [s["tags"] for s in subset]
    scores = evaluate_tags(gold, predictions)
    print_scores(scores)
    print("mapping:", stats)

    comparison = {}
    for run in [r for r in args.compare.split(",") if r]:
        results_path = Path(args.results_dir) / f"{run}.json"
        if not results_path.exists():
            continue
        saved = load_json(Path(load_json(results_path)["config"]["output_dir"]) / "test_predictions.json")
        run_scores = evaluate_tags(gold, [saved[i] for i in indices])
        comparison[run] = {k: run_scores[k] for k in ["precision", "recall", "f1", "macro_f1", "strict_f1"]}
        print(f"{run} on the same subset: F1 {run_scores['f1']:.4f}")

    usage_totals = {}
    for record in cache.values():
        for name, value in record["usage"].items():
            if isinstance(value, (int, float)):
                usage_totals[name] = usage_totals.get(name, 0) + value
    save_json([{"index": i, "tokens": s["tokens"], "gold": s["tags"], "pred": p} for i, s, p in zip(indices, subset, predictions)],
              output_dir / "predictions.json")
    save_json({
        "model": args.model,
        "provider": args.provider,
        "config": {**vars(args), "run_name": run_name, "output_dir": str(output_dir), "system_prompt": system},
        "subset_indices": indices,
        "test": scores,
        "mapping": stats,
        "comparison_same_subset": comparison,
        "usage": usage_totals,
        "api_seconds": sum(r["seconds"] for r in cache.values()),
        "requests": len(cache),
        "cost_usd": 0.0,
    }, Path(args.results_dir) / f"{run_name}.json")
    print(f"saved results/{run_name}.json and {output_dir}/predictions.json")


if __name__ == "__main__":
    main()
