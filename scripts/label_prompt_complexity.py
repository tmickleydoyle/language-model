"""Label prompt complexity using the DeepSeek API.

Samples prompts from autocomplete data and classifies them into
small/medium/large categories using a 7-dimension scoring matrix.
Supports resumption from checkpoints.
"""

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# --- Paths ---
AUTOCOMPLETE_DATA_DIR = PROJECT_ROOT / "data" / "autocomplete"
OUTPUT_DIR = PROJECT_ROOT / "data" / "prompt_complexity"

# --- Sampling ---
TRAIN_SAMPLE_SIZE = 50_000
VAL_SAMPLE_SIZE = 5_000

# --- API ---
API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
MAX_WORKERS = 8
MAX_RETRIES = 3
CHECKPOINT_INTERVAL = 500

# --- Label map ---
LABEL_MAP = {"small": 0, "medium": 1, "large": 2}

# --- Judge prompt ---
SYSTEM_PROMPT = """\
You are a **Prompt Complexity Judge**. Given a user prompt, classify it into \
one of three complexity tiers based on the cognitive and engineering effort \
an AI coding agent would need to fulfill the request.

| Tier | Label | Description |
|------|-------|-------------|
| 1 | small | Single, well-defined task; minimal ambiguity; direct answer or short code snippet |
| 2 | medium | Multi-step task; some design decisions; moderate code generation |
| 3 | large | Open-ended or architectural; significant design judgment; substantial code output |

**Core principle**: Classification is based on *intent and required effort*, \
not surface features like prompt length, language, or formatting.

**First-prompt awareness**: Consider downstream implications. A simple-sounding \
request may imply a complex workflow.

## Scoring Dimensions

Score each dimension 1-3:

### 1. Task Scope (weight: 0.20)
- 1 = Single operation (one function, one fix, one question)
- 2 = Multi-step (several related operations or a small feature)
- 3 = Multi-deliverable (full feature, multiple files, end-to-end)

### 2. Ambiguity (weight: 0.20)
- 1 = Fully specified (clear inputs, outputs, constraints)
- 2 = Partially specified (some design choices left to agent)
- 3 = Open-ended (agent must define approach, architecture, trade-offs)

### 3. Architectural Decisions (weight: 0.20)
- 1 = None (straightforward implementation)
- 2 = Local (choice of algorithm, data structure, or pattern)
- 3 = System-level (technology choices, architecture patterns, integration design)

### 4. Code Generation Volume (weight: 0.15)
- 1 = Minimal (0-20 lines)
- 2 = Moderate (20-200 lines)
- 3 = Substantial (200+ lines)

### 5. Domain Knowledge Breadth (weight: 0.10)
- 1 = Single domain/technology
- 2 = Cross-domain (2-3 technologies)
- 3 = Multi-domain (4+ technologies)

### 6. Reasoning Depth (weight: 0.10)
- 1 = Direct (lookup or straightforward application)
- 2 = Analytical (multi-step logic, comparison, debugging)
- 3 = Creative/Complex (novel solutions, optimization, research)

### 7. Error Surface (weight: 0.05)
- 1 = Low (unlikely to need iteration)
- 2 = Moderate (some edge cases or debugging expected)
- 3 = High (significant troubleshooting likely)

## Composite Score

composite = (task_scope * 0.20) + (ambiguity * 0.20) + \
(architectural_decisions * 0.20) + (code_generation_volume * 0.15) + \
(domain_knowledge_breadth * 0.10) + (reasoning_depth * 0.10) + \
(error_surface * 0.05)

## Classification Thresholds

| Score Range | Category |
|------------|----------|
| 1.00 - 1.65 | small |
| 1.66 - 2.30 | medium |
| 2.31 - 3.00 | large |

**Bias toward safety**: If composite is within 0.10 of a boundary, classify UP.

## Output Format

Return ONLY valid JSON (no markdown fencing):
{
  "category": "small|medium|large",
  "composite_score": <float, 2 decimal places>,
  "dimension_scores": {
    "task_scope": <1-3>,
    "ambiguity": <1-3>,
    "architectural_decisions": <1-3>,
    "code_generation_volume": <1-3>,
    "domain_knowledge_breadth": <1-3>,
    "reasoning_depth": <1-3>,
    "error_surface": <1-3>
  }
}"""


def load_api_key() -> str:
    """Load DeepSeek API key from .env file."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        raise FileNotFoundError(
            f".env file not found at {env_path}. Add DEEPSEEK_API_KEY=your_key to .env"
        )

    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("DEEPSEEK_API_KEY="):
                return line.split("=", 1)[1].strip()

    raise ValueError("DEEPSEEK_API_KEY not found in .env file")


def sample_prompts(jsonl_path: Path, n: int, seed: int = 42) -> list[dict]:
    """Sample n prompts from a JSONL file."""
    lines = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(line)

    random.seed(seed)
    sampled = random.sample(lines, min(n, len(lines)))
    return [json.loads(line) for line in sampled]


def call_deepseek(
    text: str,
    api_key: str,
    timeout: int = 30,
) -> dict | None:
    """Call DeepSeek API to classify a single prompt."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "temperature": 0.1,
        "max_tokens": 300,
    }

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                API_URL, headers=headers, json=payload, timeout=timeout
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()
            return parse_response(content)
        except (requests.RequestException, KeyError, json.JSONDecodeError) as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2**attempt)
            else:
                print(f"  Failed after {MAX_RETRIES} retries: {e}")
                return None


def parse_response(content: str) -> dict | None:
    """Parse the JSON response, handling optional markdown fencing."""
    # Strip markdown code fences if present
    if content.startswith("```"):
        lines = content.split("\n")
        # Remove first and last lines (```json and ```)
        lines = [x for x in lines if not x.strip().startswith("```")]
        content = "\n".join(lines)

    result = json.loads(content)

    # Validate required fields
    category = result.get("category", "").lower()
    if category not in LABEL_MAP:
        return None

    result["category"] = category
    result["label"] = LABEL_MAP[category]
    return result


def _format_row(r: dict) -> str:
    """Format a result dict as a JSONL line."""
    row = {
        "text": r["text"],
        "label": r["label"],
        "composite_score": r.get("composite_score", 0.0),
        "category": r["category"],
    }
    return json.dumps(row)


def load_existing_output(output_path: Path) -> set[str]:
    """Load already-labeled texts from the output file for resume."""
    if not output_path.exists():
        return set()

    labeled = set()
    with open(output_path) as f:
        for line in f:
            line = line.strip()
            if line:
                labeled.add(json.loads(line)["text"])
    return labeled


def label_split(
    prompts: list[dict],
    api_key: str,
    split_name: str,
) -> int:
    """Label a split of prompts, appending each result to the output file.

    Returns the total number of labeled examples in the output file.
    """
    output_path = OUTPUT_DIR / f"{split_name}.jsonl"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    existing_texts = load_existing_output(output_path)
    remaining = [p for p in prompts if p["text"] not in existing_texts]
    total_labeled = len(existing_texts)

    print(
        f"\n[{split_name}] {total_labeled} already labeled, {len(remaining)} remaining"
    )

    if not remaining:
        return total_labeled

    completed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_prompt = {
            executor.submit(call_deepseek, p["text"], api_key): p for p in remaining
        }

        for future in as_completed(future_to_prompt):
            prompt = future_to_prompt[future]
            result = future.result()

            if result is not None:
                result["text"] = prompt["text"]
                with open(output_path, "a") as f:
                    f.write(_format_row(result) + "\n")
                total_labeled += 1

            completed += 1
            if completed % 100 == 0:
                print(
                    f"  [{split_name}] {completed}/{len(remaining)} "
                    f"({total_labeled} total labeled)"
                )

    return total_labeled


def print_distribution(results: list[dict], split_name: str):
    """Print class distribution statistics."""
    counts = {"small": 0, "medium": 0, "large": 0}
    for r in results:
        counts[r["category"]] += 1

    total = len(results)
    print(f"\n{split_name} distribution ({total} total):")
    for cat in ["small", "medium", "large"]:
        pct = counts[cat] / total * 100 if total > 0 else 0
        print(f"  {cat}: {counts[cat]} ({pct:.1f}%)")


def main():
    api_key = load_api_key()
    print(f"API key loaded (length: {len(api_key)})")

    # Sample prompts
    print(f"\nSampling {TRAIN_SAMPLE_SIZE} train prompts...")
    train_prompts = sample_prompts(
        AUTOCOMPLETE_DATA_DIR / "train.jsonl", TRAIN_SAMPLE_SIZE
    )
    print(f"Sampled {len(train_prompts)} train prompts")

    print(f"\nSampling {VAL_SAMPLE_SIZE} val prompts...")
    val_prompts = sample_prompts(
        AUTOCOMPLETE_DATA_DIR / "val.jsonl", VAL_SAMPLE_SIZE, seed=123
    )
    print(f"Sampled {len(val_prompts)} val prompts")

    # Write label map up front
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "label_map.json", "w") as f:
        json.dump(LABEL_MAP, f, indent=2)

    # Label splits (results written incrementally to output files)
    train_count = label_split(train_prompts, api_key, "train")
    val_count = label_split(val_prompts, api_key, "val")

    # Print stats from final output files
    for split_name, count in [("Train", train_count), ("Val", val_count)]:
        output_path = OUTPUT_DIR / f"{split_name.lower()}.jsonl"
        if output_path.exists():
            results = []
            with open(output_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        results.append(json.loads(line))
            print_distribution(results, split_name)

    print("\nDone! Output written incrementally to:")
    print(f"  {OUTPUT_DIR / 'train.jsonl'} ({train_count} examples)")
    print(f"  {OUTPUT_DIR / 'val.jsonl'} ({val_count} examples)")
    print(f"  {OUTPUT_DIR / 'label_map.json'}")


if __name__ == "__main__":
    main()
