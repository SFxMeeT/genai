import itertools
import json
import os
import re
import textwrap
from pathlib import Path
from openai import OpenAI

# Configurable via environment variables (defaults to local Ollama)
BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("LLM_API_KEY", "ollama")
MODEL = os.getenv("LLM_MODEL", "gemma4:12b")
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "none")

ROOT_DIR = Path(__file__).resolve().parent.parent
ABSTRACTS_PATH = ROOT_DIR / "assignment1" / "abstracts.json"
GOLD_DIR = ROOT_DIR / "data" / "gold_labels"
OUTPUT_DIR = ROOT_DIR / "assignment1" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VALID_CONFLICT_TYPES = [
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]

REQUIRED_KEYS = {"conflicting_claim", "conflict_type", "explanation"}


def build_zero_shot_messages(pair: dict) -> list[dict]:
    system_prompt = (
        "You are a scientific literature analyst. Compare Paper A and Paper B and identify "
        "the scientific conflict between them. Base your answer ONLY on the provided text; "
        "do not use outside knowledge about these papers. Respond ONLY with a valid JSON object "
        "containing these exact keys:\n"
        '- "conflicting_claim": a concise statement of the main claim on which the papers disagree\n'
        f'- "conflict_type": exactly one of {VALID_CONFLICT_TYPES}\n'
        '- "explanation": 2 to 4 sentences explaining the disagreement.'
    )
    user_prompt = (
        f"Paper A Title: {pair['paper_a_title']}\n"
        f"Paper A Text:\n{pair['paper_a_text']}\n\n"
        f"Paper B Title: {pair['paper_b_title']}\n"
        f"Paper B Text:\n{pair['paper_b_text']}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_structured_few_shot_messages(pair: dict) -> list[dict]:
    system_prompt = """You are an expert scientific reviewer detecting disagreements between two research papers.
Base your analysis ONLY on the provided text of Paper A and Paper B. Do not rely on outside knowledge or invent numbers not present in the excerpts.

Compare Paper A and Paper B on their core claim, experimental setup/methods, and task scope.

Choose `conflict_type` strictly from these definitions:
- "contradictory_results": Studies report opposing findings for the exact same question under comparable conditions.
- "methodological_disagreement": Differences in methods, experimental design, data, or assumptions lead to different conclusions.
- "replication_failure": A later study revisits or re-evaluates an earlier study's claims (e.g., on the same benchmark or protocol) and cannot reproduce the reported benefit.
- "definition_scope_mismatch": The apparent conflict stems from different definitions, populations, task settings, or conditions rather than a direct contradiction.
- "effect_size_disagreement": Both studies find an effect in the same direction but estimate very different magnitudes.
- "outdated_information": An earlier claim is overturned by newer evidence.

Prefer the category that explains WHY the findings differ over "contradictory_results" when differences in scope, definitions, or methods are present in the text.

Worked Example:
Paper A Title: Short-Term Caffeine Boosts Reaction Speed in Sleep-Deprived Undergraduates
Paper A Text: In a lab trial of 40 sleep-deprived college students, a 200 mg caffeine dose reduced simple reaction time by 18% on a 10-minute button-press task.
Paper B Title: Habitual Caffeine Intake and Cognitive Performance in Older Adults
Paper B Text: In a 5-year observational study of 3,000 adults aged 65+, daily coffee consumption showed no statistically significant association with complex memory test scores.
Output JSON:
{
  "conflicting_claim": "Caffeine consumption measurably improves human cognitive performance.",
  "conflict_type": "definition_scope_mismatch",
  "explanation": "Although Paper A finds a clear performance boost and Paper B finds no effect, the two studies examine very different populations, tasks, and exposure types. Paper A measures acute reaction speed in sleep-deprived young adults during a brief lab task, whereas Paper B tracks long-term habitual intake and memory performance in older adults. Because both the population and outcome definition differ substantially, the disagreement reflects a scope mismatch rather than a direct contradiction."
}

Return ONLY a valid JSON object with keys: "conflicting_claim", "conflict_type", and "explanation" (2 to 4 sentences)."""

    user_prompt = (
        f"Now analyze the following pair:\n\n"
        f"Paper A Title: {pair['paper_a_title']}\n"
        f"Paper A Text:\n{pair['paper_a_text']}\n\n"
        f"Paper B Title: {pair['paper_b_title']}\n"
        f"Paper B Text:\n{pair['paper_b_text']}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


STRATEGIES = {
    "zero_shot": build_zero_shot_messages,
    "structured_few_shot": build_structured_few_shot_messages,
}


def query_model(client: OpenAI, messages: list[dict]) -> str:
    params = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 1024,
    }
    if REASONING_EFFORT:
        params["reasoning_effort"] = REASONING_EFFORT

    response = client.chat.completions.create(**params)
    return (response.choices[0].message.content or "").strip()


def parse_json_response(raw_text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model output.")
    data = json.loads(cleaned[start : end + 1])
    missing = REQUIRED_KEYS - set(data.keys())
    if missing:
        raise ValueError(f"Missing required keys: {sorted(missing)}")
    return data


def format_comparison(gold: dict, pred: dict, col: int = 55) -> str:
    lines = [f"{'GOLD LABEL':<{col}} | MODEL OUTPUT", "-" * (col * 2 + 3)]
    for key in ["conflict_type", "conflicting_claim", "explanation"]:
        lines.append(f"[{key}]")
        left = textwrap.wrap(str(gold.get(key, "N/A")), col) or [""]
        right = textwrap.wrap(str(pred.get(key, "MISSING")), col) or [""]
        for l_line, r_line in itertools.zip_longest(left, right, fillvalue=""):
            lines.append(f"{l_line:<{col}} | {r_line}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    pairs = json.loads(ABSTRACTS_PATH.read_text(encoding="utf-8"))

    all_results = []
    header = f"Model: {MODEL} | Base URL: {BASE_URL} | temperature=0.0 | seed=42 | reasoning_effort={REASONING_EFFORT}"
    log_lines = [header, "=" * 113]
    print(header + "\n" + "=" * 113)

    for pair in pairs:
        pair_id = pair["pair_id"]
        gold_path = GOLD_DIR / f"{pair_id}.json"
        gold = json.loads(gold_path.read_text(encoding="utf-8")) if gold_path.exists() else {}

        for strategy_name, prompt_builder in STRATEGIES.items():
            title = f"\n>>> {pair_id} | strategy: {strategy_name}"
            print(title)
            log_lines.append(title)

            raw_content = query_model(client, prompt_builder(pair))
            parsed = parse_json_response(raw_content)

            out_file = OUTPUT_DIR / f"{pair_id}_{strategy_name}.json"
            out_file.write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")

            gold_type = gold.get("conflict_type", "N/A")
            pred_type = parsed["conflict_type"]
            match = pred_type == gold_type

            comparison = format_comparison(gold, parsed)
            status = f"Saved: {out_file.relative_to(ROOT_DIR)} | Conflict type match: {'YES' if match else 'NO'}"
            print(comparison)
            print(status)
            log_lines.extend([comparison, status, "-" * 113])

            all_results.append(
                {
                    "pair_id": pair_id,
                    "strategy": strategy_name,
                    "model": MODEL,
                    "gold_conflict_type": gold_type,
                    "conflict_type_match": match,
                    "predicted": parsed,
                }
            )

    summary_path = OUTPUT_DIR / "all_runs_summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    log_path = OUTPUT_DIR / "evaluation_log.txt"
    log_path.write_text("\n".join(log_lines), encoding="utf-8")

    print(f"\nDone! Summary saved to {summary_path.relative_to(ROOT_DIR)}")
    print(f"Side-by-side log saved to {log_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()