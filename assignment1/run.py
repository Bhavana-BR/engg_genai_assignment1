#!/usr/bin/env python3
"""Assignment 1: detect scientific conflicts between two papers by prompting Claude.

For every pair that has gold/<pair_id>.json and data/<pair_id>_A.txt + _B.txt,
the script runs each prompting strategy and saves JSON to outputs/.
Only the two abstracts are sent to the model, never the gold label.
"""
import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
DATA, GOLD, OUT = ROOT / "data", ROOT / "gold", ROOT / "outputs"
DEFAULT_MODELS = {
    "gemini": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    "claude": os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"),
}

CONFLICT_TYPES = [
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]

TYPE_DEFINITIONS = """\
- contradictory_results: the studies report opposing findings for the same question.
- methodological_disagreement: differences in methods, data, or experimental setups lead to different conclusions.
- replication_failure: a later study cannot reproduce a result reported by an earlier study.
- definition_scope_mismatch: the apparent conflict may come from different definitions, populations, or conditions.
- effect_size_disagreement: both studies find an effect in the same direction but estimate very different magnitudes.
- outdated_information: a claim from an earlier paper is challenged by more recent evidence."""

SYSTEM = "You are a careful research assistant who compares scientific papers. You answer only with valid JSON."

OUTPUT_SPEC = f"""\
conflicting_claim: the main claim on which the papers disagree (one sentence)
conflict_type: exactly one of {CONFLICT_TYPES}
explanation: two to four sentences explaining the disagreement"""


def papers_block(a: str, b: str) -> str:
    return f"[PAPER A ABSTRACT]\n{a}\n\n[PAPER B ABSTRACT]\n{b}"


def prompt_direct(a: str, b: str) -> str:
    """Strategy 1: zero-shot, direct instruction."""
    return f"""Below are the abstracts of two scientific papers, Paper A and Paper B. \
They address the same research question but may disagree. Identify the main claim on which they disagree.

Return ONLY a JSON object with these keys:
{OUTPUT_SPEC}

{papers_block(a, b)}"""


def prompt_structured(a: str, b: str) -> str:
    """Strategy 2: structured comparison of the evidence before deciding."""
    return f"""Below are the abstracts of two scientific papers, Paper A and Paper B. \
They address the same research question but may disagree.

Work in this order:
1. For each paper, extract: the research question, the method/data/population/setting, and the main result with numbers.
2. Compare the two: what is the same, what differs, and does the difference in setting, population, definitions or methods explain the disagreement?
3. Choose the single best conflict type using these definitions:
{TYPE_DEFINITIONS}

Return ONLY a JSON object with these keys, in this order:
comparison: an object with "paper_a" and "paper_b" (each a short summary of question, setting and result) and "key_differences" (a short string)
{OUTPUT_SPEC}

{papers_block(a, b)}"""


STRATEGIES = {"direct": prompt_direct, "structured": prompt_structured}


def parse_json(text: str) -> dict:
    """Extract the first JSON object from the model reply (tolerates code fences)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found in reply")
    return json.loads(text[start : end + 1])


def call_gemini(client, model: str, prompt: str) -> str:
    from google.genai import types

    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            temperature=0,
            max_output_tokens=4000,
            response_mime_type="application/json",
        ),
    )
    return resp.text or ""


def call_claude(client, model: str, prompt: str) -> str:
    resp = client.messages.create(
        model=model,
        max_tokens=1500,
        temperature=0,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in resp.content if block.type == "text")


def find_pairs(selected):
    pairs = []
    for gold_path in sorted(GOLD.glob("*.json")):
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        pid = gold["pair_id"]
        if selected and pid not in selected:
            continue
        fa, fb = DATA / f"{pid}_A.txt", DATA / f"{pid}_B.txt"
        if not (fa.exists() and fb.exists()):
            print(f"[skip] {pid}: missing {fa.name} or {fb.name}", file=sys.stderr)
            continue
        pairs.append((pid, gold, fa.read_text(encoding="utf-8").strip(), fb.read_text(encoding="utf-8").strip()))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provider", choices=["gemini", "claude"], default="gemini")
    ap.add_argument("--model", default=None, help="model id (default depends on --provider)")
    ap.add_argument("--pairs", nargs="*", help="pair_ids to run (default: all found)")
    ap.add_argument("--dry-run", action="store_true", help="print prompts, do not call the API")
    ap.add_argument("--export-prompts", action="store_true", help="write each prompt to prompts/<pair>_<strategy>.txt")
    ap.add_argument(
        "--from-raw",
        action="store_true",
        help="no API call: parse replies already saved in outputs/<pair>_<strategy>.raw.txt (manual fallback)",
    )
    args = ap.parse_args()

    model = args.model or DEFAULT_MODELS[args.provider]
    call_model = call_gemini if args.provider == "gemini" else call_claude
    pairs = find_pairs(args.pairs)
    if not pairs:
        sys.exit("No complete pairs found. Check gold/ and data/.")

    client = None
    if not (args.dry_run or args.export_prompts or args.from_raw):
        if args.provider == "gemini":
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                sys.exit("Set GEMINI_API_KEY first (see README).")
            from google import genai

            client = genai.Client(api_key=key)
        else:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                sys.exit("Set ANTHROPIC_API_KEY first (see README).")
            import anthropic

            client = anthropic.Anthropic()

    OUT.mkdir(exist_ok=True)
    rows = []
    for pid, gold, a, b in pairs:
        for name, build in STRATEGIES.items():
            prompt = build(a, b)
            if args.dry_run:
                print(f"\n===== {pid} / {name} =====\n{prompt}\n")
                continue
            if args.export_prompts:
                (ROOT / "prompts").mkdir(exist_ok=True)
                (ROOT / "prompts" / f"{pid}_{name}.txt").write_text(prompt, encoding="utf-8")
                print(f"wrote prompts/{pid}_{name}.txt")
                continue
            if args.from_raw:
                raw_path = OUT / f"{pid}_{name}.raw.txt"
                if not raw_path.exists():
                    print(f"[skip] {raw_path.name} not found", file=sys.stderr)
                    continue
                raw = raw_path.read_text(encoding="utf-8")
                model_used = "manual (chat interface)"
            else:
                print(f"Running {pid} / {name} ...")
                raw = call_model(client, model, prompt)
                (OUT / f"{pid}_{name}.raw.txt").write_text(raw, encoding="utf-8")
                model_used = f"{args.provider}:{model}"
            try:
                result = parse_json(raw)
                error = None
            except (ValueError, json.JSONDecodeError) as e:
                result, error = {}, str(e)
                print(f"  could not parse JSON: {e}", file=sys.stderr)
            record = {"pair_id": pid, "strategy": name, "model": model_used, "result": result}
            if error:
                record["parse_error"] = error
            (OUT / f"{pid}_{name}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
            rows.append(
                {
                    "pair_id": pid,
                    "strategy": name,
                    "gold_type": gold["conflict_type"],
                    "model_type": result.get("conflict_type", ""),
                    "type_correct": str(result.get("conflict_type") == gold["conflict_type"]),
                    "claim_correct (fill in)": "",
                    "explanation_score_1_to_5 (fill in)": "",
                    "notes": "",
                }
            )

    if rows:
        path = ROOT / "results_template.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nDone. Model outputs are in outputs/. Fill in the manual columns of {path.name}.")


if __name__ == "__main__":
    main()
