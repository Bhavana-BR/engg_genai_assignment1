# Assignment 1: Detecting Scientific Conflicts with Prompting

Engineering with Generative AI, WS 2026/27. Individual assignment.

The script gives Claude the abstracts of two papers that disagree (labelled Paper A and Paper B)
and asks it to return JSON with `conflicting_claim`, `conflict_type` and `explanation`.
Two prompting strategies are run on every pair:

| Strategy | Idea |
|---|---|
| `direct` | zero-shot, one direct instruction |
| `structured` | the model first extracts question / setting / result of each paper, compares them, then answers |

The same abstract texts are used for both strategies, so only the prompt changes.
The gold labels in `gold/` are never sent to the model. They are only used to check the conflict type.

## Folder layout

```
data/      abstracts: <pair_id>_A.txt and <pair_id>_B.txt
gold/      my reference answers, one JSON per pair
outputs/   model answers: <pair_id>_<strategy>.json (+ .raw.txt with the unparsed reply)
run.py     the script
results_template.csv   written by run.py; manual scores are filled in by hand
```

## How to run

1. Python 3.9+ is needed. Install the dependency:
   ```
   pip install -r requirements.txt
   ```
2. Create a free Gemini API key in Google AI Studio (https://aistudio.google.com/apikey) and set it:
   ```
   export GEMINI_API_KEY="your-key"        # macOS / Linux
   setx GEMINI_API_KEY "your-key"          # Windows (open a new terminal afterwards)
   ```
3. Optional: look at the prompts without calling the API:
   ```
   python run.py --dry-run
   ```
4. Run everything (3 pairs x 2 strategies = 6 calls):
   ```
   python run.py
   ```
   Options: `--model <model-id>` (default ` gemini-3.5-flash-lite`, or set `GEMINI_MODEL`), `--pairs pair1 pair2`
   to run only some pairs, and `--provider claude` to use the Anthropic API instead (needs `ANTHROPIC_API_KEY`).

Temperature is 0 so results are as reproducible as the API allows. The model used is stored in each output file.

### Fallback without an API key (manual mode)

If no API key is available, the same prompts can be pasted into a chat window by hand:

1. `python run.py --export-prompts` writes the 6 prompts to `prompts/`.
2. Paste each prompt into a new chat, and save the reply unchanged as `outputs/<pair_id>_<strategy>.raw.txt`
   (for example `outputs/pair1_direct.raw.txt`).
3. `python run.py --from-raw` parses those replies into the same JSON files and `results_template.csv`.
   The `model` field is then recorded as `manual (chat interface)`.

If this mode is used, say so in the report, because it is less reproducible than the API run.

## Evaluation

`run.py` writes `results_template.csv` with the gold type, the model type and whether they match.
The columns `claim_correct` and `explanation_score_1_to_5` are filled in manually by comparing each
output in `outputs/` with the matching file in `gold/`. The final table is in the report.

## Papers

| Pair | Paper A | Paper B |
|---|---|---|
| pair1 | Peng et al. 2023, Impact of AI on Developer Productivity (GitHub Copilot), arXiv 2302.06590 | Becker et al. 2025 (METR), Early-2025 AI and Experienced Open-Source Developers, arXiv 2507.09089 |
| pair2 | He et al. 2017, Neural Collaborative Filtering, arXiv 1708.05031 | Rendle et al. 2020, NCF vs. Matrix Factorization Revisited, arXiv 2005.09683 |
| pair3 | Kaplan et al. 2020, Scaling Laws for Neural Language Models, arXiv 2001.08361 | Hoffmann et al. 2022, Training Compute-Optimal Large Language Models, arXiv 2203.15556 |

## AI tools used

Claude (claude.ai) helped with paper-pair selection, drafting the gold-label JSON files, and writing
this script and README. All gold labels were checked against the papers by me. The model under test is Google Gemini (see the `model` field in each output file).
