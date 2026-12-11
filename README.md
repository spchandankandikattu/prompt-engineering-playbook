# Prompt Engineering Playbook: Measured, Not Guessed

Seven prompting techniques tested on the same 200 news articles (AG News, 4 topics), with accuracy, invalid-answer
rate, cost (tokens) and latency for each. The point is to treat prompts like models: change one thing, measure on a
fixed test set.

**Tools:** Python, Google Gemini API, pandas, scikit-learn metrics, pytest

## Techniques compared
| # | Technique | What changes |
|---|---|---|
| 1 | Zero-shot | category names only |
| 2 | Role + output format | "news editor", answer with the exact label |
| 3 | Definitions + edge-case rule | what each category covers, tech-company stock news = Business |
| 4 | Few-shot | 8 labelled examples (2 per class) from a separate pool |
| 5 | Chain of thought | short reasoning, then `Answer: <label>` |
| 6 | Structured JSON | section + confidence + keywords |
| 7 | Self-consistency | 5 reasoning samples at temperature 0.7, majority vote |

## How it works
- `src/llm.py` - thin wrapper: Gemini or a mock provider, rate limiting, retries, and a **disk cache** (re-running an experiment costs nothing).
- `src/techniques.py` - one function per technique + parsers that map messy answers ("**Sci/Tech.**", "technology") to labels, and refuse ambiguous ones.
- `run_experiments.py` - runs everything, writes `results/results.csv`, `results/predictions.csv` and a chart.
- `tests/` - parsing tests (pytest).

## Results
<!-- paste the main tables / charts from your run here (reports/figures has the saved charts) -->

![techniques](results/techniques.png)

## Run
```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...            # free key: https://aistudio.google.com/apikey
python run_experiments.py --n 200
python run_experiments.py --n 40 --provider mock   # dry run without a key
pytest -q
```

## Author

**S P Chandan Kandikattu** - [LinkedIn](https://www.linkedin.com/in/<your-profile>)
