"""One function per prompting technique. Each returns (prompt, settings) for a single news headline+snippet,
and each technique has a matching parser that turns the raw answer into one of the labels (or None)."""
import re
from collections import Counter

from .data import LABELS
from .llm import parse_json

DEFINITIONS = """- World: international news, politics, conflicts, governments, elections, diplomacy
- Sports: games, teams, athletes, tournaments, transfers, results
- Business: companies, markets, earnings, economy, oil prices, mergers, jobs
- Sci/Tech: technology companies' products, software, internet, science, space, health research"""


def zero_shot(text, **_):
    return f"Classify this news article into one of: {', '.join(LABELS)}.\n\n{text}\n\nCategory:", {}


def role_and_format(text, **_):
    return (f"You are a news editor sorting incoming wire stories into sections.\n"
            f"Sections: {', '.join(LABELS)}.\n"
            f"Reply with the section name only, exactly as written above.\n\nStory: {text}"), {}


def definitions(text, **_):
    return (f"Sort the news story into exactly one section.\n\nSections:\n{DEFINITIONS}\n\n"
            f"If a story is about a tech company's stock or earnings, it is Business. If it is about the product or "
            f"technology itself, it is Sci/Tech.\n\nStory: {text}\n\nReply with the section name only."), {}


def few_shot(text, examples=None, **_):
    shots = "\n\n".join(f"Story: {e.text}\nSection: {e.label}" for e in examples.itertuples())
    return (f"Sort news stories into sections ({', '.join(LABELS)}).\n\n{DEFINITIONS}\n\n{shots}\n\n"
            f"Story: {text}\nSection:"), {}


def chain_of_thought(text, **_):
    return (f"Sort the news story into one section.\n\nSections:\n{DEFINITIONS}\n\nStory: {text}\n\n"
            f"First write one or two sentences about what the story is mainly about and who the main actors are. "
            f"Then on the last line write: Answer: <section>"), {}


def json_output(text, **_):
    return (f"Sort the news story into one section.\n\nSections:\n{DEFINITIONS}\n\nStory: {text}\n\n"
            f'Return JSON: {{"section": one of {LABELS}, "confidence": "low" | "medium" | "high", '
            f'"keywords": [up to 3 words from the story that decided it]}}'), {"json_mode": True}


TECHNIQUES = {
    "1_zero_shot": zero_shot,
    "2_role_and_format": role_and_format,
    "3_definitions": definitions,
    "4_few_shot": few_shot,
    "5_chain_of_thought": chain_of_thought,
    "6_json_output": json_output,
    # 7_self_consistency is chain_of_thought sampled 5 times at temperature 0.7 + majority vote (see run_experiments)
}


def to_label(answer):
    """Map free text to a label. Exact match first, then a few common variations."""
    if not answer:
        return None
    a = answer.strip().strip(".*\"' ").lower()
    for lab in LABELS:
        if a == lab.lower():
            return lab
    aliases = {"sci/tech": "Sci/Tech", "science": "Sci/Tech", "technology": "Sci/Tech", "tech": "Sci/Tech",
               "sci-tech": "Sci/Tech", "world": "World", "sports": "Sports", "sport": "Sports", "business": "Business"}
    found = [lab for key, lab in aliases.items() if re.search(rf"\b{re.escape(key)}\b", a)]
    return found[0] if len(set(found)) == 1 else None


def parse(technique, answer):
    if technique == "6_json_output":
        obj = parse_json(answer) or {}
        return to_label(str(obj.get("section", "")))
    if technique in ("5_chain_of_thought", "7_self_consistency"):
        m = re.findall(r"answer\s*:\s*(.+)", answer or "", flags=re.I)
        return to_label(m[-1]) if m else None
    return to_label(answer)


def majority(labels):
    labels = [l for l in labels if l]
    return Counter(labels).most_common(1)[0][0] if labels else None
