"""
batch_adapt.py
--------------
Batch article adaptation using the CLAP cognitive-load pipeline.

Usage:
    # Adapt A01 for all 18 readers (default):
    python batch_adapt.py

    # Adapt a specific article for specific readers:
    python batch_adapt.py --article A01 --readers P-L-E L-L-M U-E-X

    # Adapt multiple articles for all readers:
    python batch_adapt.py --article A01 A02 A03

Output:
    results/<ARTICLE_ID>_<READER_ID>.json   — one file per (article, reader) pair
    results/batch_summary.json              — summary index of all runs
"""

import argparse
import json
import os
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

from openai import OpenAI

# ── Configuration ─────────────────────────────────────────────────────────────

API_KEY  = os.environ.get("DEEPSEEK_API_KEY")
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL    = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

if not API_KEY:
    raise RuntimeError(
        "Missing DEEPSEEK_API_KEY environment variable.\n"
        "Set it before running, e.g.:\n"
        "    export DEEPSEEK_API_KEY='sk-...'\n"
        "Or add it to a local .env file and source it."
    )

DATA_DIR    = Path(__file__).parent
ARTICLES_FILE = DATA_DIR / "articles_1-12_copy.json"
READERS_FILE  = DATA_DIR / "virtual_readers_copy.json"
OUTPUT_DIR    = DATA_DIR / "results"

# ── Reader-schema label map ───────────────────────────────────────────────────
# K_LABELS converts the raw k_reader value (0.2 / 0.5 / 0.8) into a text label.
# Kept identical to the B_RS baseline so the Prior Knowledge (K) dimension is
# *presented* the same way in both experiments — the CLAP vs. B_RS contrast then
# isolates the controlled use of rewriting strategies, not how the reader is
# described.
K_LABELS = {0.2: "novice", 0.5: "intermediate", 0.8: "expert"}

# ── LLM client ────────────────────────────────────────────────────────────────

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)


def call_llm(prompt: str, max_tokens: int = 4096, temperature: float = 0.2) -> str:
    """Call DeepSeek and return the response text."""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        stream=False,
    )
    return resp.choices[0].message.content


# ── Term scoring helpers ───────────────────────────────────────────────────────

def _quadrant(v_tech: int, v_cent: int) -> tuple:
    """Map (V_tech, V_cent) scores to (quadrant_name, adaptation_strategy)."""
    hi_t, hi_c = v_tech >= 4, v_cent >= 4
    if hi_t and hi_c:  return "Core Expertise",    "Elaborative Scaffolding"
    if hi_t:           return "Peripheral Jargon", "Selective Pruning"
    if hi_c:           return "HF Concept",        "Preserve"
    return                    "Redundant",          "Compress"


def compute_v_cent(term: str, article_text: str, article_title: str = "") -> int:
    """
    Programmatic centrality score — how important is this term to the TEXT's core message?
    Reader-agnostic: same text → same V_cent regardless of who reads it.

    Three components (theory: Lorch & Lorch 1995; Kintsch 1998):
      tf_score    (0-1): normalised term frequency — frequent terms carry the topic
      spread      (0-1): fraction of paragraphs containing the term — breadth of use
                         signals a cross-cutting concept vs. a one-off mention
      pos_bonus   (0-1): position-based salience
                         • title match   → 1.0  (author explicitly named it as core)
                         • first para    → 0.6  (topic introduction)
                         • last para     → 0.3  (conclusion reinforcement)
                         • elsewhere     → 0.0

    Weights: tf=0.40, spread=0.35, position=0.25
    Final score scaled linearly to 1-7.
    """
    term_lower  = term.lower()
    text_lower  = article_text.lower()
    paragraphs  = [p.strip() for p in re.split(r"\n\s*\n", article_text) if p.strip()]
    n_para      = max(len(paragraphs), 1)
    n_words     = max(len(re.findall(r"\b\w+\b", text_lower)), 1)

    # Component 1: term frequency (saturates at 1 occurrence per 100 words)
    count    = len(re.findall(r"\b" + re.escape(term_lower) + r"\b", text_lower))
    tf_score = min(count / n_words * 100, 1.0)   # 1.0 reached at ≥1% frequency

    # Component 2: paragraph spread
    para_hits = sum(1 for p in paragraphs if term_lower in p.lower())
    spread    = para_hits / n_para

    # Component 3: positional salience
    if article_title and term_lower in article_title.lower():
        pos_bonus = 1.0
    elif paragraphs and term_lower in paragraphs[0].lower():
        pos_bonus = 0.6
    elif len(paragraphs) > 1 and term_lower in paragraphs[-1].lower():
        pos_bonus = 0.3
    else:
        pos_bonus = 0.0

    raw    = 0.40 * tf_score + 0.35 * spread + 0.25 * pos_bonus
    v_cent = round(1 + raw * 6)          # map [0,1] → [1,7]
    return max(1, min(7, v_cent))


def score_terms_for_reader(
    terms_raw: list, article_text: str, reader_str: str, article_title: str = ""
) -> list:
    """
    Score each extracted term on two axes, then classify into quadrants.

    V_cent — TEXT-SIDE, computed programmatically (reader-agnostic):
      Uses term frequency, paragraph spread, and positional salience to measure
      how central the term is to the article's core message.
      Same text → same V_cent for all readers.

    V_tech — READER-SIDE, scored by LLM embodying the reader persona:
      How specialised / unfamiliar is this term for THIS specific reader?
      1 = everyday word they know effortlessly
      7 = highly technical jargon they would almost certainly not understand

    Quadrant map:
      Core Expertise     (hi V_tech, hi V_cent) → Elaborative Scaffolding
      Peripheral Jargon  (hi V_tech, lo V_cent) → Selective Pruning
      HF Concept         (lo V_tech, hi V_cent) → Preserve
      Redundant          (lo V_tech, lo V_cent) → Compress

    Returns list of dicts: {term, v_tech, v_cent, quadrant, strategy, rationale}.
    """
    if not terms_raw:
        return []

    # ── Step A: V_cent — programmatic, reader-agnostic ───────────────────────
    v_cent_map = {
        t: compute_v_cent(t, article_text, article_title) for t in terms_raw
    }

    # ── Step B: V_tech — LLM, fully embodying the reader persona ─────────────
    terms_str = "\n".join(f"- {t}" for t in terms_raw)
    prompt = f"""You are simulating the reader described below. Fully embody this persona.

{reader_str}

For each term, reason from THIS READER'S perspective and score:
- V_tech (1-7): how specialised / unfamiliar is this term FOR THIS SPECIFIC READER?
  1 = everyday word this reader knows effortlessly
  7 = highly technical jargon they would almost certainly not know

Note: you are scoring reader familiarity only — not text importance.

Respond with valid JSON only (no markdown fences, no extra text):
{{
  "evaluations": [
    {{
      "term": "<term>",
      "v_tech": <1-7>,
      "rationale": "<one sentence: why this reader would/would not know this term>"
    }}
  ]
}}

Terms to evaluate:
{terms_str}"""

    raw  = call_llm(prompt, max_tokens=4096, temperature=0.2)
    jm   = re.search(r"\{[\s\S]*\}", raw)
    evals = []
    if jm:
        try:
            evals = json.loads(jm.group()).get("evaluations", [])
        except (json.JSONDecodeError, KeyError):
            pass

    # Index LLM results by term for lookup
    vtech_map = {}
    for ev in evals:
        term_key = ev.get("term", "").strip()
        vtech_map[term_key] = {
            "v_tech":    max(1, min(7, int(ev.get("v_tech", 1)))),
            "rationale": ev.get("rationale", ""),
        }

    # ── Step C: combine scores → quadrant ────────────────────────────────────
    scored = []
    for t in terms_raw:
        vc = v_cent_map.get(t, 1)
        ev = vtech_map.get(t, {})
        vt = ev.get("v_tech", 1)
        q, s = _quadrant(vt, vc)
        scored.append({
            "term":      t,
            "v_tech":    vt,
            "v_cent":    vc,
            "quadrant":  q,
            "strategy":  s,
            "rationale": ev.get("rationale", ""),
        })
    return scored


def format_scored_terms(scored_terms: list) -> str:
    """
    Render scored/classified terms grouped by quadrant for use in the IL prompt.
    Each group shows the assigned adaptation strategy so the LLM can act on it.
    """
    buckets = {
        "Core Expertise":    [],
        "Peripheral Jargon": [],
        "HF Concept":        [],
        "Redundant":         [],
    }
    for t in scored_terms:
        buckets.get(t["quadrant"], buckets["Redundant"]).append(t)

    strategy_desc = {
        "Core Expertise":    "Elaborative Scaffolding — explain in depth with analogies/examples",
        "Peripheral Jargon": "Selective Pruning — remove or minimise; not worth explaining",
        "HF Concept":        "Preserve — reader already knows this; keep as-is",
        "Redundant":         "Compress — low value for this reader; consolidate or drop",
    }

    lines = []
    for q, terms in buckets.items():
        if not terms:
            continue
        lines.append(f"\n### {q}  [{strategy_desc[q]}]")
        for t in terms:
            lines.append(
                f"  - {t['term']}  (V_tech={t['v_tech']}, V_cent={t['v_cent']})"
                f"  — {t['rationale']}"
            )
    return "\n".join(lines) if lines else "(no terms scored)"


# ── Prompt builders ───────────────────────────────────────────────────────────

def prompt_term_extraction(text: str) -> str:
    return f"""
## Role
You are a computational linguist. Please analyze the theme of the given article and the specialized terms it contains. These terms are crucial for understanding the content and may pose reading obstacles for readers without relevant prior knowledge.

## Requirements:
The extracted specialized terms must meet the following conditions:
 1. Require specific domain knowledge to understand.
 2. The terms are essential for grasping the main idea of the article; avoid extracting broad or vague vocabulary.
 3. The terms are not clearly explained in the context and may create understanding barriers for general readers.
 4. The terms should be concise and clear, avoiding lengthy or complex expressions, and removing unnecessary symbols.
 5. Merge similar or redundant terms, retaining the more representative terms.
 6. English words linked by "-" are considered a single word.

Step Two:
Review and filter the specialized terms obtained in the previous step, ensuring they meet the following conditions:
- High relevance: Only extract terms closely related to the theme.
- Uniform format: Prioritize using clear terms; retain necessary proper nouns in English.
- Deduplication and merging: Merge similar or redundant terms.

Text content:
{text}

## Output:
Output a list of specialized terms, separated by commas.
"""


def prompt_IL_strategy(text: str, scored_terms_block: str, reader: str) -> str:
    return f"""
## Task Description
Based on the following input, generate an optimized Internal Cognitive Load (ICL) strategy that makes the article easier to understand for a specific reader.

## Input Content
### Article Content:
{text}

### Reader Information:
{reader}

### Term Analysis — scored from THIS READER's perspective
Each term has been scored on:
  V_tech (1-7): how specialised / unfamiliar the term is FOR THIS READER
  V_cent (1-7): how central the term is to the article's CORE MESSAGE
And classified into one of four quadrants with a recommended adaptation strategy:
{scored_terms_block}

### Optimization Goals: Enhance Internal Cognition

1. <Terms for Elaborative Scaffolding> (Core Expertise quadrant):
   These are high V_tech AND high V_cent terms — difficult for this reader AND essential.
   They MUST be included in the adapted text with accessible explanation (analogy, example, metaphor).
   List them here.

2. <Terms to Prune> (Peripheral Jargon quadrant):
   These are high V_tech but low V_cent — jargon not worth explaining.
   Remove or replace them with plain language in the adapted text.
   List them here.

3. <Terms to Preserve> (HF Concept quadrant):
   These are low V_tech but high V_cent — familiar to this reader AND essential to the core message.
   They MUST appear in the adapted text as-is; no explanation needed, but do not remove them.
   List them here.

4. <Terms to Compress> (Redundant quadrant):
   Low V_tech AND low V_cent for this reader — safe to omit or merge.
   List them here.

5. <Final Terms Included in Summary>:
   Based on the quadrant analysis above, list the 6–12 terms that should appear in the final
   adapted text:
   - Core Expertise terms MUST be included with explanation (Elaborative Scaffolding).
   - HF Concept terms MUST be included as-is (Preserve).
   - Peripheral Jargon terms MUST be excluded or replaced with plain language.
   - Redundant terms MUST be omitted or merged.

6. Complexity of Text Content:
   1. <Text Length>: Ensure the reader can finish reading within 2 minutes. Provide a word count range.
   2. <Complexity Strategy>: Adjust sentence structure and vocabulary depth to match this reader's
      background — guided by their Prior Knowledge (K) and Cognitive Style (S) from the
      Reader Schema (RS) block above.

## Output Format Requirements:
1. <Terms for Elaborative Scaffolding>
2. <Terms to Prune>
3. <Terms to Preserve>
4. <Terms to Compress>
5. <Final Terms Included in Summary>
6. <Article Length and Estimated Reading Time>
7. <Complexity Strategy>
"""


def prompt_EL_strategy(text: str, reader: str, IL_strategy: str) -> str:
    return f"""
## Task Description
Based on the following input, generate an optimized External Cognitive Load (ECL) strategy.
This strategy controls HOW the adapted text is structured and presented — not what it says.
Use the reader's cognitive_style and reading_motivation (from the Reader profile) and the
term-level decisions from the IL Strategy to make every choice concrete and reader-specific.

## Input Content
### Article Content:
{text}

### Reader:
{reader}

### IL Strategy:
{IL_strategy}

## Optimization Goal: Reduce Extraneous Cognitive Load

## 1. <Bold Key Information Strategy>
Apply bolding rules derived directly from the IL Strategy quadrant results:
(1) Bold every term listed under <Terms for Elaborative Scaffolding> (Core Expertise):
    these are unfamiliar AND essential — bolding signals "an explanation follows here".
(2) Bold every term listed under <Terms to Preserve> (HF Concept):
    these are familiar AND central — bolding supports navigation without slowing the reader.
(3) Do NOT bold any term from <Terms to Prune> or <Terms to Compress>:
    those terms are being removed or minimised; bolding them would mislead the reader.
(4) Logical-connector guidance — differentiated by cognitive_style:
    - Logical reader: insert explicit transition phrases (e.g., "therefore", "as a result",
      "in contrast") immediately before or after each bolded Core Expertise term to mark its
      logical role in the argument.
    - Emotional reader: do NOT add analytical connectors; instead use smooth narrative
      bridges ("this led to…", "what made this remarkable was…") to keep story flow intact.

## 2. <Structuring Strategy>
Organise the adapted text into paragraphs based on the reader's cognitive_style:
- Logical reader: use numbered or bulleted sections; one idea per unit; begin each paragraph
  with a topic sentence; separate Core Expertise explanations into their own labelled block.
- Emotional reader: use continuous flowing paragraphs; each paragraph carries one emotional
  or narrative beat; avoid bullet lists that fragment the reading experience.

## 3. <Structured Expression Strategy>
Select ONE article-level structure based on the reader's cognitive_style × reading_motivation:

  cognitive_style=logical, reading_motivation=utility     → Topic Sentence Method:
      lead with the key finding or practical takeaway, then support with evidence.
  cognitive_style=logical, reading_motivation=learning    → Cause-Effect Structure:
      make the reasoning chain explicit step by step.
  cognitive_style=logical, reading_motivation=entertainment → Topic Sentence Method:
      clear argument with a compelling opening fact or statistic.
  cognitive_style=emotional, reading_motivation=utility   → Problem-Solution with human impact:
      frame the finding as a concrete real-world benefit or risk to people.
  cognitive_style=emotional, reading_motivation=learning  → Problem-Solution with human story:
      anchor abstract ideas in a specific person's or community's experience.
  cognitive_style=emotional, reading_motivation=entertainment → Narrative Arc:
      open with a hook, build tension around the Core Expertise terms, resolve at the end.

State which structure you have selected and why it matches this reader.

## 4. <Content Guidance Strategy>
Provide inter-term bridging and explanation depth calibrated to the reader's Prior Knowledge
(K) level — read the K label from the Reader Schema (RS) block — and the Core Expertise terms
identified in the IL Strategy:

  K = novice:
    - Insert an explicit bridging sentence between every two Core Expertise terms.
    - Define each Core Expertise term before it is first used; do not assume any prior exposure.
    - Use analogy chains: connect each new concept to something from the reader's known domain.

  K = intermediate:
    - Use brief parenthetical clarifications for Core Expertise terms on first occurrence only.
    - Assume the reader knows all HF Concept terms; no re-explanation needed.
    - One bridging sentence per paragraph is sufficient.

  K = expert:
    - Minimal guidance; trust the reader's background for HF Concept terms entirely.
    - Only flag findings that are counter-intuitive or contradict established knowledge.
    - No bridging sentences required; logical flow alone suffices.

Also state which guidance tier applies to this reader and list the Core Expertise terms
that require bridging treatment.

## Output Requirements:
<Bold Key Information Strategy>
<Structuring Strategy>
<Structured Expression Strategy>
<Content Guidance Strategy>
"""


def prompt_GL_strategy(text: str, reader: str, EL_strategy: str) -> str:
    return f"""
## Task Description
Generate a Germane Cognitive Load (GCL) strategy that maximises productive schema-building
for the specific reader. This layer controls HOW concepts are explained and how the reader
is engaged — not the structure (already decided in EL Strategy).

## Input Content
### Article Content:
{text}

### Reader:
{reader}

### EL Strategy (structure already decided — do not re-specify):
{EL_strategy}

## Optimization Goal: Maximise Productive Schema-Building

### 1. <Term Explanation Method>
For each term listed under <Terms for Elaborative Scaffolding> (Core Expertise) in the
EL Strategy, craft an explanation that bridges new knowledge to the reader's existing schemas
(Ausubel 1968), calibrated by their Prior Knowledge (K) level — read the K label from the
Reader Schema (RS) block — and knowledge domain:

  K = novice:
    - Use a two-step analogy chain: first connect to something from everyday life,
      then bridge to the scientific concept. Avoid all secondary jargon in the explanation.
    - Example pattern: "Think of X like [everyday thing]. In this context, X means [concept]."

  K = intermediate:
    - Use a single domain-adjacent analogy drawn from the reader's known field
      (as described in their profile). One sentence of explanation per term is sufficient.

  K = expert:
    - No full analogy needed. Use a brief contrastive clarification if the term is used
      in an unusual way, otherwise use it directly.

For <Terms to Preserve> (HF Concept): use the term directly — no explanation.

At the end of the adapted article, add one sentence recommending specialised sources for
readers who want deeper technical detail on the Core Expertise terms.

### 2. <Engagement Strategy>
Tailor the tone and engagement hooks to the reader's reading_motivation:

  reading_motivation = entertainment:
    - Open with a surprising fact, counter-intuitive finding, or vivid human consequence.
    - Keep language relaxed and conversational. Avoid academic hedging ("it is suggested that").
    - Do not dwell on methodology; focus on what was discovered and why it is remarkable.

  reading_motivation = learning:
    - Open with the core question or problem the article addresses.
    - Make the knowledge gain explicit: "By the end of this summary you will understand X."
    - Include one concrete real-world application or implication per Core Expertise term.

  reading_motivation = utility:
    - Lead with the practical takeaway or actionable implication in the first sentence.
    - For each Core Expertise term, state its practical consequence directly after the explanation.
    - Omit background history or methodology details that do not affect the practical conclusion.

### 3. <Narrative Style>
Select ONE narrative style based on the reader's cognitive_style (S_style) × reading_motivation.
Read these two fields from the Reader profile above before choosing. Apply only the selected style — do not blend styles.

  cognitive_style=logical, reading_motivation=entertainment  → Style 4: Data & Facts Visualisation
      Present key numbers and findings as vivid comparisons; let the data tell the story.
  cognitive_style=logical, reading_motivation=learning       → Style 6: Logical Structure
      Explicit if-then reasoning chains; label each step; summarise at the end (Style 7 close).
  cognitive_style=logical, reading_motivation=utility        → Style 7: Repetition & Summary
      State the key finding, support it, restate it as a clear takeaway.
  cognitive_style=emotional, reading_motivation=entertainment → Style 5: Suspense & Reversal
      Build tension around an unexpected finding; deliver a narrative payoff.
  cognitive_style=emotional, reading_motivation=learning     → Style 1: Storytelling
      Centre the explanation on a person, team, or community affected by the discovery.
  cognitive_style=emotional, reading_motivation=utility      → Style 2: Emotional Narrative
      Frame practical implications through the lens of human impact and lived consequence.

State which style you selected and give one example sentence demonstrating that style
applied to the Core Expertise terms in this article.

## Output Requirements:
<Term Explanation Method>
<Engagement Strategy>
<Narrative Style>
"""


def prompt_regenerate(text: str, IL: str, EL: str, GL: str) -> str:
    return f"""
## Role Description:
Integrate the provided <Internal Cognitive Optimization Strategies>, <External Cognitive Load Reduction Strategies>, and <Relevant Cognitive Load Optimization> to produce an adapted article for the target reader.

## Task Description:
Rewrite the original article strictly following the three strategies below. Pay particular attention to the term-level decisions from the IL Strategy — these are NON-NEGOTIABLE:

### Term handling rules (from IL Strategy — enforce exactly):
- <Terms for Elaborative Scaffolding> (Core Expertise): MUST appear in the adapted text, each accompanied by an accessible explanation (analogy / metaphor / example) as specified in the GL Strategy.
- <Terms to Preserve> (HF Concept): MUST appear in the adapted text as-is; no explanation required.
- <Terms to Prune> (Peripheral Jargon): MUST be removed or replaced with plain-language equivalents; do not explain them.
- <Terms to Compress> (Redundant): MUST be omitted or merged; do not include them.

### Length and complexity (from IL Strategy):
Adhere to the word count range and complexity level specified in <Article Length> and <Complexity Strategy>.

### Structure and presentation (from EL Strategy):
Apply the bolding, paragraph structure, and logical guidance decisions exactly as specified.

### Narrative style (from GL Strategy):
Apply the explanation method for Core Expertise terms and the narrative / engagement style specified.

## Original Content:
{text}

## Internal Cognitive Optimization:
{IL}

## External Cognitive Load Reduction Strategies:
{EL}

## Relevant Cognitive Load Optimization:
{GL}

## Output Format:
Please output in the following format:
<Optimized Content> Output content
</Optimized Content>
"""


# ── Core pipeline ─────────────────────────────────────────────────────────────

def format_reader(profile: dict) -> str:
    """Convert a reader profile dict to a readable string for the LLM.

    The string leads with an EXPLICIT Reader Schema (RS) triplet — K / P / S —
    formatted the same way as the B_RS baseline, so the three controlled reader
    dimensions are *presented* identically in both experiments. This keeps the
    CLAP vs. B_RS comparison focused on the controlled use of rewriting
    strategies, not on how the reader is described.

    Prior Knowledge (K) is shown as a TEXT LABEL (novice / intermediate /
    expert) via K_LABELS — never as the raw k_reader number.
    """
    p = profile.get("persona", {})
    s = profile.get("schema", {})

    # ── Reader Schema (RS): the three controlled cognitive dimensions ────────
    k_reader   = s.get("k_reader", "")
    k_label    = K_LABELS.get(k_reader, f"k={k_reader}")   # numeric → text label
    motivation = s.get("reading_motivation", "")
    style      = s.get("cognitive_style", "")

    # background qualifies the K dimension (built the same way as in B_RS)
    bg_parts = []
    if p.get("field_of_study"):
        bg_parts.append(p["field_of_study"])
    if p.get("profession"):
        bg_parts.append(p["profession"])
    background = "; ".join(bg_parts) if bg_parts else "general background"

    lines = [
        "=== Reader Schema (RS) — controlled reader dimensions ===",
        f"- Prior Knowledge (K): {k_label} in this domain; background in {background}",
        f"- Reading Motivation (P): {motivation}-oriented",
        f"- Cognitive Style (S): {style}",
        "",
        "=== Reader Persona detail ===",
        f"Reader ID: {profile.get('id', '')}",
        f"Name: {p.get('name', '')}",
        f"Age: {p.get('age', '')}",
        f"Education: {p.get('education', '')}",
        f"Profession: {p.get('profession', '')}",
        f"Field of Study: {p.get('field_of_study', '')}",
        f"Domain Expertise: {json.dumps(p.get('domain_expertise', {}), ensure_ascii=False)}",
        f"Interests: {', '.join(p.get('interests', []))}",
        f"Reading Habits: {p.get('reading_habits', '')}",
        f"Typical Reading Context: {p.get('typical_reading_context', '')}",
    ]
    return "\n".join(lines)


def process_article_for_reader(
    article_text: str, reader_profile: dict, article_title: str = ""
) -> dict:
    """Run the full 6-step CLAP pipeline for one (article, reader) pair.

    Steps:
      1. Extract domain terms from the article (reader-agnostic).
      2. Score terms: V_cent programmatically (text-side) + V_tech via LLM reader persona.
      3. Generate IL strategy using quadrant-classified terms.
      4. Generate EL strategy.
      5. Generate GL strategy.
      6. Generate the adapted article.
    """
    reader_str = format_reader(reader_profile)

    print("  [1/6] Extracting terms...")
    terms_raw_text = call_llm(prompt_term_extraction(article_text))
    terms_list = [t.strip() for t in re.split(r"[,\n]", terms_raw_text) if t.strip()]

    print("  [2/6] Scoring terms (V_cent=programmatic | V_tech=reader persona)...")
    scored_terms = score_terms_for_reader(
        terms_list, article_text, reader_str, article_title=article_title
    )
    scored_terms_block = format_scored_terms(scored_terms)

    print("  [3/6] Generating IL strategy...")
    IL = call_llm(prompt_IL_strategy(article_text, scored_terms_block, reader_str))

    print("  [4/6] Generating EL strategy...")
    EL = call_llm(prompt_EL_strategy(article_text, reader_str, IL))

    print("  [5/6] Generating GL strategy...")
    GL = call_llm(prompt_GL_strategy(article_text, reader_str, EL))

    print("  [6/6] Generating adapted article...")
    final_text = call_llm(prompt_regenerate(article_text, IL, EL, GL))

    return {
        "final_text": final_text,
        "extracted_terms": terms_raw_text,
        "scored_terms": scored_terms,
        "strategies": {"IL": IL, "EL": EL, "GL": GL},
    }


# ── Batch runner ──────────────────────────────────────────────────────────────

def load_data():
    with open(ARTICLES_FILE, encoding="utf-8") as f:
        articles = json.load(f)
    with open(READERS_FILE, encoding="utf-8") as f:
        readers_data = json.load(f)
    readers = {p["id"]: p for p in readers_data["profiles"]}
    return articles, readers


def run_batch(article_ids: list[str], reader_ids: list[str]):
    OUTPUT_DIR.mkdir(exist_ok=True)
    articles, readers = load_data()

    summary_path = OUTPUT_DIR / "batch_summary.json"
    # Load existing summary if present
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {}

    total = len(article_ids) * len(reader_ids)
    done = 0

    for art_id in article_ids:
        if art_id not in articles:
            print(f"[SKIP] Article '{art_id}' not found in data file.")
            continue
        article_text = articles[art_id]["Content"]
        article_title = articles[art_id].get("Title", art_id)

        for r_id in reader_ids:
            done += 1
            key = f"{art_id}_{r_id}"
            out_path = OUTPUT_DIR / f"{key}.json"

            # Skip already-completed runs
            if out_path.exists():
                print(f"[{done}/{total}] SKIP (already done): {key}")
                continue

            if r_id not in readers:
                print(f"[{done}/{total}] SKIP — reader '{r_id}' not found.")
                continue

            print(f"\n[{done}/{total}] Processing: article={art_id}  reader={r_id}")
            t0 = time.time()

            try:
                result = process_article_for_reader(
                    article_text, readers[r_id], article_title=article_title
                )
                elapsed = round(time.time() - t0, 1)

                output = {
                    "article_id": art_id,
                    "article_title": article_title,
                    "reader_id": r_id,
                    "reader_label": readers[r_id].get("label", ""),
                    "timestamp": datetime.now().isoformat(),
                    "elapsed_seconds": elapsed,
                    **result,
                }

                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(output, f, ensure_ascii=False, indent=2)

                summary[key] = {
                    "article_id": art_id,
                    "reader_id": r_id,
                    "status": "done",
                    "timestamp": output["timestamp"],
                    "elapsed_seconds": elapsed,
                    "output_file": str(out_path.name),
                }
                print(f"  Done in {elapsed}s → {out_path.name}")

            except Exception as e:
                elapsed = round(time.time() - t0, 1)
                print(f"  ERROR: {e}")
                traceback.print_exc()
                summary[key] = {
                    "article_id": art_id,
                    "reader_id": r_id,
                    "status": "error",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat(),
                }

            # Persist summary after every run
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nAll done. Results in: {OUTPUT_DIR}")
    print(f"Summary: {summary_path}")


# ── CLI entry point ────────────────────────────────────────────────────────────

ALL_READER_IDS = [
    "P-L-E", "P-L-M", "P-L-X",
    "L-L-E", "L-L-M", "L-L-X",
    "U-L-E", "U-L-M", "U-L-X",
    "P-E-E", "P-E-M", "P-E-X",
    "L-E-E", "L-E-M", "L-E-X",
    "U-E-E", "U-E-M", "U-E-X",
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch CLAP article adaptation")
    parser.add_argument(
        "--article", nargs="+", default=["A01"],
        help="Article ID(s) to process (default: A01)"
    )
    parser.add_argument(
        "--readers", nargs="+", default=ALL_READER_IDS,
        help="Reader ID(s) to process (default: all 18)"
    )
    args = parser.parse_args()

    run_batch(article_ids=args.article, reader_ids=args.readers)
