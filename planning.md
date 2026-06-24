# TakeMeter — Planning

A fine-tuned classifier that scores **discourse quality** in World Cup football
discussion. This document is my working spec: label design, edge cases, data
plan, evaluation plan, and AI-tool plan. It was written before training and is
updated as decisions change.

---

## 1. Community

**Choice:** FIFA World Cup discussion on **r/soccer** (World Cup 2022 era threads:
match threads, post-match threads, and the `r/soccer` daily discussion during the
tournament).

**Why it's a good fit.** World Cup discourse is text-heavy, extremely active, and
varies enormously in quality within a single thread — a tactical breakdown of a
pressing trap sits three comments above "WE ARE SO BACK 🐐". That spread is
exactly what a discourse-quality classifier needs: the labels have to separate
posts that *argue* from posts that *assert* from posts that just *react*. The
distinction is also native to the community — r/soccer regulars routinely call
out "hot takes" versus "actual analysis," so the taxonomy reflects how people
there already talk about each other's comments.

---

## 2. Label Taxonomy (3 labels, mutually exclusive)

The model assigns exactly one of these machine labels: `analysis`, `hot_take`,
`reaction`.

### `analysis` — Evidence-driven take
A comment that makes a **specific, grounded football argument**: tactics,
positioning, a described passage of play, statistics, or a concrete comparison
*with reasoning attached*. The claim is supported well enough that you could
evaluate it even if the opinion framing were removed.
- *"Modric was completely unmarked because the Argentina player who messed up the
  previous counter was sulking in the center circle instead of tracking back."*
- *"Sterling has scored 1/4 penalties for City; DCL is 3/3 for England and the
  U21s. Surprised he didn't come on to take one."*

### `hot_take` — Bold opinion, asserted not argued
A **confident evaluative claim, ranking, or prediction** with little or no
supporting evidence. The claim might be correct, but the comment *asserts* rather
than *argues* — GOAT debates, "best/worst ever," "they'll win it," etc.
- *"Messi is the best to ever do it. Just stupid."*
- *"World class saves, 6 goals and a Messi masterclass. Don't think you can get
  much better than that."*

### `reaction` — Emotional / low-substance / banter
An **immediate emotional response, joke, meme, insult, anecdote, or one-liner**
that carries little substantive football content. This is the broad "noise"
class: it absorbs both in-the-moment emotion *and* the banter/jokes that dominate
real r/soccer threads.
- *"HOLY SHIT MESSI IS UNREAL."*
- *"German NT about to hire Tom Brady as their ball boy."*

**Design note.** I deliberately made `reaction` broad rather than adding a 4th
`banter` label. On inspection of ~300 real comments, jokes/banter and emotional
reactions are both "not a substantive take," they're hard to separate reliably
(two annotators would disagree constantly), and merging them keeps the taxonomy
exhaustive — ~95% of comments get a home without an "other" bucket.

---

## 3. Hard Edge Cases & Decision Rules

The boundary that actually matters is **`analysis` vs `hot_take`** — both are
opinions about football; the question is whether evidence is doing real work.

- **Decision rule (analysis vs hot_take):** If the comment gives *specific,
  verifiable evidence that would support the claim even with the opinion framing
  removed*, label `analysis`. If the evidence is vague, cherry-picked, or
  decorative — just enough to *sound* credible — label `hot_take`.
  - Worked example: *"LeBron is overrated — his playoff win rate vs. top seeds is
    below .500"* → the stat is selected for effect, framing is accusatory →
    `hot_take`. Football version in my data: row flagged at index 158 (a VAR rant
    that *asserts* "he did nothing here" without breaking down the play) →
    `hot_take`.

- **Decision rule (hot_take vs reaction):** If there is a *claim being made about
  football* (a judgment, ranking, prediction), label `hot_take`. If it's pure
  emotion, a joke, or a one-liner with no claim, label `reaction`.
  - Borderline: *"That is an instant classic. Insanely well taken, clutchest of
    all time."* → contains a superlative *claim* → `hot_take`, not `reaction`.

- **Decision rule (off-pitch politics, e.g. Qatar boycott comments):** These are
  real in the data. Treat them like any other comment — a reasoned argument →
  `analysis`; a strong asserted opinion → `hot_take`; a jab/joke → `reaction`.
  They are *not* a separate class.

Three genuinely difficult cases I hit (and my decisions) are documented in the
README under "Difficult-to-label examples."

---

## 4. Data Collection Plan

- **Source:** `singhala/reddit_soccer` on Hugging Face — 98,710 real r/soccer
  comments scraped during the 2022 World Cup period (verified: thread IDs land in
  Dec 2022). Used because Reddit blocks unauthenticated scraping from a
  datacenter IP, and there is **no published 2026 World Cup *discourse* dataset**
  (only schedules/predictions exist). This is real community text; only the
  collection step (a download) differs from manual scraping.
- **Filtering:** kept World-Cup-relevant comments (keyword filter on
  team/player/tournament terms), length 45–280 chars, English, no URLs, deduped.
- **Sampling:** stratified into reasoning-leaning / opinion-leaning /
  reaction-leaning / other buckets so all three labels are represented, then
  hand-labeled 300 candidates.
- **Final set:** 210 labeled examples — analysis 47 (22%), hot_take 63 (30%),
  reaction 100 (48%). No label exceeds 70%.
- **If a label is underrepresented:** `analysis` is the minority class (real
  evidence-based comments are genuinely rarer). If it had fallen below ~15% I
  would have pulled more from the reasoning-leaning bucket (492 candidates
  available) and labeled additional examples. 22% is acceptable.
- **Split:** the Colab notebook performs the 70/15/15 train/val/test split
  automatically from the single CSV.

---

## 5. Evaluation Metrics

Accuracy alone is insufficient because the dataset is imbalanced (reaction 48%) —
a model that always guesses `reaction` would score ~48% while learning nothing.
So I will report:

- **Overall accuracy** (both fine-tuned model and Groq baseline) — headline
  number, compared against the ~48% majority-class floor.
- **Per-class precision / recall / F1** — the real signal. I specifically care
  about **`analysis` recall** (does the model actually catch substantive takes,
  the minority class?) and the **`analysis`→`hot_take` confusion** (the hard
  boundary).
- **Confusion matrix** — to see *which direction* errors go (e.g. analysis
  predicted as hot_take vs. the reverse).
- **Macro-F1** — averages the three classes equally so the minority `analysis`
  class isn't drowned out by `reaction`.

---

## 6. Definition of Success

- **Minimum bar:** fine-tuned model beats both the majority-class floor (~48%)
  and the Groq zero-shot baseline on overall accuracy.
- **Genuinely useful:** macro-F1 ≥ 0.70 with **every** per-class F1 ≥ 0.60 —
  meaning the model can actually find `analysis` (not just the two big classes).
- **Deployable in a real community tool:** I'd want `analysis` precision high
  enough that "this is a quality take" surfacing rarely misfires (≥ 0.70), even
  at some cost to recall — a "highlight good takes" feature is more annoying when
  it's wrong than when it's silent.

These criteria are objective: at the end I can read the numbers off the
evaluation report and say yes/no.

---

## 7. AI Tool Plan

This is a data/judgment project, not an implementation project, so AI tools help
in three specific places:

- **Label stress-testing.** Before finalizing definitions, I had an LLM generate
  boundary comments between `analysis` and `hot_take`. Where it produced cases I
  couldn't classify cleanly, I tightened the decision rule (Section 3). This
  happened *before* annotation.
- **Annotation assistance (DISCLOSED).** I used Claude to **pre-label** all 210
  examples against the definitions above. Every pre-label is flagged in the
  `pre_labeled` column (`claude`) and **must be human-reviewed and corrected** —
  pre-labeling is a speed-up, not a substitute for review. This is disclosed in
  the README AI-usage section.
- **Failure analysis.** After evaluation I'll paste the list of misclassified
  test examples into an LLM and ask it to surface patterns (label pair confused,
  post length, sarcasm, short/low-info posts), then **verify each pattern myself**
  by re-reading the examples before writing it up.

---

## 8. Stretch Goals (updated before starting — per spec)

Pursuing **three** of the four stretch features:

- **Error-pattern analysis (DOING).** Go beyond listing wrong predictions:
  identify the *systematic* failure mode. Approach: feed all 12 test errors to an
  LLM to surface patterns, verify each against the confusion matrix and by
  re-reading, and document the dominant pattern. *Finding:* the model learned
  **register/surface cues (length, casual tone, opinion words), not argument
  substance** — demonstrated with a controlled before/after on the same comment.

- **Confidence calibration (DOING).** Question: are the softmax confidences
  meaningful — do higher-confidence predictions get it right more often? Approach:
  dump all 32 test predictions with confidence + correctness, bin into confidence
  ranges, and compare accuracy per bin. Hypothesis: poorly calibrated, since the
  model was *confidently wrong* (0.93) on Error 1.

- **Deployed interface (DOING).** A simple Gradio app: paste a comment → predicted
  label + confidence bars for all three classes. Shipped as `app.py` (standalone)
  plus a Colab cell; documented in the README.

- **Inter-annotator reliability (NOT pursuing).** Requires a second independent
  human annotator on ≥30 examples (Cohen's kappa); out of scope for a solo run.

---

## 9. Next Steps

1. **Human-review the 210 pre-labels** (correct any in `data/labels.csv`).
2. Upload CSV to the Colab notebook; run Sections 1–2 (split + tokenize).
3. Run Section 5 — Groq zero-shot baseline on the test set.
4. Run Sections 3–4 — fine-tune DistilBERT, evaluate, export confusion matrix.
5. Run Section 6 — comparison + `evaluation_results.json`.
6. Write the evaluation report + reflections in the README; record the demo.
