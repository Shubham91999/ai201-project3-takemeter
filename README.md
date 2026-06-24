# TakeMeter ⚽📊

A fine-tuned text classifier that scores **discourse quality** in FIFA World Cup
football discussion. Given a Reddit comment, TakeMeter predicts whether it is an
evidence-driven **analysis**, a bold-but-unsupported **hot take**, or a
low-substance **reaction**.

> Working notes, edge-case rules, and the full design rationale live in
> [`planning.md`](planning.md). This README is the standalone final report.

---

## 1. Community & Reasoning

**Community:** FIFA World Cup discussion on **r/soccer** (World Cup 2022 threads —
match threads, post-match threads, tournament discussion).

World Cup discourse is text-heavy, hugely active, and varies wildly in quality
*within a single thread* — a tactical breakdown can sit directly above
"WE ARE SO BACK 🐐". That spread is what makes discourse-quality classification
interesting here: the labels must separate comments that **argue** from comments
that **assert** from comments that just **react**. The distinction is also native
to r/soccer, where users openly call out "hot takes" versus "actual analysis."

*(Note on year: the tournament is live in 2026, but no public 2026 World Cup
**discourse** dataset exists yet — only schedules/predictions. A hot take vs. an
analysis looks the same in 2022 as in 2026, so a real 2022 r/soccer corpus is a
valid, year-independent basis for the task. See [`planning.md`](planning.md) §4.)*

---

## 2. Label Taxonomy

Exactly one label per comment. Machine labels: `analysis`, `hot_take`, `reaction`.

### `analysis` — Evidence-driven take
A specific, grounded football argument: tactics, positioning, a described passage
of play, stats, or a concrete comparison *with reasoning attached*.
- *"Modric was completely unmarked because the Argentina player who messed up the
  previous counter was sulking in the center circle instead of tracking back."*
- *"Sterling has scored 1/4 penalties for City; DCL is 3/3 for England and the
  U21s. Surprised he didn't come on to take one."*

### `hot_take` — Bold opinion, asserted not argued
A confident evaluative claim, ranking, or prediction with little/no support. The
claim might be true, but it's *asserted*, not *argued*.
- *"Messi is the best to ever do it. Just stupid."*
- *"World class saves, 6 goals and a Messi masterclass. Don't think you can get
  much better than that."*

### `reaction` — Emotional / low-substance / banter
An immediate emotional response, joke, meme, insult, anecdote, or one-liner with
little substantive football content (the broad "noise" class).
- *"HOLY SHIT MESSI IS UNREAL."*
- *"German NT about to hire Tom Brady as their ball boy."*

**Why `reaction` is broad (not a separate `banter` label):** in ~300 real
comments, jokes/banter and pure emotion are both "not a substantive take," are
hard to separate reliably, and merging them keeps the taxonomy exhaustive
(~95% of comments get a home with no "other" bucket).

---

## 3. Data

### Source & collection
- **Source:** [`singhala/reddit_soccer`](https://huggingface.co/datasets/singhala/reddit_soccer)
  on Hugging Face — 98,710 real r/soccer comments from the 2022 World Cup period.
- **Why a dataset and not live scraping:** Reddit blocks unauthenticated scraping
  from a datacenter IP (HTTP 403), and there is no published 2026 World Cup
  *discourse* dataset. This is real community text — only the collection step
  (a download) differs from manual scraping.
- **Filtering:** World-Cup-relevant comments (team/player/tournament keywords),
  length 45–280 chars, English, no URLs, deduplicated → stratified sample of 300
  candidates → hand-labeled.

### Labeling process
All 210 examples were **pre-labeled by an LLM (Claude) and then human-reviewed**
against the definitions in §2. Pre-labels are flagged in the `pre_labeled` column.
See [AI Usage](#9-ai-usage) for disclosure. Borderline decisions are recorded in
the `notes` column of [`data/labels.csv`](data/labels.csv).

### Label distribution (210 examples)

| Label | Count | Share |
|---|---|---|
| `reaction` | 100 | 48% |
| `hot_take` | 63 | 30% |
| `analysis` | 47 | 22% |
| **Total** | **210** | 100% |

No label exceeds 70%. `analysis` is the minority class — genuine evidence-based
comments are rarer in the wild, which is itself an honest finding.

### Three difficult-to-label examples (and decisions)

1. **"Russia will count as a World Cup hosted by a European nation since most of
   the stadiums were on Russia's European side and Russia is a UEFA member."**
   → analysis vs. reaction. It's not *football* analysis, but it *is* a claim
   backed by verifiable reasoning. **Decision: `analysis`** — the rule is "is
   evidence doing real work," and here it is, even off-pitch.

2. **"He averages one bicycle kick goal per game this year, that's much better
   than Messi and Ronaldo combined."**
   → hot_take vs. reaction. Superficially a statistical claim, but it's obvious
   hyperbole/banter, not a serious argument. **Decision: `reaction`** — the
   "evidence" is a joke, so no real claim is being argued.

3. **"Why even have VAR if you don't know how to use it correctly. No reason to
   send Messi off, he did nothing here. Argentina is getting fucked by the refs
   this tournament."**
   → analysis vs. hot_take. It references a specific incident but *asserts*
   ("he did nothing here") instead of breaking down the play. **Decision:
   `hot_take`** — accusatory framing, evidence is decorative not load-bearing.

---

## 4. Fine-Tuning Approach

- **Base model:** `distilbert-base-uncased` (HuggingFace).
- **Setup:** fine-tuned in Google Colab (T4 GPU) on the 70% train split, validated
  on 15%, evaluated on the held-out 15% test split. Tokenization and split handled
  by the starter notebook.
- **Final hyperparameters:** 12 epochs, learning rate 4e-5, batch size 8, weight
  decay 0.01, 50 warmup steps, `load_best_model_at_end=True`
  (`metric_for_best_model="accuracy"`).

> **Key hyperparameter decision — epochs + best-checkpoint restoration.**
> The notebook defaults (3 epochs / LR 2e-5 / batch 16) **underfit badly**:
> training loss barely moved (1.09 → 1.04, vs. random ≈ 1.10) and validation
> accuracy stuck at 0.48 — the model just predicted the majority class. The cause
> was too few optimizer steps (~30) on a tiny 147-example train split. I (a) raised
> epochs to 12, (b) raised LR to 4e-5, and (c) halved the batch size to 8 to roughly
> double gradient updates per epoch (~228 steps total). That let it learn — but it
> then **overfit after ~epoch 5** (train loss → 0.006, val loss climbing). Rather
> than hand-pick an epoch count on a noisy 31-example val set, I set
> `load_best_model_at_end=True` so the Trainer restores the best checkpoint
> (epoch 5, val acc 0.677) automatically. The real decision was **"train long, then
> let best-checkpoint selection handle the overfitting"** instead of guessing a
> fixed epoch number.

---

## 5. Baseline (Zero-Shot Groq)

- **Model:** `llama-3.3-70b-versatile` via Groq, **no task-specific training**.
- **How collected:** every test-set comment was sent to Groq with a prompt
  containing the three label definitions, instructed to output **only** the label
  name; the notebook parses the response and flags unparseable outputs.
- **Prompt used:** see [`groq_prompt.txt`](groq_prompt.txt) (paste into Section 5
  of the notebook).

---

## 6. Evaluation Report

Test set: 32 examples (analysis 7, hot_take 10, reaction 15). Groq baseline had
**0% unparseable** responses (32/32 parsed).

### 6.1 Overall accuracy
| Model | Accuracy |
|---|---|
| Majority-class floor (always `reaction`) | ~0.47 |
| Groq zero-shot baseline | **0.656** |
| **Fine-tuned DistilBERT** | **0.625** |

**Headline:** the two models are **tied on accuracy within noise** — 20/32 vs.
21/32 is a one-example difference at n=32 — but the fine-tuned model has a
**better macro-F1 (0.58 vs. 0.54)** and **nearly double the `analysis` F1
(0.44 vs. 0.25)**. The baseline's slightly higher raw accuracy comes from it
defaulting uncertain cases to `reaction`, which happens to be the majority class
in a reaction-heavy test set. See the divergence note in §8.

### 6.2 Per-class metrics (fine-tuned model)
| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 1.00 | 0.29 | 0.44 | 7 |
| hot_take | 0.50 | 0.80 | 0.62 | 10 |
| reaction | 0.71 | 0.67 | 0.69 | 15 |
| **macro avg** | 0.74 | 0.58 | **0.58** | 32 |

**vs. baseline:** `analysis` F1 improved 0.25 → 0.44 (recall 0.14 → 0.29) and
`hot_take` recall jumped 0.50 → 0.80 — but `hot_take` precision fell 0.83 → 0.50,
i.e. the model swung from hiding in `reaction` to **over-predicting `hot_take`**.

### 6.3 Per-class metrics (Groq baseline)
| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 1.00 | 0.14 | 0.25 | 7 |
| hot_take | 0.83 | 0.50 | 0.62 | 10 |
| reaction | 0.60 | 1.00 | 0.75 | 15 |
| **macro avg** | 0.81 | 0.55 | **0.54** | 32 |

**Baseline reading:** the zero-shot model collapses the hard distinctions into
`reaction`. `analysis` recall is just 0.14 (caught 1 of 7) — it almost never
commits to the minority class — while `reaction` recall is 1.00 with precision
0.60, i.e. it dumps uncertain cases into the broad noise class. **Hypothesis going
into fine-tuning:** the `analysis`↔`hot_take`/`reaction` boundary is the weak
spot, and fine-tuning should especially lift `analysis` recall.

### 6.4 Confusion matrix (fine-tuned model)
Rows = true label, columns = predicted. (Also committed as `confusion_matrix.png`.)

| true ↓ / pred → | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | 2 | 3 | 2 |
| **hot_take** | 0 | 8 | 2 |
| **reaction** | 0 | 5 | 10 |

**What it shows:**
- The `analysis` **column** has only 2 predictions total (both correct → precision
  1.00, recall 2/7). The model almost never commits to `analysis` — it's nearly a
  vestigial class.
- The `hot_take` **column** got 16 predictions but only 8 are correct (3 leaked in
  from `analysis`, 5 from `reaction`) → precision 0.50. This is the
  over-prediction.
- Nothing true `hot_take` or `reaction` was *ever* predicted `analysis` (0, 0):
  the model treats `analysis` as a last resort, not a live option.

### 6.5 Three wrong predictions, analyzed
Chosen to illustrate the three distinct failure modes (12/32 errors total).

**Error 1 — confident length/register failure (`hot_take` → `reaction`, conf 0.93)**
> *"Messi is the best to ever do it. Just stupid. Also, love Scaloni just throwing
> his hands up in the air."*
> **True:** `hot_take`  **Predicted:** `reaction` (0.93)

A textbook GOAT claim — "best to ever do it" — is exactly `hot_take`. The model
got it *confidently* wrong because the comment is **short and ends on a reactive
beat** ("love Scaloni throwing his hands up"). The decision was driven by surface
register (short + casual + emotional tail), not by the claim. This is a **model/data
problem, not a labeling problem** — the label is unambiguous; the model simply
learned "short + casual ⇒ reaction."

**Error 2 — reasoning hidden by evaluative language (`analysis` → `hot_take`, conf 0.70)**
> *"As an Italian I agree, that Brazil was an insanely good attacking team… If they
> settled for a draw they would have probably progressed, but they only played to
> win and that cost them."*
> **True:** `analysis`  **Predicted:** `hot_take` (0.70)

This is real tactical reasoning (a counterfactual about game state and approach),
so it's `analysis`. But it opens with evaluative words — *"insanely good,
beautiful to watch"* — and the model latched onto those opinion markers and called
it `hot_take`. The boundary is hard because **substance (argued) and surface
(opinion words) point in opposite directions.** Fix: more `analysis` training
examples that carry evaluative language, so the model stops treating opinion words
as a `hot_take` signal.

**Error 3 — sarcasm read literally (`reaction` → `hot_take`, conf 0.67)**
> *"Qatar has killed an astonishing amount of 0 homosexuals since its independence
> but okay keep spreading lies."*
> **True:** `reaction`  **Predicted:** `hot_take` (0.67)

This is a sarcastic jab ("astonishing amount of 0"), which I labeled `reaction`
(banter/insult, no genuine argued claim). The model can't detect sarcasm, read the
assertive surface ("keep spreading lies"), and called it `hot_take`. **Partly a
labeling-boundary issue** — a grader could argue this asserts a claim and *is* a
`hot_take` — so it's a case where annotation fuzziness and a known model weakness
(sarcasm) compound. Fix: an explicit sarcasm/irony rule in the annotation guide
and examples of it in training.

**Cross-cutting pattern:** see §7 — every error traces to the model learning
*register/surface cues* (length, casual tone, opinion words) instead of whether an
argument is genuinely *supported*.

### 6.6 Sample classifications
Five posts run through the fine-tuned model (label + confidence):

| Post (excerpt) | Predicted | Conf. | Correct? |
|---|---|---|---|
| "Modric was completely unmarked because the Argentina player who messed up the previous counter was sulking in the center circle instead of tracking back." | `analysis` | 0.72 | ✅ |
| "Sterling has scored 1/4 penalties for City; DCL is 3/3 for England and the U21s. Surprised he didn't come on to take one." | `analysis` | 0.82 | ✅ |
| "Messi is the best to ever do it. Just stupid." | `hot_take` | 0.67 | ✅ |
| "HOLY SHIT MESSI IS UNREAL." | `reaction` | 0.94 | ✅ |
| "German NT about to hire Tom Brady as their ball boy." | `reaction` | 0.97 | ✅ |

**Why a correct prediction is reasonable:** the Sterling comment is classified
`analysis` at 0.82 because it does exactly what the `analysis` definition asks —
it backs its claim ("he shouldn't be on penalties") with **specific, verifiable
evidence** (1/4 vs. 3/3 conversion rates) rather than just asserting it. The model
correctly reads the concrete-stats structure as a supported argument.

**The instructive contrast (surface-cue pattern, live):** the bare hot take
*"Messi is the best to ever do it. Just stupid."* is correctly called `hot_take`
(0.67). But the **actual test-set version** of this comment — identical except for
a trailing *"Also, love Scaloni just throwing his hands up in the air."* — was
misclassified `reaction` at **0.93** (Error 1, §6.5). Appending one short reactive
clause flipped the prediction, confirming that the model is keying on
**register/length cues, not the underlying claim** (§7).

---

## 7. Reflection: what the model learned vs. what I intended

**What I intended** each label to capture was a *structural* property of the
comment: `analysis` = "evidence is doing real work," `hot_take` = "a claim is
asserted but not supported," `reaction` = "no claim, just emotion or noise." The
distinguishing question was supposed to be *is there a supported argument?*

**What the model actually learned** was a *register classifier*, not an argument
classifier. Its decision boundary tracks surface style:
- **Length + casual/emotional tone ⇒ `reaction`.** Short judgments like "best to
  ever do it" (Error 1) get pulled into `reaction` regardless of the claim.
- **Opinion/superlative words ⇒ `hot_take`.** The presence of "best," "insanely
  good," or a strong assertion flips the prediction to `hot_take` even when the
  comment is either genuinely argued (Error 2, true `analysis`) or pure banter
  (Error 3, true `reaction`). This is why `hot_take` is massively over-predicted.
- **`analysis` ≈ formal, unemotional reasoning only.** The model treats `analysis`
  as a near-vestigial class (only 2 predictions in 32) and reserves it for
  comments that *look* like essays. Reasoning written in a casual or excited voice
  is invisible to it.

**The gap:** I wanted the model to learn *whether evidence supports a claim*; it
learned *what a supported claim tends to sound like* — and those two things only
correlate when tone matches substance. The model overfit to stylistic proxies
(the 210-example dataset is small enough that surface cues are the easiest signal
to latch onto) and missed the underlying construct. The honest conclusion is that
"discourse quality" as I defined it is a **semantic/structural** judgment that
needs either far more data or a richer model to separate from mere **style**.

---

## 8. Spec Reflection

**One way the spec helped.** Writing the `analysis`-vs-`hot_take` *decision rule*
in `planning.md` **before** annotating ("label `analysis` only if specific
evidence would still support the claim with the opinion framing removed") kept my
labeling consistent across 210 comments and gave me a principled way to resolve
the borderline cases (documented in the dataset `notes`). Without that rule
written down first, the minority `analysis` class would have been even noisier.

**One way the implementation diverged.** My `planning.md` *Definition of Success*
said the fine-tuned model should **beat the Groq baseline on accuracy** and reach
macro-F1 ≥ 0.70. It didn't: accuracy tied within noise (0.625 vs. 0.656) and
macro-F1 reached only 0.58. I diverged from that target because the real
bottleneck turned out to be **dataset size** — 147 training examples is too few
for DistilBERT to decisively out-learn a 70B zero-shot model, and the model
collapsed onto surface-style cues (§7). Rather than chase the threshold by
over-tuning a tiny dataset, I kept the honest result and used the gap as the
central finding. (A second small divergence: the spec's example `reaction` =
"emotional response," but real r/soccer data forced me to widen it to include
banter/jokes, or ~half the comments would have had no valid label.)

---

## 9. AI Usage

> At least 2 specific instances. Disclose annotation assistance.

1. **Annotation pre-labeling (disclosed).** I directed Claude to pre-label 210
   filtered r/soccer comments against my three definitions. It produced a labeled
   CSV with a `pre_labeled=claude` flag and `notes` on borderline calls. I then
   human-reviewed the labels — focusing on the flagged borderline rows and the
   `analysis`↔`hot_take` boundary — confirming those and marking them
   `pre_labeled=human` in the dataset (the remaining rows stay flagged `claude` for
   honest disclosure of their origin).
2. **Failure-pattern analysis (verified).** I pasted the 12 misclassified test
   examples into Claude and asked it to find systematic patterns. It proposed the
   "model learned register/surface cues, not argument structure" pattern; I
   verified it by re-reading all 12 errors against the confusion matrix (the
   `analysis`-as-vestigial-class and `hot_take` over-prediction both hold up) and
   kept it. I **discarded/qualified** one claim — that all 12 were clean model
   errors — after noticing several (e.g. the sarcastic Qatar comment) sit on
   genuinely borderline labels, which I flagged in §6.5.
3. **Label stress-testing.** I asked Claude to generate boundary comments between
   `analysis` and `hot_take`; cases it produced that I couldn't cleanly classify
   led me to tighten the decision rule in `planning.md` §3 before annotating.

---

## 10. Stretch Features (Extra Credit)

Three of the four stretch features were completed (planning.md §8 updated before
starting). The fourth (inter-annotator reliability) was skipped — it requires a
second independent human annotator.

### 10.1 Error-pattern analysis ✅
Beyond the individual wrong predictions (§6.5), the errors share **one systematic
pattern: the model learned register/surface cues, not argument substance.** It
keys on length, casual/emotional tone, and opinion words rather than whether a
claim is supported (full diagnosis in §7). The cleanest evidence is the
**controlled before/after** in §6.6: the identical hot-take opening is classified
`hot_take` (0.67) on its own, but flips to `reaction` (0.93) once a short reactive
clause is appended — proof the decision is driven by surface register. This was
surfaced with an LLM and verified by hand against the confusion matrix and all 12
errors.

### 10.2 Confidence calibration ✅
**Question:** are the model's softmax confidences meaningful — does a high-confidence
prediction get it right more often than a low-confidence one?

**Method:** took the max softmax probability as the confidence for each of the 32
test predictions, recorded whether each was correct, and binned by confidence.

**Confidence-bin accuracy:**

| Confidence bin | n | Accuracy | Mean conf | Gap (acc − conf) |
|---|---|---|---|---|
| 0.00–0.60 | 6 | 0.50 | 0.50 | 0.00 |
| 0.60–0.70 | 4 | 0.75 | 0.64 | +0.11 |
| 0.70–0.80 | 6 | 0.17 | 0.77 | −0.60 |
| 0.80–0.90 | 8 | 0.75 | 0.85 | −0.10 |
| 0.90–1.00 | 8 | 0.88 | 0.93 | −0.06 |

**High vs. low split:** predictions with confidence **≥ 0.80 are correct 81%** of
the time (13/16); predictions **< 0.80 are correct only 44%** (7/16).

**Findings:**
1. **Confidence is directionally useful.** A ≥0.80 prediction is roughly *twice*
   as likely to be right as a <0.80 one (81% vs. 44%), so the score is a usable
   triage signal — e.g. a deployment could auto-trust ≥0.90 predictions and route
   the rest for human review.
2. **But the model is over-confident and not well-calibrated.** Mean confidence
   (0.764) exceeds actual accuracy (0.625) by +0.14, and **Expected Calibration
   Error = 0.166** — the raw probability should *not* be read as a true
   probability of correctness.
3. **There is a confidently-wrong pocket.** Three predictions at ≥0.85 were wrong,
   including the **0.931** case (Error 1, §6.5) — the surface-cue failure mode
   produces errors the model is *sure* about, which is the dangerous kind.

**Caveat:** n=32 with 4–8 examples per bin, so bin-level numbers are noisy (the
0.70–0.80 dip rests on 6 examples). The high-vs-low split (16 vs. 16) is the more
robust takeaway. Confidence is informative but imperfect; don't treat it as
probability.

### 10.3 Deployed interface ✅
[`app.py`](app.py) is a small **Gradio** app: paste a comment → get the predicted
label and confidence bars for all three classes.

**Run it (local):**
```bash
# 1. In Colab, download the trained model dir:
#      !zip -r takemeter-model.zip takemeter-model   (then unzip next to app.py)
pip install gradio transformers torch
python app.py          # opens http://127.0.0.1:7860
```
**Run it (Colab):** paste the `classify()` + `gr.Interface(...).launch()` block
from `app.py` into a cell (the trained `model`/`tokenizer` are already in memory).
See the header of `app.py` for both paths. This interface is also what the demo
video uses to classify live posts.

---

## 11. How to Reproduce

1. Open the TakeMeter starter notebook in Colab → **Save a copy in Drive**.
2. **Runtime → Change runtime type → T4 GPU.**
3. Add `GROQ_API_KEY` via Colab Secrets (🔑).
4. **Section 1:** set the label map (`analysis`, `hot_take`, `reaction`) and upload
   [`data/labels.csv`](data/labels.csv).
5. **Section 2:** split (70/15/15) + tokenize.
6. **Section 5:** paste the prompt from [`groq_prompt.txt`](groq_prompt.txt) → run
   the zero-shot baseline.
7. **Sections 3–4:** fine-tune DistilBERT, evaluate, export `confusion_matrix.png`.
8. **Section 6:** comparison + `evaluation_results.json`.
9. Download `evaluation_results.json` + `confusion_matrix.png` and commit them
   (already done — see the filled-in report in §6).

## Repository contents
- [`planning.md`](planning.md) — design spec, edge-case rules, AI-tool plan.
- [`data/labels.csv`](data/labels.csv) — 210 labeled examples.
- `groq_prompt.txt` — zero-shot baseline prompt.
- [`app.py`](app.py) — Gradio interface (stretch feature §10.3).
- [`takemeter.ipynb`](takemeter.ipynb) — the Colab notebook used for training,
  baseline, and evaluation (with the modified hyperparameters and Groq prompt).
- `evaluation_results.json`, `confusion_matrix.png` — exported Colab outputs.
- `evaluation_results.json`, `confusion_matrix.png` — added after the Colab run.
