"""TakeMeter — minimal Gradio interface for the fine-tuned classifier.

Paste a World Cup football comment and get the predicted discourse-quality label
(analysis / hot_take / reaction) with confidence bars for all three classes.

USAGE
-----
Option A — local (after downloading the trained model folder from Colab):
    1. In Colab, zip and download the saved model dir:
           !zip -r takemeter-model.zip takemeter-model
       then unzip it next to this file so ./takemeter-model exists.
    2. pip install gradio transformers torch
    3. python app.py
       (opens at http://127.0.0.1:7860)

Option B — inside Colab (model already in memory):
    Paste the classify() function and the gr.Interface(...).launch() block into a
    new cell. Set MODEL_DIR = "takemeter-model" (the dir Section 3 saved to), or
    skip loading and reuse the in-memory `model`/`tokenizer`.
"""

import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "takemeter-model"  # path to the fine-tuned model saved by the notebook
ID2LABEL = {0: "analysis", 1: "hot_take", 2: "reaction"}

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()


def classify(text: str):
    """Return {label: probability} for the three classes."""
    if not text or not text.strip():
        return {}
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    return {ID2LABEL[i]: float(probs[i]) for i in range(len(ID2LABEL))}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=4, placeholder="Paste a World Cup comment…", label="Comment"),
    outputs=gr.Label(num_top_classes=3, label="Predicted discourse quality"),
    title="TakeMeter ⚽ — Discourse Quality Classifier",
    description=(
        "Fine-tuned DistilBERT on r/soccer World Cup comments. "
        "Labels: analysis (evidence-driven), hot_take (asserted opinion), "
        "reaction (emotion / banter)."
    ),
    examples=[
        ["Sterling has scored 1/4 penalties for City; DCL is 3/3 for England and "
         "the U21s. Surprised he didn't come on to take one."],
        ["Messi is the best to ever do it. Just stupid."],
        ["HOLY SHIT MESSI IS UNREAL."],
        ["Modric was completely unmarked because the Argentina player who messed up "
         "the previous counter was sulking in the center circle instead of tracking back."],
    ],
)

if __name__ == "__main__":
    demo.launch()
