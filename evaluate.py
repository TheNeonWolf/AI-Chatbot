"""Evaluate the chatbot on held-out phrasings.

Usage:
  python evaluate.py                      # evaluate the saved chatbot_model.pth
  python evaluate.py --compare            # retrain in memory with different
                                          # preprocessing settings and compare
  python evaluate.py --compare --seeds 3  # average over 3 random seeds

The evaluation set (evaluation/eval_set.json) contains paraphrases that are
NOT in intents.json, plus unrelated questions that should be rejected.
Nothing here modifies chatbot_model.pth.
"""

import argparse
import contextlib
import csv
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

from api.service import ensure_nltk_resources
from main import ChatbotAssistant

ROOT = Path(__file__).resolve().parent
EVAL_PATH = ROOT / "evaluation" / "eval_set.json"
INTENTS_PATH = ROOT / "intents.json"
MODEL_PATH = ROOT / "chatbot_model.pth"
CONFUSION_CSV = ROOT / "evaluation" / "confusion_matrix.csv"

FALLBACK = "<fallback>"
OUT_OF_DOMAIN = "<out_of_domain>"


def load_eval_set(path=EVAL_PATH):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def check_no_leakage(eval_set, intents_path=INTENTS_PATH):
    """Eval phrasings must not be copies of training patterns."""
    with open(intents_path, "r", encoding="utf-8") as file:
        intents = json.load(file)["intents"]
    training = {
        p.strip().lower() for item in intents for p in item["patterns"]
    }
    leaked = [
        text
        for texts in eval_set["in_domain"].values()
        for text in texts
        if text.strip().lower() in training
    ]
    return leaked


def quiet_train(intents_path, remove_punctuation, remove_stop_words, seed,
                epochs=200, batch_size=8, lr=0.001):
    """Train a model in memory (nothing is saved)."""
    torch.manual_seed(seed)
    bot = ChatbotAssistant(
        str(intents_path),
        remove_punctuation=remove_punctuation,
        remove_stop_words=remove_stop_words,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        bot.parse_intents()
        bot.prepare_data()
        bot.train_model(batch_size=batch_size, lr=lr, epochs=epochs)
    return bot


def evaluate(bot, eval_set):
    in_domain = eval_set["in_domain"]
    tags = list(bot.intents)

    unknown_tags = [t for t in in_domain if t not in tags]
    if unknown_tags:
        raise ValueError(
            f"Eval set has intents the model doesn't know: {unknown_tags}. "
            "Retrain with `python train.py`."
        )

    matrix = defaultdict(Counter)  # matrix[true][pred]
    per_intent = defaultdict(lambda: [0, 0])  # tag -> [correct, total]
    errors = []
    top1_correct = 0  # ignoring the confidence threshold
    total = 0
    confidences_correct, confidences_wrong = [], []

    for true_tag, texts in in_domain.items():
        for text in texts:
            result = bot.predict(text)
            pred = result["predicted_intent"] if result["recognized"] else FALLBACK
            matrix[true_tag][pred] += 1
            total += 1
            per_intent[true_tag][1] += 1
            if result["predicted_intent"] == true_tag:
                top1_correct += 1
            if pred == true_tag:
                per_intent[true_tag][0] += 1
                confidences_correct.append(result["confidence"])
            else:
                errors.append((true_tag, pred, result["confidence"], text))
                if result["confidence"] is not None:
                    confidences_wrong.append(result["confidence"])

    correct = sum(c for c, _ in per_intent.values())

    # Out-of-domain: the correct behaviour is the fallback.
    ood_rows = []
    for text in eval_set["out_of_domain"]:
        result = bot.predict(text)
        rejected = not result["recognized"]
        pred = FALLBACK if rejected else result["predicted_intent"]
        matrix[OUT_OF_DOMAIN][pred] += 1
        ood_rows.append((text, rejected, result["predicted_intent"], result["confidence"]))
    ood_rejected = sum(1 for _, r, _, _ in ood_rows if r)

    # Fallback mechanism checks.
    fallback_checks = {
        "empty string": bot.predict("")["recognized"] is False,
        "whitespace only": bot.predict("   ")["recognized"] is False,
        "unknown words only": bot.predict("zxqv blorptastic")["recognized"] is False,
        "punctuation only": bot.predict("???")["recognized"] is False,
        "fallback text used": bot.predict("zxqv blorptastic")["response"]
        == bot.fallback_response,
    }

    # Threshold sweep: how many in-domain are kept vs OOD rejected.
    sweep = []
    in_conf = []
    for true_tag, texts in in_domain.items():
        for text in texts:
            r = bot.predict(text)
            in_conf.append((r["confidence"] or 0.0, r["predicted_intent"] == true_tag))
    ood_conf = [(c or 0.0) for _, _, _, c in ood_rows]
    for threshold in (0.5, 0.65, 0.8, 0.9, 0.95, 0.99):
        accepted_correct = sum(1 for c, ok in in_conf if c >= threshold and ok)
        rejected_ood = sum(1 for c in ood_conf if c < threshold)
        sweep.append((threshold, accepted_correct / len(in_conf), rejected_ood / len(ood_conf)))

    return {
        "tags": tags,
        "matrix": matrix,
        "accuracy": correct / total,
        "top1_accuracy": top1_correct / total,
        "total": total,
        "per_intent": per_intent,
        "errors": errors,
        "ood_rejection_rate": ood_rejected / len(ood_rows),
        "ood_rows": ood_rows,
        "fallback_checks": fallback_checks,
        "sweep": sweep,
        "mean_conf_correct": sum(confidences_correct) / max(1, len(confidences_correct)),
        "mean_conf_wrong": sum(confidences_wrong) / max(1, len(confidences_wrong)),
    }


def write_confusion_csv(report, path=CONFUSION_CSV):
    rows = report["tags"] + [OUT_OF_DOMAIN]
    cols = report["tags"] + [FALLBACK]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true \\ predicted"] + cols)
        for row in rows:
            writer.writerow([row] + [report["matrix"][row][c] for c in cols])


def confused_pairs(report):
    pairs = Counter()
    for true_tag, counter in report["matrix"].items():
        for pred, count in counter.items():
            if pred != true_tag and not (true_tag == OUT_OF_DOMAIN and pred == FALLBACK):
                pairs[(true_tag, pred)] += count
    return pairs.most_common()


def print_report(report, verbose=True):
    print(f"\nIn-domain accuracy (correct intent, accepted): "
          f"{report['accuracy']:.1%}  ({round(report['accuracy'] * report['total'])}/{report['total']})")
    print(f"In-domain top-1 accuracy (ignoring threshold):  {report['top1_accuracy']:.1%}")
    print(f"Out-of-domain correctly rejected:               {report['ood_rejection_rate']:.1%}")
    print(f"Mean confidence when correct / wrong:           "
          f"{report['mean_conf_correct']:.3f} / {report['mean_conf_wrong']:.3f}")

    print("\nFallback mechanism checks:")
    for name, ok in report["fallback_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    if not verbose:
        return

    print("\nPer-intent accuracy (weakest first):")
    ranked = sorted(report["per_intent"].items(), key=lambda kv: kv[1][0] / kv[1][1])
    for tag, (ok, n) in ranked[:12]:
        print(f"  {tag:32s} {ok}/{n}")

    pairs = confused_pairs(report)
    print("\nMost confused (true -> predicted):")
    for (true_tag, pred), count in pairs[:12]:
        print(f"  {count}x  {true_tag}  ->  {pred}")

    print("\nMisclassified in-domain examples:")
    for true_tag, pred, conf, text in report["errors"][:25]:
        conf_text = "n/a" if conf is None else f"{conf:.2f}"
        print(f"  [{true_tag} -> {pred} @ {conf_text}] {text}")

    print("\nOut-of-domain questions that were wrongly accepted:")
    wrong = [r for r in report["ood_rows"] if not r[1]]
    for text, _, intent, conf in wrong:
        print(f"  [{intent} @ {conf:.2f}] {text}")
    if not wrong:
        print("  none")

    print("\nThreshold sweep (share of in-domain kept+correct / OOD rejected):")
    for threshold, kept, rejected in report["sweep"]:
        print(f"  threshold {threshold:.2f}: kept-correct {kept:.1%}, OOD rejected {rejected:.1%}")


def compare(eval_set, seeds):
    configs = [
        ("baseline (no cleanup)", False, False),
        ("remove punctuation", True, False),
        ("remove punctuation + stop words", True, True),
    ]
    print(f"Retraining in memory for each setting ({seeds} seed(s) each)...")
    summary = []
    for name, punct, stop in configs:
        accs, top1s, oods = [], [], []
        for seed in range(seeds):
            bot = quiet_train(INTENTS_PATH, punct, stop, seed)
            rep = evaluate(bot, eval_set)
            accs.append(rep["accuracy"])
            top1s.append(rep["top1_accuracy"])
            oods.append(rep["ood_rejection_rate"])
        summary.append((name, sum(accs) / seeds, sum(top1s) / seeds, sum(oods) / seeds))
        print(f"  done: {name}")

    print(f"\n{'setting':36s} {'accuracy':>9s} {'top-1':>8s} {'OOD rejected':>13s}")
    for name, acc, top1, ood in summary:
        print(f"{name:36s} {acc:9.1%} {top1:8.1%} {ood:13.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--min-accuracy", type=float, default=None,
                        help="Exit with an error if accuracy is below this.")
    args = parser.parse_args()

    ensure_nltk_resources()
    eval_set = load_eval_set()

    leaked = check_no_leakage(eval_set)
    if leaked:
        print("ERROR: evaluation phrases also appear in intents.json:", leaked)
        sys.exit(2)

    n_in = sum(len(v) for v in eval_set["in_domain"].values())
    print(f"Evaluation set: {n_in} held-out in-domain phrasings "
          f"({len(eval_set['in_domain'])} intents), "
          f"{len(eval_set['out_of_domain'])} out-of-domain questions.")

    if args.compare:
        compare(eval_set, args.seeds)
        return

    bot = ChatbotAssistant(str(INTENTS_PATH))
    bot.load_model(args.model)
    report = evaluate(bot, eval_set)
    print_report(report)
    write_confusion_csv(report)
    print(f"\nFull confusion matrix written to {CONFUSION_CSV}")

    if args.min_accuracy is not None and report["accuracy"] < args.min_accuracy:
        print(f"FAILED: accuracy below {args.min_accuracy:.0%}")
        sys.exit(1)


if __name__ == "__main__":
    main()
