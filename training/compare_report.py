"""Compare the models trained by compare_finetune.py and pick the best one.

Run:  python compare_report.py <folder with results_*.json>

Writes COMPARISON.md next to the results and prints it. The winner is the model with the highest
overall score: the mean of intent macro-F1 (test, test_noisy) and NER F1 (test, test_noisy), the
quality AURA needs on clean and on real WhatsApp-style messages. Speed and size are reported beside
it, because AURA runs on a CPU server.
"""
import json
import sys
from pathlib import Path

ORDER = ["xlmr", "llama", "qwen"]


def overall(r):
    i, n = r["intent"], r["ner"]
    return (i["test"]["macro_f1"] + i["test_noisy"]["macro_f1"] + n["test"]["f1"] + n["test_noisy"]["f1"]) / 4


def pct(x):
    return f"{100 * x:.1f}" if isinstance(x, (int, float)) else "–"


def main(folder: str):
    folder = Path(folder)
    results = {}
    for path in sorted(folder.glob("results_*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        results[r["model"]] = r
    if not results:
        raise SystemExit(f"No results_*.json in {folder}")
    models = sorted(results, key=lambda k: ORDER.index(k) if k in ORDER else 99)
    rs = [results[k] for k in models]
    best = max(rs, key=overall)
    smoke = any(r.get("smoke_test") for r in rs)

    lines = ["# Model comparison: XLM-RoBERTa vs Llama vs Qwen on AURA's data", ""]
    if smoke:
        lines += ["> **Smoke test only** (tiny random models): these numbers check the pipeline and mean nothing.", ""]
    lines += [f"Hardware: {rs[0]['device']}. Same data, splits, seed ({rs[0]['seed']}), max length "
              f"({rs[0]['max_len']}) and metrics for every model. Scores in %.", ""]

    head = "| | " + " | ".join(r["label"] for r in rs) + " |"
    sep = "|---|" + "---|" * len(rs)

    def row(name, values, bold_best=True):
        nums = [v for v in values if isinstance(v, (int, float))]
        top = max(nums) if nums and bold_best else None
        cells = [f"**{pct(v)}**" if top is not None and v == top else pct(v) for v in values]
        return f"| {name} | " + " | ".join(cells) + " |"

    lines += ["## Overall", "", head, sep,
              row("Overall score (mean of the 4 main scores)", [overall(r) for r in rs]), "",
              f"**Best: {best['label']}** ({pct(overall(best))}%).", ""]

    lines += ["## Intent classification (what the customer wants, 7 intents)", "", head, sep,
              row("Test accuracy (136 messages)", [r["intent"]["test"]["accuracy"] for r in rs]),
              row("Test macro-F1", [r["intent"]["test"]["macro_f1"] for r in rs]),
              row("Noisy test macro-F1 (WhatsApp spelling, 124)", [r["intent"]["test_noisy"]["macro_f1"] for r in rs]),
              row("Short messages accuracy (37)", [r["intent"]["test_short"]["accuracy"] for r in rs]),
              row("Out-of-scope accuracy (23, should be 'other')", [r["intent"]["test_other"]["accuracy"] for r in rs]),
              ""]
    intents = sorted(rs[0]["intent"]["test"].get("per_intent_f1", {}))
    if intents:
        lines += ["Per-intent F1 on the test set:", "", head, sep]
        lines += [row(i, [r["intent"]["test"]["per_intent_f1"].get(i) for r in rs]) for i in intents]
        lines += [""]

    lines += ["## Entity extraction (service, date, time, name)", "", head, sep,
              row("Test F1 (136 messages)", [r["ner"]["test"]["f1"] for r in rs]),
              row("Test precision", [r["ner"]["test"]["precision"] for r in rs]),
              row("Test recall", [r["ner"]["test"]["recall"] for r in rs]),
              row("Noisy test F1 (105)", [r["ner"]["test_noisy"]["f1"] for r in rs])]
    types = sorted({t for r in rs for t in r["ner"]["test"].get("per_type", {})})
    lines += [row(f"{t} F1 (test)", [r["ner"]["test"]["per_type"].get(t, {}).get("f1") for r in rs]) for t in types]
    lines += [""]

    def plain(name, values):
        return f"| {name} | " + " | ".join(values) + " |"

    lines += ["## Size, training and speed", "", head, sep,
              plain("Parameters", [f"{r['intent']['params_total'] / 1e6:,.0f}M" for r in rs]),
              plain("Trained parameters", [f"{r['intent']['params_trained'] / 1e6:,.1f}M" for r in rs]),
              plain("Method", [r["method"].split(" (")[0] for r in rs]),
              plain("Training time, intent + NER", [f"{r['intent']['train_minutes'] + r['ner']['train_minutes']:.0f} min"
                                                    for r in rs]),
              plain("Speed per message, GPU", [f"{r['intent']['latency'].get('gpu_ms', '–')} ms" for r in rs]),
              plain("Speed per message, CPU (like AURA's server)", [f"{r['intent']['latency']['cpu_ms']} ms" for r in rs]),
              ""]
    notes = [f"- {r['label']}: {n}" for r in rs for n in r.get("notes", [])]
    if notes:
        lines += ["## Notes", ""] + notes + [""]
    lines += ["## How the models were trained", "",
              "- XLM-RoBERTa: full fine-tuning, learning rate 3e-5, as AURA's deployed models.",
              "- Llama and Qwen: LoRA (rank 16) on all attention and MLP layers plus a fully trained "
              "classification head, learning rate 2e-4: the standard way to fine-tune a 1-1.5B LLM on one GPU.",
              "- Up to 8 epochs (intent) and 10 (NER), batch 16, 10% warm-up, early stopping on the validation "
              "set (the best epoch is kept). Entity F1 counts an entity as correct only if its type and its "
              "exact words match.", ""]
    text = "\n".join(lines)
    (folder / "COMPARISON.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
