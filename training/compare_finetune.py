"""Fine-tune and compare models on AURA's datasets: intent classification + entity extraction (NER).

Same data, splits, seed, max length and metrics for every model, so the scores are directly comparable:
  xlmr   XLM-RoBERTa base (278M)  - full fine-tuning, as AURA's deployed models were trained
  llama  Llama 3.2 1B             - LoRA fine-tuning (r=16) of a classification head on the LLM
  qwen   Qwen 2.5 1.5B            - LoRA fine-tuning (r=16), same settings as Llama

Metrics (same definitions as training/evaluate_model.py and evaluate_ner.py):
  intent  accuracy and macro-F1 on test / test_noisy / test_short; accuracy on test_other (out of scope)
  NER     entity-level precision / recall / F1 (type and exact words must match, seqeval's default rule)
  speed   milliseconds per message (GPU, and CPU like AURA's server), parameter count

Each model's results are written to <out>/results_<model>.json as soon as it finishes; a model that
already has a results file is skipped, so a Colab disconnect only loses the model being trained.

Run on a GPU (Google Colab T4):  python compare_finetune.py --models xlmr llama qwen --data . --out results
Pipeline check on any CPU:       python compare_finetune.py --models xlmr llama qwen --data . --out smoke --smoke
  (--smoke builds tiny random models from each model's real config and tokenizer: it checks the code,
   tokenizers and heads in minutes, its scores mean nothing)
"""
import argparse
import gc
import json
import math
import platform
import shutil
import time
from collections import Counter
from pathlib import Path

import torch
import transformers
from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoModelForTokenClassification,
                          AutoTokenizer, DataCollatorForTokenClassification, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)

SEED, MAX_LEN = 42, 96
CKPT = Path("checkpoints")     # set from --ckpt
MODELS = {
    "xlmr": {"hf": "xlm-roberta-base", "label": "XLM-RoBERTa base", "lora": False, "lr": 3e-5},
    "llama": {"hf": "meta-llama/Llama-3.2-1B", "mirror": "unsloth/Llama-3.2-1B", "label": "Llama 3.2 1B",
              "lora": True, "lr": 2e-4},
    "qwen": {"hf": "Qwen/Qwen2.5-1.5B", "label": "Qwen 2.5 1.5B", "lora": True, "lr": 2e-4},
}
EPOCHS = {"intent": 8, "ner": 10}          # as XLM-R was trained; early stopping keeps the best epoch on val
BATCH = 16
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
INTENT_TESTS = ["test", "test_noisy", "test_short", "test_other"]
NER_TESTS = ["test", "test_noisy"]


# ----------------------------------------------------------------- metrics (same as training/evaluate_*.py)

def accuracy(y_true, y_pred):
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def macro_f1(y_true, y_pred, per_class=False):
    """Macro-F1 over the classes present in y_true."""
    scores = {}
    for c in sorted(set(y_true)):
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores[c] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    mean = sum(scores.values()) / len(scores)
    return (mean, scores) if per_class else mean


def spans(tags):
    """BIO tags -> set of (type, start, end). A stray I- tag starts a new entity (seqeval default)."""
    found, kind, start = set(), None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        prefix, _, label = tag.partition("-")
        if kind and (prefix != "I" or label != kind):
            found.add((kind, start, i))
            kind = None
        if prefix == "B" or (prefix == "I" and kind is None):
            kind, start = label, i
    return found


def entity_scores(true_rows, pred_rows):
    tp, fp, fn = Counter(), Counter(), Counter()
    for t, p in zip(true_rows, pred_rows):
        ts, ps = spans(t), spans(p)
        for k, *_ in ts & ps:
            tp[k] += 1
        for k, *_ in ps - ts:
            fp[k] += 1
        for k, *_ in ts - ps:
            fn[k] += 1

    def prf(a, b, c):
        p = a / (a + b) if a + b else 0.0
        r = a / (a + c) if a + c else 0.0
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}

    result = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    result["per_type"] = {k: {**prf(tp[k], fp[k], fn[k]), "entities": tp[k] + fn[k]}
                          for k in sorted(set(tp) | set(fn) | set(fp))}
    return result


# ----------------------------------------------------------------- models

def resolve(spec: dict, notes: list) -> str:
    """The model id to use: the official one, or its mirror when the official one is gated for this account."""
    try:
        AutoConfig.from_pretrained(spec["hf"])
        return spec["hf"]
    except Exception as e:                       # gated (no Meta approval / no token), or offline
        if not spec.get("mirror"):
            raise
        notes.append(f"{spec['hf']} not accessible ({type(e).__name__}); used the identical mirror {spec['mirror']}")
        print("NOTE:", notes[-1])
        return spec["mirror"]


def tokenizer_for(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:                    # Llama has no pad token: use end-of-text
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def shrink(cfg):
    """--smoke: the same architecture and vocabulary, but tiny (2 layers, width 64)."""
    for name, value in (("num_hidden_layers", 2), ("hidden_size", 64), ("intermediate_size", 128),
                        ("num_attention_heads", 4), ("num_key_value_heads", 2), ("head_dim", 16)):
        if hasattr(cfg, name):
            setattr(cfg, name, value)
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:2]
    return cfg


def load_model(cls, model_id, tok, labels, smoke):
    id2label = {i: l for i, l in enumerate(labels)}
    kwargs = dict(num_labels=len(labels), id2label=id2label, label2id={l: i for i, l in id2label.items()})
    if smoke:
        cfg = shrink(AutoConfig.from_pretrained(model_id, **kwargs))
        model = cls.from_config(cfg)
    else:
        try:
            model = cls.from_pretrained(model_id, dtype=torch.float32, **kwargs)
        except TypeError:                        # older transformers
            model = cls.from_pretrained(model_id, torch_dtype=torch.float32, **kwargs)
    model.config.pad_token_id = tok.pad_token_id
    return model


def add_lora(model, task_type):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(task_type=task_type, r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS,
                     modules_to_save=["score"])
    return get_peft_model(model, cfg)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trained


# ----------------------------------------------------------------- data

def load_split(folder: Path, name: str):
    path = folder / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def encode_words(tok, words):
    """Tokenize the words as one sentence and map every token to its word via character offsets.
    Works the same for every tokenizer (SentencePiece, byte-level BPE), unlike is_split_into_words.
    Returns the encoding and, per token, its word index or None (special tokens / spaces)."""
    text, char_word, pos = " ".join(words), [], 0
    for w, word in enumerate(words):
        char_word += [w] * len(word) + [-1]
    enc = tok(text, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
    word_ids = []
    for start, end in enc["offset_mapping"]:
        hit = next((char_word[c] for c in range(start, min(end, len(text))) if char_word[c] != -1), None)
        word_ids.append(hit)
    del enc["offset_mapping"]
    return enc, word_ids


def ner_items(tok, rows, label2id):
    items, covered, total = [], 0, 0
    for r in rows:
        enc, word_ids = encode_words(tok, r["tokens"])
        labels, seen = [], set()
        for w in word_ids:
            if w is None or w in seen:
                labels.append(-100)              # special tokens and later pieces of a word are ignored
            else:
                seen.add(w)
                labels.append(label2id[r["ner_tags"][w]])
        covered += len(seen)
        total += len(r["tokens"])
        items.append({**{k: v for k, v in enc.items()}, "labels": labels, "_word_ids": word_ids})
    return items, covered / max(total, 1)


# ----------------------------------------------------------------- training

def training_args(out_dir, task, epochs, lr, steps_per_epoch, smoke):
    metric = "macro_f1" if task == "intent" else "f1"
    return TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=BATCH, per_device_eval_batch_size=32,
        warmup_steps=int(0.1 * steps_per_epoch * epochs), weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model=metric, greater_is_better=True, fp16=torch.cuda.is_available() and not smoke,
        logging_strategy="epoch", report_to="none", seed=SEED, use_cpu=not torch.cuda.is_available(),
    )


def best_epoch(trainer):
    metric = trainer.args.metric_for_best_model
    evals = [(h.get("epoch"), h.get(f"eval_{metric}")) for h in trainer.state.log_history if f"eval_{metric}" in h]
    return max(evals, key=lambda e: e[1]) if evals else (None, None)


def release():
    """Give memory back after a model is done (a 1-1.5B model is 5-6 GB in RAM after the CPU speed test;
    Colab's free tier has ~12 GB, so it must be gone before the next model loads)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def logits_of(output):
    pred = output.predictions
    return pred[0] if isinstance(pred, tuple) else pred


def time_model(model, tok, texts, device):
    """Average milliseconds per message, one message at a time (like a WhatsApp reply)."""
    model = model.to(device).eval()
    with torch.no_grad():
        for t in texts[:3]:                      # warm-up
            model(**tok(t, return_tensors="pt").to(device))
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for t in texts:
            model(**tok(t, return_tensors="pt").to(device))
        if device == "cuda":
            torch.cuda.synchronize()
    return round((time.perf_counter() - start) * 1000 / len(texts), 1)


def run_intent(key, spec, model_id, data_dir, out, smoke, notes):
    folder = data_dir / "data_v2"
    data = {n: load_split(folder, n) for n in ["train", "val"] + INTENT_TESTS}
    if smoke:
        data = {n: rows[:24] for n, rows in data.items()}
    labels = sorted({r["intent"] for rows in data.values() for r in rows})    # (= train's 7 intents)
    label2id = {l: i for i, l in enumerate(labels)}
    tok = tokenizer_for(model_id)

    def items(rows):
        enc = tok([r["text"] for r in rows], truncation=True, max_length=MAX_LEN)
        return ListDataset([{**{k: enc[k][i] for k in enc}, "labels": label2id.get(r["intent"], -1)}
                            for i, r in enumerate(rows)])

    ds = {n: items(rows) for n, rows in data.items()}
    model = load_model(AutoModelForSequenceClassification, model_id, tok, labels, smoke)
    if spec["lora"]:
        model = add_lora(model, "SEQ_CLS")
    total, trained = count_params(model)

    def metrics(p):
        y_pred = logits_of(p).argmax(-1)
        return {"accuracy": accuracy(list(p.label_ids), list(y_pred)),
                "macro_f1": macro_f1(list(p.label_ids), list(y_pred))}

    epochs = 1 if smoke else EPOCHS["intent"]
    trainer = Trainer(model=model, args=training_args(CKPT / f"{key}_intent", "intent", epochs, spec["lr"],
                                                      math.ceil(len(ds["train"]) / BATCH), smoke),
                      train_dataset=ds["train"], eval_dataset=ds["val"],
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60

    result = {"train_minutes": round(minutes, 1), "params_total": total, "params_trained": trained,
              "best_epoch": best_epoch(trainer)[0], "val_macro_f1": best_epoch(trainer)[1]}
    for name in INTENT_TESTS:
        out_p = trainer.predict(ds[name])
        probs = torch.softmax(torch.tensor(logits_of(out_p)), -1)
        y_pred = [labels[i] for i in probs.argmax(-1).tolist()]
        y_true = [r["intent"] for r in data[name]]
        entry = {"n": len(y_true), "accuracy": accuracy(y_true, y_pred)}
        if name != "test_other":
            entry["macro_f1"], per = macro_f1(y_true, y_pred, per_class=True)
            if name == "test":
                entry["per_intent_f1"] = per
        else:
            entry["predicted"] = dict(Counter(y_pred).most_common())
        entry["errors"] = [{"text": r["text"], "true": t, "pred": p}
                           for r, t, p in zip(data[name], y_true, y_pred) if t != p][:25]
        result[name] = entry
        print(f"  intent {name:11} n={entry['n']:4} accuracy={entry['accuracy']:.3f}"
              + (f" macro-F1={entry['macro_f1']:.3f}" if "macro_f1" in entry else ""))

    model = trainer.model
    if spec["lora"] and not smoke:
        model.save_pretrained(out / f"{key}_intent_adapter")
        tok.save_pretrained(out / f"{key}_intent_adapter")
    if spec["lora"]:
        model = model.merge_and_unload()         # the model as it would be deployed
    texts = [r["text"] for r in data["test"]]
    speed = {}
    if torch.cuda.is_available():
        speed["gpu_ms"] = time_model(model, tok, texts[:50], "cuda")
    speed["cpu_ms"] = time_model(model, tok, texts[:5 if smoke else 20], "cpu")
    result["latency"] = speed
    print(f"  intent speed {speed}  params {total / 1e6:.0f}M (trained {trained / 1e6:.1f}M)")
    del trainer, model                           # released for real by release() after this returns
    return result


def run_ner(key, spec, model_id, data_dir, out, smoke, notes):
    folder = data_dir / "data_ner"
    data = {n: load_split(folder, n) for n in ["train", "val"] + NER_TESTS}
    if smoke:
        data = {n: rows[:24] for n, rows in data.items()}
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    label2id = {l: i for i, l in enumerate(labels)}
    tok = tokenizer_for(model_id)

    encoded, coverage = {}, {}
    for name, rows in data.items():
        encoded[name], coverage[name] = ner_items(tok, rows, label2id)
    print(f"  NER word coverage (words that got a token): " + ", ".join(f"{k} {v:.1%}" for k, v in coverage.items()))
    if coverage["train"] < 0.98:
        raise RuntimeError(f"Only {coverage['train']:.1%} of training words were aligned to tokens: tokenizer issue")
    ds = {n: ListDataset([{k: v for k, v in it.items() if k != "_word_ids"} for it in items])
          for n, items in encoded.items()}

    model = load_model(AutoModelForTokenClassification, model_id, tok, labels, smoke)
    if spec["lora"]:
        model = add_lora(model, "TOKEN_CLS")
    total, trained = count_params(model)

    def to_word_tags(pred_ids, items, rows):
        out_rows = []
        for ids, it, r in zip(pred_ids, items, rows):
            tags, seen = ["O"] * len(r["tokens"]), set()
            for pos, w in enumerate(it["_word_ids"]):
                if w is not None and w not in seen and pos < len(ids):
                    seen.add(w)
                    tags[w] = labels[int(ids[pos])]
            out_rows.append(tags)
        return out_rows

    def metrics(p):
        pred_ids = logits_of(p).argmax(-1)
        true_tags, pred_tags = [], []
        for ids, lab in zip(pred_ids, p.label_ids):
            t = [labels[int(l)] for l in lab if l != -100]
            q = [labels[int(i)] for i, l in zip(ids, lab) if l != -100]
            true_tags.append(t)
            pred_tags.append(q)
        s = entity_scores(true_tags, pred_tags)
        return {"precision": s["precision"], "recall": s["recall"], "f1": s["f1"]}

    epochs = 1 if smoke else EPOCHS["ner"]
    trainer = Trainer(model=model, args=training_args(CKPT / f"{key}_ner", "ner", epochs, spec["lr"],
                                                      math.ceil(len(ds["train"]) / BATCH), smoke),
                      train_dataset=ds["train"], eval_dataset=ds["val"],
                      data_collator=DataCollatorForTokenClassification(tok), compute_metrics=metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60

    result = {"train_minutes": round(minutes, 1), "params_total": total, "params_trained": trained,
              "best_epoch": best_epoch(trainer)[0], "val_f1": best_epoch(trainer)[1],
              "word_coverage": {k: round(v, 4) for k, v in coverage.items()}}
    for name in NER_TESTS:
        pred_ids = logits_of(trainer.predict(ds[name])).argmax(-1)
        pred_tags = to_word_tags(pred_ids, encoded[name], data[name])
        true_tags = [r["ner_tags"] for r in data[name]]
        entry = entity_scores(true_tags, pred_tags)
        entry["n"] = len(true_tags)
        entry["errors"] = [{"tokens": r["tokens"], "true": t, "pred": p}
                           for r, t, p in zip(data[name], true_tags, pred_tags) if t != p][:25]
        result[name] = entry
        print(f"  NER    {name:11} n={entry['n']:4} F1={entry['f1']:.3f} precision={entry['precision']:.3f} "
              f"recall={entry['recall']:.3f}")
    if spec["lora"] and not smoke:
        trainer.model.save_pretrained(out / f"{key}_ner_adapter")
        tok.save_pretrained(out / f"{key}_ner_adapter")
    del trainer, model                           # released for real by release() after this returns
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--data", default=".", help="folder that holds data_v2/ and data_ner/")
    ap.add_argument("--out", default="results")
    ap.add_argument("--ckpt", default="checkpoints", help="training checkpoints (local disk, deleted after each model)")
    ap.add_argument("--smoke", action="store_true", help="tiny random models: checks the pipeline, not the scores")
    ap.add_argument("--force", action="store_true", help="re-run models that already have results")
    a = ap.parse_args()

    global CKPT
    data_dir, out, CKPT = Path(a.data), Path(a.out), Path(a.ckpt)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({platform.processor() or 'cpu'})"
    print(f"Device: {device} | transformers {transformers.__version__} | torch {torch.__version__}")
    if not torch.cuda.is_available() and not a.smoke:
        raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU, then run again.")

    for key in a.models:
        path = out / f"results_{key}.json"
        if path.exists() and not a.force:
            print(f"\n=== {MODELS[key]['label']}: results already saved ({path.name}), skipped")
            continue
        spec, notes = MODELS[key], []
        model_id = resolve(spec, notes)
        print(f"\n=== {spec['label']} ({model_id}) - {'LoRA r=16' if spec['lora'] else 'full fine-tuning'}")
        intent = run_task("intent", run_intent, key, spec, model_id, data_dir, out, a.smoke, notes)
        ner = run_task("ner", run_ner, key, spec, model_id, data_dir, out, a.smoke, notes)
        result = {"model": key, "label": spec["label"], "model_id": model_id,
                  "method": "LoRA r=16, alpha=32 (classification head trained fully)" if spec["lora"]
                  else "full fine-tuning", "learning_rate": spec["lr"], "seed": SEED, "max_len": MAX_LEN,
                  "batch": BATCH, "device": device, "smoke_test": a.smoke, "notes": notes,
                  "versions": {"transformers": transformers.__version__, "torch": torch.__version__},
                  "intent": intent, "ner": ner}
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        for task in ("intent", "ner"):
            (out / f"partial_{key}_{task}.json").unlink(missing_ok=True)
        print(f"=== saved {path}")
        shutil.rmtree(CKPT, ignore_errors=True)  # checkpoints are only needed while training


def run_task(task, fn, key, spec, model_id, data_dir, out, smoke, notes):
    """One task of one model. Its result is saved as soon as it is done, so an interruption (Colab disconnect,
    a stopped cell) never loses a finished task: running again picks up from the next one."""
    partial = out / f"partial_{key}_{task}.json"
    if partial.exists():
        print(f"  {task}: already done earlier ({partial.name}), reused")
        return json.loads(partial.read_text(encoding="utf-8"))
    set_seed(SEED)
    result = fn(key, spec, model_id, data_dir, out, smoke, notes)
    partial.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    release()                                     # the next model starts with free RAM and GPU memory
    return result


if __name__ == "__main__":
    main()
