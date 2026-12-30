# Model comparison: XLM-RoBERTa vs Llama vs Qwen on AURA's data

Hardware: Tesla T4. Same data, splits, seed (42), max length (96) and metrics for every model. Scores in %.

## Overall

| | XLM-RoBERTa base | Llama 3.2 1B | Qwen 2.5 1.5B |
|---|---|---|---|
| Overall score (mean of the 4 main scores) | **94.5** | 90.7 | 89.2 |

**Best: XLM-RoBERTa base** (94.5%).

## Intent classification (what the customer wants, 7 intents)

| | XLM-RoBERTa base | Llama 3.2 1B | Qwen 2.5 1.5B |
|---|---|---|---|
| Test accuracy (136 messages) | 94.1 | **94.9** | 92.6 |
| Test macro-F1 | 95.3 | **95.9** | 93.5 |
| Noisy test macro-F1 (WhatsApp spelling, 124) | 93.6 | **95.8** | 93.0 |
| Short messages accuracy (37) | 91.9 | **94.6** | 89.2 |
| Out-of-scope accuracy (23, should be 'other') | 82.6 | **91.3** | **91.3** |

Per-intent F1 on the test set:

| | XLM-RoBERTa base | Llama 3.2 1B | Qwen 2.5 1.5B |
|---|---|---|---|
| book_appointment | 92.3 | **95.2** | 92.1 |
| cancel_booking | **96.2** | **96.2** | 94.1 |
| check_availability | **93.6** | 91.7 | **93.6** |
| greeting | **100.0** | **100.0** | 92.9 |
| price_query | **97.3** | **97.3** | **97.3** |
| reschedule | 92.7 | **95.2** | 90.9 |

## Entity extraction (service, date, time, name)

| | XLM-RoBERTa base | Llama 3.2 1B | Qwen 2.5 1.5B |
|---|---|---|---|
| Test F1 (136 messages) | **94.6** | 86.7 | 85.8 |
| Test precision | **93.4** | 84.3 | 83.1 |
| Test recall | **95.7** | 89.4 | 88.7 |
| Noisy test F1 (105) | **94.4** | 84.4 | 84.7 |
| DATE F1 (test) | **99.4** | 93.0 | 91.4 |
| NAME F1 (test) | **96.7** | 61.3 | 78.7 |
| SERVICE F1 (test) | **92.1** | 87.0 | 81.4 |
| TIME F1 (test) | **90.8** | 89.4 | 87.9 |

## Size, training and speed

| | XLM-RoBERTa base | Llama 3.2 1B | Qwen 2.5 1.5B |
|---|---|---|---|
| Parameters | 278M | 1,247M | 1,562M |
| Trained parameters | 278.0M | 11.3M | 18.5M |
| Method | full fine-tuning | LoRA r=16, alpha=32 | LoRA r=16, alpha=32 |
| Training time, intent + NER | 22 min | 4 min | 10 min |
| Speed per message, GPU | 13.9 ms | 31.4 ms | 44.6 ms |
| Speed per message, CPU (like AURA's server) | 115.0 ms | 1534.8 ms | 2128.8 ms |

## Notes

- Llama 3.2 1B: meta-llama/Llama-3.2-1B not accessible (OSError); used the identical mirror unsloth/Llama-3.2-1B

## How the models were trained

- XLM-RoBERTa: full fine-tuning, learning rate 3e-5, as AURA's deployed models.
- Llama and Qwen: LoRA (rank 16) on all attention and MLP layers plus a fully trained classification head, learning rate 2e-4: the standard way to fine-tune a 1-1.5B LLM on one GPU.
- Up to 8 epochs (intent) and 10 (NER), batch 16, 10% warm-up, early stopping on the validation set (the best epoch is kept). Entity F1 counts an entity as correct only if its type and its exact words match.
