# Faster NER, without losing accuracy

Benchmarking a pretrained BERT NER model on CPU the way I would treat a production service: **baseline first, then one optimization at a time**, measuring latency percentiles, throughput, model size and F1 after each change. A pytest gate fails the build if quality or latency regresses.

Model: [`dslim/bert-base-NER`](https://huggingface.co/dslim/bert-base-NER) (Hugging Face)
Data: first 500 sentences of the CoNLL-2003 test set
Hardware: CPU only (Windows, default thread settings)

## Results

Baseline latency is per sentence (batch size 1). The other variants run in batches of 16, so their latency is divided by 16 to give a per-sentence figure.

| Variant | p50 per sentence | Throughput | F1 | Size |
|---|---|---|---|---|
| baseline (bs=1) | 70 ms | 8.2 sent/s | 0.9332 | 431 MB |
| batched_16 | ~32 ms | 17.8 sent/s | 0.9332 | 431 MB |
| int8_dynamic | ~23 ms | 15.8 sent/s | 0.9263 | 176 MB |
| onnx_ort | ~38 ms | 14.2 sent/s | 0.9332 | 431 MB |

Raw numbers are in [`results.json`](results.json).

## What I can claim

- **Batching (16)** roughly doubles throughput (8.2 to 17.8 sent/s) with identical F1. Accuracy is untouched; the trade-off is that each request waits for its batch.
- **Dynamic int8 quantization** shrinks the model 2.4x (431 to 176 MB) for a 0.7-point F1 drop (0.9332 to 0.9263). It is not 4x because only the Linear layers are quantized; the embedding table stays fp32.
- **ONNX export** preserved accuracy exactly (F1 0.9332), which confirms the export, including the input-order fix, is correct.

## What is inconclusive

- **ONNX Runtime did not beat PyTorch in this setup** (default thread settings, desktop CPU). This is not a claim that ONNX is slower in general. Things I would check next: thread counts, sorting sentences by length before batching, a warm-up pass.
- **Latency tails are noisy.** For batched_16, p95 was 2382 ms against a p50 of 517 ms per batch (4 to 6x p50 across variants). p50 and throughput also disagree on which optimized variant is fastest, so I am **not ranking the three optimized variants by speed**. Likely causes: padding to the longest sentence in each batch (CoNLL sentences go up to about 124 tokens), background processes on Windows, thread contention.
- **Throughput includes tokenization and post-processing; latency does not.** For the baseline, 8.2 sent/s implies about 122 ms per sentence end to end, versus a 70 ms model call.
- **F1 is on the first 500 test sentences only**, not the full 3,453, so it will not match the published number for this model.

## The quality and latency gate

`test_gates.py` runs the benchmark checks under pytest, so a regression in F1 or latency fails the build instead of slipping through silently.

TODO: add one line on what exactly is asserted (for example, "F1 must stay above X; p50 latency must stay below Y").

## Project layout

| File | Purpose |
|---|---|
| `common.py` | Shared helpers (TODO: one-line description) |
| `run_benchmarks.py` | Runs the four variants and writes `results.json` |
| `test_gates.py` | pytest quality and latency gate |
| `results.json` | Benchmark output used for the table above |
| `requirements.txt` | Python dependencies |

## Reproduce

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Export the ONNX model (bert_ner.onnx is not committed: it is ~431 MB)
# TODO: put the exact export command or script here

# 4. Run the benchmarks
python run_benchmarks.py

# 5. Run the gate
pytest test_gates.py
```

## Next steps

- Repeated runs with warm-up and pinned thread counts
- Length-sorted batching
- Full 3,453-sentence test set

## Feedback

If you have an idea why ONNX Runtime did not show a gain here, I would like to hear it. Open an issue or message me on LinkedIn.
