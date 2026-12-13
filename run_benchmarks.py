import json, os, tempfile
import torch
import onnxruntime as ort_rt
from transformers import AutoModelForTokenClassification
from common import load_data, load_model, measure, MODEL_ID

tokens, gold = load_data()
tok, model = load_model()
id2label = model.config.id2label
results = {}

def size_mb(m):
    path = os.path.join(tempfile.gettempdir(), "tmp_size.pt")
    torch.save(m.state_dict(), path)
    mb = os.path.getsize(path) / 1e6
    os.remove(path)
    return round(mb, 1)

# ---- Variant 1: baseline (fp32, batch size 1) ----
def torch_logits(m):
    def fn(enc):
        with torch.no_grad():
            return m(**enc).logits.numpy()
    return fn

results["baseline"] = measure(torch_logits(model), tok, id2label, tokens, gold, 1)
results["baseline"]["size_mb"] = size_mb(model)

# ---- Variant 2: batching + inference_mode (batch size 16) ----
def fast_logits(m):
    def fn(enc):
        with torch.inference_mode():
            return m(**enc).logits.numpy()
    return fn

results["batched_16"] = measure(fast_logits(model), tok, id2label, tokens, gold, 16)
results["batched_16"]["size_mb"] = results["baseline"]["size_mb"]

# ---- Variant 3: dynamic int8 quantization (Linear layers) ----
qmodel = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
results["int8_dynamic"] = measure(fast_logits(qmodel), tok, id2label, tokens, gold, 16)
results["int8_dynamic"]["size_mb"] = size_mb(qmodel)

# ---- Variant 4: ONNX Runtime (direct export) ----
model_eager = AutoModelForTokenClassification.from_pretrained(
    MODEL_ID, attn_implementation="eager"
).eval()

# Explicit order = BERT's forward() signature (NOT the tokenizer's key order)
input_names = ["input_ids", "attention_mask", "token_type_ids"]
dummy = tok([["hello", "world"], ["a", "longer", "example", "sentence"]],
            is_split_into_words=True, padding=True, return_tensors="pt")

torch.onnx.export(
    model_eager, tuple(dummy[k] for k in input_names), "bert_ner.onnx",
    input_names=input_names, output_names=["logits"],
    dynamic_axes={**{k: {0: "batch", 1: "seq"} for k in input_names},
                  "logits": {0: "batch", 1: "seq"}},
    opset_version=17, dynamo=False,
)
sess = ort_rt.InferenceSession("bert_ner.onnx", providers=["CPUExecutionProvider"])

def ort_logits(enc):
    feed = {k: enc[k].numpy() for k in input_names}
    return sess.run(["logits"], feed)[0]

results["onnx_ort"] = measure(ort_logits, tok, id2label, tokens, gold, 16)
results["onnx_ort"]["size_mb"] = round(os.path.getsize("bert_ner.onnx") / 1e6, 1)

# ---- Save + print ----
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"{'variant':14} {'p50ms':>7} {'p95ms':>7} {'sent/s':>8} {'F1':>7} {'MB':>7}")
for k, v in results.items():
    print(f"{k:14} {v['p50_ms']:7} {v['p95_ms']:7} {v['throughput_sps']:8} {v['f1']:7} {v['size_mb']:7}")