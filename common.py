import time
import numpy as np
import torch 
from datasets import load_dataset 
from transformers import AutoTokenizer, AutoModelForTokenClassification 
from seqeval.metrics import f1_score

MODEL_ID = "dslim/bert-base-NER"
N_SAMPLES = 500

def load_data(n=N_SAMPLES):
    ds = load_dataset("eriktks/conll2003", split="test", revision="refs/convert/parquet")
    names = ds.features["ner_tags"].feature.names # dataset's own label order
    ds = ds.select(range(n)) 
    tokens = [x["tokens"] for x in ds] 
    gold = [[names[t] for t in x["ner_tags"]] for x in ds]
    return tokens, gold


def load_model(): 
    tok = AutoTokenizer.from_pretrained(MODEL_ID) 
    model = AutoModelForTokenClassification.from_pretrained(MODEL_ID).eval() 
    return tok, model


def predict(logits_fn, tok, id2label, sentences, batch_size):
    preds = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i + batch_size]
        enc = tok(batch, is_split_into_words=True, truncation=True,
                  padding=True, return_tensors="pt")
        ids = logits_fn(enc).argmax(-1)
        for b in range(len(batch)):
            seen, labels = set(), []
            for pos, w in enumerate(enc.word_ids(b)):
                if w is None or w in seen:
                    continue
                seen.add(w)
                labels.append(id2label[int(ids[b, pos])])
            labels += ["O"] * (len(batch[b]) - len(labels))  # if truncated
            preds.append(labels)
    return preds
            
def measure(logits_fn, tok, id2label, tokens, gold, bs):
    preds, lat = [], []
    t_all = time.perf_counter()
    
    for i in range(0, len(tokens), bs):
        batch = tokens[i:i+bs]
        enc = tok(batch, is_split_into_words=True, return_tensors="pt",
                  padding=True, truncation=True)
        t0 = time.perf_counter()
        logits = logits_fn(enc)
        lat.append((time.perf_counter() - t0) * 1000)
        ids = logits.argmax(-1)
        for b, words in enumerate(batch):
            word_ids = enc.word_ids(b)
            out, seen = [], set()
            for pos, w in enumerate(word_ids):
                if w is not None and w not in seen:   # first subword of each word
                    seen.add(w)
                    out.append(id2label[int(ids[b][pos])])
            out += ["O"] * (len(words) - len(out))    # pad if truncation cut words
            preds.append(out)
    total = time.perf_counter() - t_all
    print(len(gold), len(preds))
    return {
        "p50_ms": round(float(np.percentile(lat, 50)), 1),
        "p95_ms": round(float(np.percentile(lat, 95)), 1),
        "throughput_sps": round(len(tokens) / total, 1),
        "f1": round(float(f1_score(gold, preds)), 4),
    }