import json
import pytest

R = json.load(open("results.json"))
BASE = R["baseline"]
VARIANTS = [k for k in R if k != "baseline"]
CANDIDATE = "onnx_ort" # the variant you would ship; change to match your results

@pytest.mark.parametrize("name", VARIANTS)

def test_f1_within_one_point_of_baseline(name): 
    assert R[name]["f1"] >= BASE["f1"] - 0.01, f"{name} lost too much accuracy"


def test_candidate_meets_latency_budget(): 
    # budget: at least 20 percent lower p95 than baseline assert 
    R[CANDIDATE]["p95_ms"] <= BASE["p95_ms"] * 0.8
    
def test_candidate_throughput_improves():
        assert R[CANDIDATE]["throughput_sps"] >= BASE["throughput_sps"] * 1.2