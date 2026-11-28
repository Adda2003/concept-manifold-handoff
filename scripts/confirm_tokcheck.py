"""Tokenizer sanity check for the confirmatory concepts (CPU, run inside a PBS job): which words are multi-token."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer
from src import concepts as cc
H = os.path.join(os.environ.get("P4_HOME", os.path.expanduser("~/p4")), "models")
for m in ["gemma-2-2b", "llama-3.1-8b", "gemma-2-9b"]:
    tok = AutoTokenizer.from_pretrained(f"{H}/{m}")
    for n in cc.NEW_NAMES:
        c = cc.get(n)
        ids = lambda w: tok(" " + w, add_special_tokens=False)["input_ids"]
        if c["kind"] == "categorical":
            multi = [w for w in c["labels"] if len(ids(w)) != 1]
            firsts = [ids(w)[0] for w in c["labels"] if len(ids(w)) == 1]
            print(m, n, "classes kept", len(firsts), "dup first tokens", len(firsts) - len(set(firsts)), "dropped", multi)
        else:
            J = len(c["words"][0])
            multi = [f"{c['words'][0][j]}/{c['words'][1][j]}" for j in range(J) if any(len(ids(c['words'][k][j])) != 1 for k in range(2))]
            lab = [ids(w) for w in c["labels"]]
            print(m, n, "pairs kept", J - len(multi), "dropped", multi, "label tokens", lab)
