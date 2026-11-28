"""Model loading and residual-stream extraction with plain Hugging Face transformers."""
import glob
import os

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_model_path(spec, base="/kaggle/input"):
    """'kaggle:<name>' -> folder of the attached Kaggle model whose path has a component <name>.

    Anything else (a Hugging Face id or a local folder) is returned unchanged.
    """
    if not spec.startswith("kaggle:"):
        return spec
    name = spec.split(":", 1)[1]
    hits = sorted(os.path.dirname(p) for p in glob.glob(f"{base}/**/config.json", recursive=True)
                  if f"/{name}/" in p.replace(os.sep, "/"))
    if not hits:
        seen = glob.glob(f"{base}/*") + glob.glob(f"{base}/*/*")
        raise FileNotFoundError(
            f"No attached Kaggle model with a '{name}' folder under {base} (found: {seen}). "
            "Attach it with kaggle_run.py --models and accept the model licence on Kaggle first.")
    return hits[0]


def load_model(spec, dtype="float32", device=None):
    path = resolve_model_path(spec)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"  # causal attention: right padding cannot change the last real token
    kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"  # renamed in 5.x
    model = AutoModelForCausalLM.from_pretrained(path, **{kw: getattr(torch, dtype)})
    return model.to(device).eval(), tok, path


@torch.no_grad()
def last_token_hidden_states(model, tok, prompts, batch_size=32):
    """Residual stream at the last real token of every prompt, at every layer.

    Returns (acts, last_ids): acts is a float32 tensor [n_prompts, n_blocks + 1, d_model] where index 0 is the
    embedding output and index i is the output of block i - 1 (resid_post of block i - 1); last_ids are the
    token ids at the extracted position.
    """
    device = next(model.parameters()).device
    acts, last_ids = [], []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True).to(device)
        hidden = model(**enc, output_hidden_states=True).hidden_states
        mask = enc["attention_mask"]
        last = (mask * torch.arange(mask.shape[1], device=device)).argmax(1)
        rows = torch.arange(mask.shape[0], device=device)
        acts.append(torch.stack([h[rows, last] for h in hidden], 1).float().cpu())
        last_ids.append(enc["input_ids"][rows, last].cpu())
    return torch.cat(acts), torch.cat(last_ids)
