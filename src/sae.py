"""JumpReLU SAE and a loader for the public Gemma Scope residual-stream SAEs (params.npz files)."""
import os

import numpy as np
import torch

GEMMA_SCOPE_REPO = "google/gemma-scope-2b-pt-res"


class JumpReLUSAE:
    """Gemma Scope JumpReLU SAE: z = relu(x W_enc + b_enc) where the pre-activation exceeds a per-feature
    threshold; x_hat = z W_dec + b_dec. W_enc is [d_model, d_sae], W_dec is [d_sae, d_model]."""

    def __init__(self, params, device="cpu"):
        for k in ("W_enc", "b_enc", "W_dec", "b_dec", "threshold"):
            setattr(self, k, torch.as_tensor(np.asarray(params[k]), dtype=torch.float32, device=device))

    @classmethod
    def from_npz(cls, path, device="cpu"):
        return cls(np.load(path), device)

    @torch.no_grad()
    def encode(self, x):
        pre = x.to(self.W_enc) @ self.W_enc + self.b_enc
        return torch.relu(pre) * (pre > self.threshold)

    @torch.no_grad()
    def decode(self, z):
        return z @ self.W_dec + self.b_dec


def gemma_scope_file(layer, width="16k", target_l0=100, repo=GEMMA_SCOPE_REPO):
    """Path in the repo of the SAE for resid_post of `layer` whose average L0 is closest to target_l0.

    repo: a Hugging Face repo id, or a local folder with the same layout (layer_L/width_W/average_l0_N/params.npz).
    """
    prefix = f"layer_{layer}/width_{width}"
    if os.path.isdir(repo):
        names = os.listdir(os.path.join(repo, prefix))
    else:
        from huggingface_hub import HfApi
        names = [e.path for e in HfApi().list_repo_tree(repo, path_in_repo=prefix)]
    l0s = sorted(int(n.rsplit("_", 1)[1]) for n in names if "average_l0_" in n)
    l0 = min(l0s, key=lambda v: abs(v - target_l0))
    return f"{prefix}/average_l0_{l0}/params.npz", l0s


def load_gemma_scope(layer, width="16k", target_l0=100, device="cpu", repo=GEMMA_SCOPE_REPO):
    rel, l0s = gemma_scope_file(layer, width, target_l0, repo)
    if os.path.isdir(repo):
        path = os.path.join(repo, rel)
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo, rel)
    sae = JumpReLUSAE.from_npz(path, device)
    return sae, dict(repo=repo, file=rel, available_l0=l0s, d_sae=int(sae.W_dec.shape[0]))


def random_sae(d_model, d_sae=512, seed=0, device="cpu"):
    """Untrained SAE with random unit decoder rows. Only for CPU smoke tests of the pipeline."""
    g = torch.Generator().manual_seed(seed)
    W = torch.nn.functional.normalize(torch.randn(d_sae, d_model, generator=g), dim=1)
    params = dict(W_enc=W.T.clone(), b_enc=torch.zeros(d_sae), W_dec=W, b_dec=torch.zeros(d_model),
                  threshold=torch.zeros(d_sae))
    return JumpReLUSAE(params, device), dict(repo="RANDOM (smoke test, not a trained SAE)", d_sae=d_sae)


# ----------------------------------------------------------------------------------------------- Llama Scope (2026-11-14)
def _find_llama_scope_dir(repo, layer):
    """Folder under `repo` for the residual SAE of block `layer`: a name containing 'L<layer>R' (e.g.
    'Llama3_1-8B-Base-L15R-8x') that holds a hyperparams.json somewhere below it."""
    import re
    pat = re.compile(rf"(^|[^0-9])L{layer}R([^0-9]|$)")
    for root, dirs, files in sorted(os.walk(repo)):
        name = os.path.basename(root)
        if pat.search(name):
            for r2, _, f2 in os.walk(root):
                if "hyperparams.json" in f2:
                    return root, r2
    raise FileNotFoundError(f"no Llama Scope folder for layer {layer} (name with 'L{layer}R') under {repo}")


def load_llama_scope(layer, device="cpu", repo=""):
    """Llama Scope residual SAE (OpenMOSS format: hyperparams.json + a safetensors file with encoder.weight
    [d_sae, d_model], encoder.bias, decoder.weight [d_model, d_sae], decoder.bias), folded into a JumpReLUSAE that
    works on the raw residual stream:
      - dataset-wise input normalisation x * sqrt(d_model) / norm_in is folded into W_enc, and the output
        de-normalisation norm_out / sqrt(d_model) into W_dec and b_dec, so delta = dz @ W_dec is in raw units;
      - JumpReLU threshold: if sparsity_include_decoder_norm, a feature fires when pre * ||decoder_i|| > threshold,
        i.e. pre > threshold / ||decoder_i|| (per-feature threshold).
    Check: phase 1 prints the reconstruction error at the SAE's own site (should be well below 1)."""
    import json
    from safetensors.numpy import load_file
    top, hdir = _find_llama_scope_dir(repo, layer)
    with open(os.path.join(hdir, "hyperparams.json")) as f:
        hp = json.load(f)
    st_files = [os.path.join(r, n) for r, _, fs in os.walk(top) for n in fs if n.endswith(".safetensors")]
    assert st_files, f"no .safetensors under {top}"
    w = load_file(sorted(st_files, key=lambda p: ("final" not in p, p))[0])
    We, be = w["encoder.weight"].astype(np.float32), w["encoder.bias"].astype(np.float32)
    Wd, bd = w["decoder.weight"].astype(np.float32), w["decoder.bias"].astype(np.float32)
    d_model = int(hp.get("d_model", We.shape[1]))
    if We.shape[0] != Wd.shape[1]:  # stored the other way round
        We = We.T
    if Wd.shape[0] != d_model:
        Wd = Wd.T
    s_in = s_out = 1.0
    if hp.get("norm_activation", "") == "dataset-wise":
        nrm = hp["dataset_average_activation_norm"]
        s_in, s_out = np.sqrt(d_model) / nrm["in"], nrm["out"] / np.sqrt(d_model)
    act = str(hp.get("act_fn", "jumprelu")).lower()
    thr = float(hp.get("jump_relu_threshold", 0.0)) if act == "jumprelu" else 0.0
    dec_norm = np.linalg.norm(Wd, axis=0)
    thr_vec = np.full(We.shape[0], thr, np.float32)
    if hp.get("sparsity_include_decoder_norm", False):
        thr_vec = (thr_vec / np.maximum(dec_norm, 1e-12)).astype(np.float32)
    params = dict(W_enc=(We.T * s_in).astype(np.float32), b_enc=be, W_dec=(Wd.T * s_out).astype(np.float32),
                  b_dec=(bd * s_out).astype(np.float32), threshold=thr_vec)
    if act not in ("jumprelu", "relu"):
        print(f"WARNING: Llama Scope act_fn {act!r} treated as JumpReLU with threshold {thr}", flush=True)
    sae = JumpReLUSAE(params, device)
    info = dict(repo=repo, file=os.path.relpath(top, repo) + "/", format="llama-scope", d_sae=int(We.shape[0]),
                hyperparams={k: hp.get(k) for k in ("act_fn", "jump_relu_threshold", "norm_activation",
                                                     "dataset_average_activation_norm", "sparsity_include_decoder_norm",
                                                     "hook_point_in", "hook_point_out", "top_k", "d_sae")})
    return sae, info


def load_sae(layer, width="16k", target_l0=100, device="cpu", repo=GEMMA_SCOPE_REPO):
    """Gemma Scope (repo id, or a folder with layer_L/width_W/...) or Llama Scope (a folder with L<layer>R subfolders)."""
    if os.path.isdir(repo) and not os.path.isdir(os.path.join(repo, f"layer_{layer}")):
        return load_llama_scope(layer, device, repo)
    return load_gemma_scope(layer, width, target_l0, device, repo)
