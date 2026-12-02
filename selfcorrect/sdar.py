"""SDAR block-diffusion models (JetAstra/SDAR) for the non-autoregressive arms.

SDAR continues pretraining a Qwen3 base model so that it writes blocks of 4 tokens: each block attends to the
blocks before it, and the positions inside a block are filled in any order. Its modeling code imports flash_attn
when it loads. A T4 cannot run flash-attn 2 and the CPU tests have none, so install_flash_attn_standin() writes a
package with the same maths in plain PyTorch, as code/sdar-check-2026-11-14 did. modeling_sdar.py imports
LossKwargs, which transformers dropped after 4.52, so the non-autoregressive stack pins transformers 4.52.4.
"""
import hashlib
import importlib
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

# transformers swaps SDAR's RMSNorm for a Hub kernel when the `kernels` package is installed. Blocking that import keeps
# the model on its own code (code/sdar-check-2026-11-14 uninstalled the package for the same reason).
if "kernels" not in sys.modules:
    sys.modules["kernels"] = None
# transformers records at import whether `kernels` is installed and later imports it without a guard, so a process
# that imported transformers before this module would fail on the block. Tell it the package is absent.
if sys.modules.get("kernels") is None and "transformers.utils.import_utils" in sys.modules:
    sys.modules["transformers.utils.import_utils"]._kernels_available = False

SDAR_REPO = "JetLM/SDAR-1.7B-Chat"
SDAR_REVISION = "14fcc4b796f05b9a11aa565b2353199af757d079"
MODELING_SHA256 = "1b274a20da0952ea3f2d07274669da8a94a70f6c3c1614366b4d8e5128c9eb7a"
BLOCK = 4
ROOT = Path(__file__).resolve().parent.parent

STANDIN = {
    "flash_attn/__init__.py": '''
# Stand-in for flash_attn, written by selfcorrect/sdar.py: the same maths in plain PyTorch.
import torch.nn.functional as F

__version__ = "0.0.0+selfcorrect-standin"


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **unused):
    # flash layout (batch, seqlen, heads, head_dim); k and v may carry fewer heads (grouped-query attention)
    if causal and q.shape[1] != k.shape[1]:
        raise NotImplementedError("causal attention with unequal q and k lengths")
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    if k.shape[1] != q.shape[1]:
        k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale)
    return out.transpose(1, 2).contiguous()


def flash_attn_varlen_func(*args, **kwargs):
    raise NotImplementedError("not part of the stand-in")
''',
    "flash_attn/ops/__init__.py": "",
    "flash_attn/ops/triton/__init__.py": "",
    "flash_attn/ops/triton/layer_norm.py": '''
import torch


def rms_norm_fn(x, weight, bias=None, residual=None, eps=1e-6, dropout_p=0.0, prenorm=False, out_dtype=None,
                **unused):
    # the plain call that modeling_sdar.py makes: fp32 maths, output in the input dtype
    if residual is not None or prenorm or dropout_p:
        raise NotImplementedError("only the call that modeling_sdar.py makes")
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()
    if bias is not None:
        y = y + bias.float()
    return y.to(out_dtype or x.dtype)
''',
    "flash_attn/bert_padding.py": '''
def _missing(*args, **kwargs):
    raise NotImplementedError("not part of the stand-in")


index_first_axis = pad_input = unpad_input = _missing
''',
}


@dataclass
class SDAR:
    """A loaded SDAR model with the ids the sampler needs."""
    model: torch.nn.Module
    tok: object
    mask_id: int
    eos_ids: tuple
    block: int = BLOCK


def install_flash_attn_standin(root):
    """Write the stand-in package under root, put it first on sys.path and drop any flash_attn already imported."""
    root = Path(root)
    for rel, text in STANDIN.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text() != text.lstrip():
            path.write_text(text.lstrip())
    for name in [m for m in sys.modules if m == "flash_attn" or m.startswith("flash_attn.")]:
        del sys.modules[name]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import flash_attn
    if not Path(flash_attn.__file__).resolve().is_relative_to(root.resolve()):
        raise RuntimeError(f"a real flash_attn shadows the stand-in: {flash_attn.__file__}")
    return root


def load_sdar(repo=SDAR_REPO, revision=SDAR_REVISION, dtype=None, device="cuda", standin_root="/tmp/sdar_standin"):
    """The real checkpoint, with the stand-in in place and the modeling file checked against the pinned hash."""
    install_flash_attn_standin(standin_root)
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    if dtype is None:
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, trust_remote_code=True, torch_dtype=dtype,
                                                 device_map={"": device}, attn_implementation="sdpa")
    modeling = sys.modules[type(model).__module__]
    digest = hashlib.sha256(Path(modeling.__file__).read_bytes()).hexdigest()
    if digest != MODELING_SHA256:
        raise RuntimeError(f"modeling_sdar.py changed: {digest}")
    model.config.fuse_cross_entropy = False      # with it on, SDARForCausalLM returns no logits in train mode
    mask_id = tok(tok.mask_token)["input_ids"][0]
    eos = GenerationConfig.from_pretrained(repo, revision=revision).eos_token_id
    eos_ids = tuple([eos] if isinstance(eos, int) else eos)
    return SDAR(model, tok, mask_id, eos_ids)


def vendored_classes(standin_root):
    """SDARConfig and SDARForCausalLM from third_party/sdar, for tests that build a tiny model offline."""
    install_flash_attn_standin(standin_root)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    cfg_mod = importlib.import_module("third_party.sdar.configuration_sdar")
    model_mod = importlib.import_module("third_party.sdar.modeling_sdar")
    return cfg_mod.SDARConfig, model_mod.SDARForCausalLM


def tiny_sdar(standin_root, vocab_size=48, hidden=32, layers=2, heads=4, kv_heads=2, seed=0, mask_id=None,
              eos_ids=None):
    """A random SDAR with the real architecture and a small vocabulary.

    By default the mask id is vocab_size - 1 and the end ids are vocab_size - 2 and vocab_size - 3, so tests can use
    the ids below them as ordinary tokens. A smoke run with the real tokenizer passes its mask and end ids.
    """
    SDARConfig, SDARForCausalLM = vendored_classes(standin_root)
    cfg = SDARConfig(vocab_size=vocab_size, hidden_size=hidden, intermediate_size=2 * hidden,
                     num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=kv_heads,
                     head_dim=hidden // heads, max_position_embeddings=1024, tie_word_embeddings=False,
                     fuse_cross_entropy=False, use_sliding_window=False)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    model = SDARForCausalLM(cfg).eval()
    return SDAR(model, None, vocab_size - 1 if mask_id is None else mask_id,
                (vocab_size - 2, vocab_size - 3) if eos_ids is None else tuple(eos_ids))
