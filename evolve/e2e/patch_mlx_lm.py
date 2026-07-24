"""Patch mlx-lm's Qwen3.5/3.6-MoE decode path with the project's two
verified kernels:

- MoE expert-FFN block  -> fused Design-B (evolve/moe_ffn/seeds/fused_b.py)
  (Qwen3NextSparseMoeBlock.__call__, single-token decode only; router,
  shared expert, prefill and batching stay stock)
- attention decode      -> campaign-2 champion
  (evolve/sdpa_decode/seeds/champion_c2.py; patches the
  scaled_dot_product_attention reference inside mlx_lm.models.qwen3_next,
  single-query fp16 case only — the champion itself falls back to the
  library kernel on anything unusual)

Usage:
    from evolve.e2e import patch_mlx_lm
    patch_mlx_lm.apply(moe=True, sdpa=True)   # after load(), before generate
    patch_mlx_lm.restore()

Both patches are decode-only and revert cleanly; apply()/restore() are
idempotent. Kernel/state caches live on the module and block objects.
"""

import importlib.util
import os

import mlx.core as mx

_DIR = os.path.dirname(os.path.abspath(__file__))
_EVOLVE = os.path.dirname(_DIR)


def _load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_fused = _load_mod(os.path.join(_EVOLVE, "moe_ffn", "seeds", "fused_b.py"),
                   "fused_b")
_champ = _load_mod(os.path.join(_EVOLVE, "sdpa_decode", "seeds",
                                "champion_c2.py"), "champion_c2")

_orig = {}


def _moe_call(self, x):
    import mlx_lm.models.qwen3_next as q3n
    B = x.shape[0] if x.ndim == 3 else None
    if not (x.ndim == 3 and B == 1 and x.shape[1] == 1):
        return _orig["moe_call"](self, x)          # prefill/batch: stock

    gates = self.gate(x)
    gates = mx.softmax(gates, axis=-1, precise=True)
    k = self.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if self.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)

    state = getattr(self, "_fused_state", None)
    if state is None:
        sm = self.switch_mlp
        gate_w = (sm.gate_proj.weight, sm.gate_proj.scales, sm.gate_proj.biases)
        up_w = (sm.up_proj.weight, sm.up_proj.scales, sm.up_proj.biases)
        down_w = (sm.down_proj.weight, sm.down_proj.scales, sm.down_proj.biases)
        state = _fused.prepare(gate_w, up_w, down_w)
        self._fused_state = state

    y = _fused.moe_ffn(x, state, inds.astype(mx.uint32),
                       scores.astype(x.dtype))
    y = y.astype(x.dtype)

    shared_y = self.shared_expert(x)
    shared_y = mx.sigmoid(self.shared_expert_gate(x)) * shared_y
    y = y + shared_y
    if self.sharding_group is not None:
        y = mx.distributed.all_sum(y, group=self.sharding_group)
    return y


def _sdpa(queries, keys, values, cache, scale, mask, sinks=None):
    if (sinks is None and not hasattr(cache, "bits")
            and queries.ndim == 4 and queries.shape[0] == 1
            and queries.shape[2] == 1 and queries.dtype in (mx.float16, mx.bfloat16)
            and isinstance(keys, mx.array) and keys.dtype == queries.dtype
            and (mask is None or (isinstance(mask, str) and mask == "causal"))):
        return _champ.sdpa_decode(queries, keys, values, float(scale))
    return _orig["sdpa"](queries, keys, values, cache, scale, mask,
                         sinks=sinks)


def apply(moe=True, sdpa=True):
    import mlx_lm.models.qwen3_next as q3n
    if moe and "moe_call" not in _orig:
        _orig["moe_call"] = q3n.Qwen3NextSparseMoeBlock.__call__
        q3n.Qwen3NextSparseMoeBlock.__call__ = _moe_call
    if sdpa and "sdpa" not in _orig:
        _orig["sdpa"] = q3n.scaled_dot_product_attention
        q3n.scaled_dot_product_attention = _sdpa


def restore():
    import mlx_lm.models.qwen3_next as q3n
    if "moe_call" in _orig:
        q3n.Qwen3NextSparseMoeBlock.__call__ = _orig.pop("moe_call")
    if "sdpa" in _orig:
        q3n.scaled_dot_product_attention = _orig.pop("sdpa")
