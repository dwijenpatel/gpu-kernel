"""Patch mlx-lm's Qwen3.5/3.6-MoE decode path with the project's two
verified kernels:

- MoE expert-FFN block  -> fused Design-B (evolve/moe_ffn/seeds/fused_b.py)
  (Qwen3NextSparseMoeBlock.__call__, single-token decode only; router,
  shared expert, prefill and batching stay stock)
- attention decode      -> campaign-2 champion
  (evolve/sdpa_decode/seeds/champion_c2_strided.py - stride-aware;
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
_champ_prefill = _load_mod(os.path.join(_EVOLVE, "prefill_attn", "seeds",
                                        "champion_c3.py"), "champ_prefill")
_champ = _load_mod(os.path.join(_EVOLVE, "sdpa_decode", "seeds",
                                "champion_c2_strided.py"), "champion_c2_strided")

_orig = {}
CALLS = {"moe": 0, "sdpa": 0, "prefill": 0}


def reset_counts():
    CALLS["moe"] = 0
    CALLS["sdpa"] = 0
    CALLS["prefill"] = 0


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

    CALLS["moe"] += 1
    y = _fused.moe_ffn(x, state, inds.astype(mx.uint32),
                       scores.astype(x.dtype))
    y = y.astype(x.dtype)

    shared_y = self.shared_expert(x)
    shared_y = mx.sigmoid(self.shared_expert_gate(x)) * shared_y
    y = y + shared_y
    if self.sharding_group is not None:
        y = mx.distributed.all_sum(y, group=self.sharding_group)
    return y


def _moe_call_plain(self, x):
    """qwen3_moe family (Qwen3MoeSparseMoeBlock): no shared expert."""
    if not (x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 1):
        return _orig["moe_call_plain"](self, x)     # prefill/batch: stock

    gates = self.gate(x)
    gates = mx.softmax(gates, axis=-1, precise=True)
    k = self.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if self.norm_topk_prob:
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)

    state = getattr(self, "_fused_state", None)
    if state is None:
        sm = self.switch_mlp
        state = _fused.prepare(
            (sm.gate_proj.weight, sm.gate_proj.scales, sm.gate_proj.biases),
            (sm.up_proj.weight, sm.up_proj.scales, sm.up_proj.biases),
            (sm.down_proj.weight, sm.down_proj.scales, sm.down_proj.biases))
        self._fused_state = state

    CALLS["moe"] += 1
    y = _fused.moe_ffn(x, state, inds.astype(mx.uint32),
                       scores.astype(x.dtype))
    return y.astype(x.dtype)


_ENABLED = {"decode": True, "prefill": True}


def _sdpa(queries, keys, values, cache, scale, mask, sinks=None):
    # Shared guard: our kernels handle exactly this envelope; everything
    # else falls back to the library. Serving must never be a gamble.
    ok = (sinks is None and not hasattr(cache, "bits")
          and queries.ndim == 4 and queries.shape[0] == 1
          and queries.dtype in (mx.float16, mx.bfloat16)
          and isinstance(keys, mx.array) and keys.dtype == queries.dtype
          and (mask is None or (isinstance(mask, str) and mask == "causal")))
    if ok and queries.shape[2] == 1 and _ENABLED["decode"]:
        CALLS["sdpa"] += 1
        return _champ.sdpa_decode(queries, keys, values, float(scale))
    # Prefill: the campaign-#3 champion. hd==256 only — that is where it
    # is measured 1.85-2.33x; hd 64/128 have healthy library kernels.
    # ensure_row_contiguous=True in the champion means MLX copies the
    # strided KV-cache view per call (~67 MB/layer at 32k) — measured
    # acceptable, and the honest fix is stride support, not padding.
    if (ok and _ENABLED["prefill"] and queries.shape[2] > 1
            and queries.shape[3] == 256):
        CALLS["prefill"] += 1
        # The champion kernel is fp16 (`device half*` casts). Feeding it
        # bf16 reinterprets the bit patterns and produces GARBAGE — the
        # 2026-07-26 A/B ran a whole arm that way because the guard
        # accepted bf16 and nothing checked output quality. Cast at the
        # boundary; the k/v casts are ~0.4s across a full 32k prefill.
        if queries.dtype == mx.bfloat16:
            out = _champ_prefill.attention(
                queries.astype(mx.float16), keys.astype(mx.float16),
                values.astype(mx.float16), float(scale), mask == "causal")
            return out.astype(mx.bfloat16)
        return _champ_prefill.attention(queries, keys, values, float(scale),
                                        mask == "causal")
    return _orig["sdpa"](queries, keys, values, cache, scale, mask,
                         sinks=sinks)


def apply(moe=True, sdpa=True, prefill=True, decode=True):
    """Patch every mlx-lm module family we support.

    Each family imports scaled_dot_product_attention into its OWN
    namespace, so the reference must be rebound per module (patching
    only qwen3_next silently no-ops on qwen3_moe models - this cost us
    a full day of stock-vs-stock measurements on 2026-07-24).
    """
    import mlx_lm.models.qwen3_next as q3n
    import mlx_lm.models.qwen3_moe as q3m
    _ENABLED["decode"] = decode
    _ENABLED["prefill"] = prefill
    if moe:
        if "moe_call" not in _orig:
            _orig["moe_call"] = q3n.Qwen3NextSparseMoeBlock.__call__
            q3n.Qwen3NextSparseMoeBlock.__call__ = _moe_call
        if "moe_call_plain" not in _orig:
            _orig["moe_call_plain"] = q3m.Qwen3MoeSparseMoeBlock.__call__
            q3m.Qwen3MoeSparseMoeBlock.__call__ = _moe_call_plain
    if sdpa:
        if "sdpa" not in _orig:
            _orig["sdpa"] = q3n.scaled_dot_product_attention
            q3n.scaled_dot_product_attention = _sdpa
        if "sdpa_moe" not in _orig:
            _orig["sdpa_moe"] = q3m.scaled_dot_product_attention
            q3m.scaled_dot_product_attention = _sdpa


def restore():
    import mlx_lm.models.qwen3_next as q3n
    import mlx_lm.models.qwen3_moe as q3m
    if "moe_call" in _orig:
        q3n.Qwen3NextSparseMoeBlock.__call__ = _orig.pop("moe_call")
    if "moe_call_plain" in _orig:
        q3m.Qwen3MoeSparseMoeBlock.__call__ = _orig.pop("moe_call_plain")
    if "sdpa" in _orig:
        q3n.scaled_dot_product_attention = _orig.pop("sdpa")
    if "sdpa_moe" in _orig:
        q3m.scaled_dot_product_attention = _orig.pop("sdpa_moe")
