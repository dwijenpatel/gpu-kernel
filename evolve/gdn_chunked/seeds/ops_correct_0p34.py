"""Chunked (WY / UT-transform) gated delta rule for MLX.

Replaces the T-sequential recurrence with T/c sequential chunks whose
interiors are dense matmuls.  Per value head, with chunk size c:

  G_i    = prod_{t<=i} g_t          (fp32, via cumsum of log g)
  r_ij   = exp(logG_i - logG_j),  j <= i
  A_ij   = beta_i r_ij (k_j . k_i), j < i   (strictly lower, c x c)
  (I+A) delta = beta*(v - G*(S0 k))
  y_i    = G_i (S0 q_i) + sum_{j<=i} r_ij (k_j . q_i) delta_j
  S_c    = G_c S0 + sum_j (G_c/G_j) outer(delta_j, k_j)

Because the right-hand side is affine in S0, the solve is done once per
chunk on a chunk-local RHS:  delta = U - W S0^T with
  U = (I+A)^{-1} (beta*v),   W = (I+A)^{-1} (beta*G*k)
so every chunk's U/W, and the affine state map
  S <- S (G_c I - (a*W)^T K) + (a*U)^T K,  a_j = G_c/G_j
are computed fully in parallel across all chunks and heads.  Only the
128x128 affine state update stays sequential.
"""

import mlx.core as mx

_C = 64          # chunk length
_BB = 16         # diagonal block size for the triangular solve
_NB = _C // _BB


def _padt(x, pad, axis, fill):
    if pad == 0:
        return x
    shp = list(x.shape)
    shp[axis] = pad
    return mx.concatenate([x, mx.full(shp, fill, dtype=x.dtype)], axis=axis)


def _solve(A, R, eye_b):
    """Block forward substitution for (I + A) X = R, A strictly lower."""
    m0 = A.shape[0]
    diag = mx.stack(
        [A[:, i * _BB:(i + 1) * _BB, i * _BB:(i + 1) * _BB] for i in range(_NB)],
        axis=1,
    )
    # (I + A_kk)^{-1} = sum_{p<16} P^p with P = -A_kk (nilpotent, P^16 = 0)
    P = (-diag).reshape(m0 * _NB, _BB, _BB)
    F = P + eye_b
    Q = P
    for _ in range(3):
        Q = Q @ Q
        F = F + F @ Q
    F = F.reshape(m0, _NB, _BB, _BB)

    xs = []
    for kb in range(_NB):
        r = R[:, kb * _BB:(kb + 1) * _BB, :]
        if kb > 0:
            xprev = xs[0] if kb == 1 else mx.concatenate(xs, axis=1)
            r = r - A[:, kb * _BB:(kb + 1) * _BB, 0:kb * _BB] @ xprev
        xs.append(F[:, kb] @ r)
    return mx.concatenate(xs, axis=1)


def _impl(q, k, v, g, beta, state):
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    rep = Hv // Hk
    N = (T + _C - 1) // _C
    pad = N * _C - T
    Hq = B * Hk

    f32 = mx.float32

    # ---- layout: (Hq, rep, N, C, D); q/k carry a broadcast rep axis of 1 ----
    qf = q.astype(f32).transpose(0, 2, 1, 3).reshape(Hq, T, Dk)
    kf = k.astype(f32).transpose(0, 2, 1, 3).reshape(Hq, T, Dk)
    qf = _padt(qf, pad, 1, 0.0)
    kf = _padt(kf, pad, 1, 0.0)
    qc = qf.reshape(Hq, 1, N, _C, Dk)
    kc = kf.reshape(Hq, 1, N, _C, Dk)

    vf = v.astype(f32).transpose(0, 2, 1, 3).reshape(Hq, rep, T, Dv)
    vf = _padt(vf, pad, 2, 0.0)
    vc = vf.reshape(Hq, rep, N, _C, Dv)

    gf = g.astype(f32).transpose(0, 2, 1).reshape(Hq, rep, T)
    bf = beta.astype(f32).transpose(0, 2, 1).reshape(Hq, rep, T)
    gf = _padt(gf, pad, 2, 1.0)     # neutral decay on padded steps
    bf = _padt(bf, pad, 2, 0.0)     # beta = 0 => delta = 0 on padded steps
    gc = gf.reshape(Hq, rep, N, _C)
    bc = bf.reshape(Hq, rep, N, _C)

    # ---- cumulative decay in log space ----
    lg = mx.log(mx.maximum(gc, 1e-30))
    LG = mx.cumsum(lg, axis=-1)                       # logG_i
    LGc = LG[..., -1:]                                # logG_c
    G = mx.exp(LG)
    a = mx.exp(LGc - LG)                              # G_c / G_i  in (0, 1]
    Gc = mx.exp(LGc)

    dif = LG[..., :, None] - LG[..., None, :]
    Dm = mx.exp(mx.minimum(dif, 0.0))                 # r_ij for j <= i

    idx = mx.arange(_C)
    strict = idx[:, None] > idx[None, :]
    incl = idx[:, None] >= idx[None, :]
    eye_b = mx.eye(_BB, dtype=f32)
    eye_k = mx.eye(Dk, dtype=f32)

    kk = kc @ kc.swapaxes(-1, -2)                     # (Hq,1,N,C,C)
    qk = qc @ kc.swapaxes(-1, -2)

    # ---- triangular system, solved for both RHS blocks at once ----
    A = mx.where(strict, Dm * kk, 0.0) * bc[..., :, None]
    kb_rhs = kc * (bc * G)[..., None]
    vb_rhs = vc * bc[..., None]
    R = mx.concatenate([vb_rhs, kb_rhs], axis=-1)

    m0 = Hq * rep * N
    X = _solve(A.reshape(m0, _C, _C), R.reshape(m0, _C, Dv + Dk), eye_b)
    X = X.reshape(Hq, rep, N, _C, Dv + Dk)
    U = X[..., :Dv]                                   # delta = U - W S0^T
    Wm = X[..., Dv:]

    # ---- per-chunk affine state map: S <- S @ Mc + Bc ----
    aU = U * a[..., None]
    aW = Wm * a[..., None]
    Bcm = aU.swapaxes(-1, -2) @ kc                    # (Hq,rep,N,Dv,Dk)
    Mcm = Gc[..., None] * eye_k - (aW.swapaxes(-1, -2) @ kc)

    S = state.astype(f32).reshape(Hq, rep, Dv, Dk)
    starts = []
    for n in range(N):
        starts.append(S)
        S = S @ Mcm[:, :, n] + Bcm[:, :, n]
    Sall = mx.stack(starts, axis=2)                   # (Hq,rep,N,Dv,Dk)
    state_out = S.reshape(B, Hv, Dv, Dk)

    # ---- outputs (causal mask includes the diagonal) ----
    Tm = mx.where(incl, Dm * qk, 0.0)
    Phi = qc * G[..., None] - Tm @ Wm
    Psi = Tm @ U
    y = Phi @ Sall.swapaxes(-1, -2) + Psi             # (Hq,rep,N,C,Dv)

    y = y.reshape(Hq, rep, N * _C, Dv)
    if pad:
        y = y[:, :, :T, :]
    y = y.reshape(B, Hv, T, Dv).transpose(0, 2, 1, 3)
    return y.astype(mx.bfloat16), state_out


_COMPILED = mx.compile(_impl)


# EVOLVE-BLOCK-START
def gdn_chunk(q, k, v, g, beta, state):
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    n_chunks = (T + _C - 1) // _C
    if n_chunks <= 96:
        return _COMPILED(q, k, v, g, beta, state)
    return _impl(q, k, v, g, beta, state)
# EVOLVE-BLOCK-END
