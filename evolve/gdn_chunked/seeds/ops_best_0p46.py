"""Chunked (WY / UT-transform) gated delta rule for MLX — dispatch-lean form.

Per value head, chunk length c:
  G_i  = prod_{t<=i} g_t                 (fp32, cumsum of log g)
  r_ij = exp(logG_i - logG_j),  j <= i
  A_ij = beta_i r_ij (k_j . k_i),  j < i     (strictly lower, c x c)
  (I+A) delta = beta*(v - G*(S0 k))
  y_i  = G_i (S0 q_i) + sum_{j<=i} r_ij (k_j . q_i) delta_j
  S_c  = G_c S0 + sum_j (G_c/G_j) outer(delta_j, k_j)

Structural points (this is what makes it fast):
  * the triangular solve is CLOSED FORM, no Python block loop:
        I + A = (I + Ad)(I + Fd Ao),  Fd = (I + Ad)^{-1}  block-diagonal
        Ad = 16x16 diagonal blocks -> Fd = sum_{p<16} (-Ad)^p by 3 squarings
        Nm = Fd Ao is strictly BLOCK-lower (4x4 blocks) -> nilpotent index 4
        (I+A)^{-1} = (I - Nm)(I + Nm^2) Fd            (exact, 4 big matmuls)
  * the solve is applied to a chunk-local RHS so delta = U - W S0^T; every
    chunk's U/W is produced in parallel, only a 128x128 recurrence is serial.
  * all matmuls are 3-D with batch dims merged into the leading axis; the
    only 4-D ones are inside the serial loop where GQA broadcast is free.
"""

import mlx.core as mx

_C = 64          # chunk length (keeps log G_i bounded in fp32)
_BB = 16         # diagonal block size
_NB = _C // _BB  # blocks per chunk


def _pad(x, p, axis, fill):
    if p == 0:
        return x
    shp = list(x.shape)
    shp[axis] = p
    return mx.concatenate([x, mx.full(shp, fill, dtype=x.dtype)], axis=axis)


def _impl(q, k, v, g, beta, state):
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    rep = Hv // Hk
    N = (T + _C - 1) // _C
    p = N * _C - T
    HB = B * Hk
    m0 = HB * rep * N
    f32 = mx.float32

    # ---- layout: (HB, rep, N, C, D); q/k keep a broadcast rep axis of 1 ----
    qc = _pad(q.astype(f32).transpose(0, 2, 1, 3).reshape(HB, T, Dk), p, 1, 0.0)
    kc = _pad(k.astype(f32).transpose(0, 2, 1, 3).reshape(HB, T, Dk), p, 1, 0.0)
    qc = qc.reshape(HB, 1, N, _C, Dk)
    kc = kc.reshape(HB, 1, N, _C, Dk)

    vc = v.astype(f32).reshape(B, T, Hk, rep, Dv).transpose(0, 2, 3, 1, 4)
    vc = _pad(vc.reshape(HB, rep, T, Dv), p, 2, 0.0).reshape(HB, rep, N, _C, Dv)

    gc = g.astype(f32).reshape(B, T, Hk, rep).transpose(0, 2, 3, 1)
    gc = _pad(gc.reshape(HB, rep, T), p, 2, 1.0).reshape(HB, rep, N, _C)
    bc = beta.astype(f32).reshape(B, T, Hk, rep).transpose(0, 2, 3, 1)
    bc = _pad(bc.reshape(HB, rep, T), p, 2, 0.0).reshape(HB, rep, N, _C)

    # ---- cumulative decay, log space ----
    LG = mx.cumsum(mx.log(mx.maximum(gc, 1e-30)), axis=-1)
    LGc = LG[..., -1:]
    G = mx.exp(LG)                                   # G_i
    a = mx.exp(LGc - LG)                             # G_c / G_i  in (0, 1]
    Gc = mx.exp(LGc)

    # ---- pairwise products (shared across the GQA replica axis) ----
    kf = kc.reshape(HB * N, _C, Dk)
    kT = kf.swapaxes(1, 2)
    kk = (kf @ kT).reshape(HB, 1, N, _C, _C)
    qk = (qc.reshape(HB * N, _C, Dk) @ kT).reshape(HB, 1, N, _C, _C)

    idx = mx.arange(_C)
    strict = idx[:, None] > idx[None, :]
    incl = idx[:, None] >= idx[None, :]
    dif = mx.minimum(LG[..., :, None] - LG[..., None, :], 0.0)   # log r_ij
    Dm = mx.exp(dif)

    A = (mx.where(strict, Dm * kk, 0.0) * bc[..., None]).reshape(m0, _C, _C)
    Tm = mx.where(incl, Dm * qk, 0.0).reshape(m0, _C, _C)

    # ---- Fd = (I + block-diag(A))^{-1}, exact via 3 squarings ----
    bidx = mx.arange(_NB)
    bd = bidx[:, None, None, None] == bidx[None, None, :, None]  # (NB,1,NB,1)
    A5 = A.reshape(m0, _NB, _BB, _NB, _BB)
    Ad = mx.where(bd, A5, 0.0).sum(axis=3).reshape(m0 * _NB, _BB, _BB)
    eyeb = mx.eye(_BB, dtype=f32)
    P = -Ad
    F = P + eyeb
    Q = P
    for _ in range(3):
        Q = Q @ Q
        F = F + F @ Q                                # sum_{p<16} (-Ad)^p

    # ---- Nm = Fd Ao (strictly block-lower) ; (I+Nm)^{-1} = (I-Nm)(I+Nm^2) ----
    Ao = mx.where(bd, 0.0, A5).reshape(m0 * _NB, _BB, _C)
    Nm = (F @ Ao).reshape(m0, _C, _C)
    eyec = mx.eye(_C, dtype=f32)
    M2 = Nm @ Nm + eyec
    Inv = M2 - Nm @ M2

    # ---- solve both right-hand sides: delta = U - W S0^T ----
    Rv = (vc * bc[..., None]).reshape(m0 * _NB, _BB, Dv)
    Rk = (kc * (bc * G)[..., None]).reshape(m0 * _NB, _BB, Dk)
    U = Inv @ (F @ Rv).reshape(m0, _C, Dv)
    Wm = Inv @ (F @ Rk).reshape(m0, _C, Dk)

    # ---- output maps (causal mask includes the diagonal) ----
    Psi = Tm @ U
    Phi = (qc * G[..., None]).reshape(m0, _C, Dk) - Tm @ Wm

    # ---- serial 128x128 carry over chunks ----
    U5 = U.reshape(HB, rep, N, _C, Dv)
    W5 = Wm.reshape(HB, rep, N, _C, Dk)
    S = state.astype(f32).reshape(HB, rep, Dv, Dk)
    starts = []
    for n in range(N):
        starts.append(S)
        d = (U5[:, :, n] - W5[:, :, n] @ S.swapaxes(-1, -2)) * a[:, :, n][..., None]
        S = S * Gc[:, :, n][..., None] + d.swapaxes(-1, -2) @ kc[:, 0, n][:, None]
    state_out = S.reshape(B, Hv, Dv, Dk)

    S0 = mx.stack(starts, axis=2).reshape(m0, Dv, Dk)
    y = mx.addmm(Psi, Phi, S0.swapaxes(1, 2))

    y = y.reshape(HB, rep, N * _C, Dv)
    if p:
        y = y[:, :, :T, :]
    y = y.reshape(B, Hk, rep, T, Dv).transpose(0, 3, 1, 2, 4).reshape(B, T, Hv, Dv)
    return y.astype(mx.bfloat16), state_out


_COMPILED = mx.compile(_impl)


# EVOLVE-BLOCK-START
def gdn_chunk(q, k, v, g, beta, state):
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    if (T + _C - 1) // _C <= 128:
        return _COMPILED(q, k, v, g, beta, state)
    return _impl(q, k, v, g, beta, state)
# EVOLVE-BLOCK-END
