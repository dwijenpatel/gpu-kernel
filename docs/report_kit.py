"""Shared design system for this project's single-page reports.

Everything visual lives here so a second report matches the first without
copying anything: the palette, the stylesheet, the hand-authored SVG chart
primitives, the hover-definition machinery, and a Report builder that keeps
the markup balanced.

What does NOT belong here is data loading or findings. A report module
loads its own telemetry, then describes the page:

    from report_kit import Report, C, hbars

    r = Report(title="...", eyebrow="...", headline="...")
    r.lede("<p class='claim'>...</p>")
    with r.grid("g-2"):
        with r.panel("The machine, measured"):
            r.kv([("Sustained read bandwidth", "120.5 GB/s")])
            r.callout("Decode sits ~40x below the ridge.")
    r.write("docs/out.html")

Prose passed to r.add()/panel bodies is annotated against the glossary
automatically; SVG and script fragments are passed through untouched.
Extend the vocabulary per report with Report(gloss={"term": "definition"}).
"""

import html
import re

GLOSS_SRC = '''
instruction set|The vocabulary of operations a processor actually executes, and the encoding of each one. NVIDIA documents theirs; Apple does not publish the GPU equivalent, so nobody outside Apple can see what a compiled kernel really became.
reverse engineering|Recovering how undocumented hardware behaves by probing it: timing microbenchmarks, diffing compiler output, or intercepting what the official driver sends the chip. It is how essentially all public knowledge of Apple GPUs was obtained.
oracle|A system you cannot read the internals of, but can ask questions of by running experiments and observing results. The stance this project takes toward the GPU.
roofline|The hard ceiling a piece of code can reach on given hardware: it either runs out of memory bandwidth or runs out of arithmetic. Scoring an operation as a % of its roofline says how much of the machine it is actually using. 90% means there is almost nothing left to win.
ridge point|The arithmetic intensity (FLOPs per byte moved) at which a chip stops being limited by memory and starts being limited by compute. Below it, feed the machine faster; above it, do the math faster.
arithmetic intensity|How many calculations you do per byte you fetch. Low intensity = bandwidth-bound; high = compute-bound.
decode|Generating tokens one at a time, each depending on the last. Barely any arithmetic per byte read, so it is limited by memory bandwidth: the model's weights get re-read for every single token.
prefill|Processing the entire prompt at once, before generation starts. Highly parallel and arithmetic-heavy, so it is limited by compute rather than bandwidth. This is what determines how long you wait for the first word.
time-to-first-token|How long a user waits after hitting enter before anything appears. Dominated by prefill, and the metric agentic coding tools live or die on.
KV cache|Attention needs every earlier token's keys and values. Rather than recompute them each step they are cached. It grows linearly with conversation length and quickly dominates memory traffic during decode.
hd|Short for head_dim: the width of a single attention head, in numbers. A model splits attention across many heads and this is how wide each one is. MLX's attention throughput swings by more than 50 percentage points depending on this one value, which is why the sweeps isolate it.
H|The number of query heads in an attention layer. Prefill attention cost scales with this number, which is why it matters more than the key/value head count for how long you wait for the first token.
KVH|The number of key/value heads. Having fewer of these than query heads means several queries share one set of keys and values, which shrinks the KV cache substantially. H divided by KVH is the sharing ratio.
fp16|16-bit floating point: half the memory and roughly twice the arithmetic throughput of 32-bit, at reduced precision. The normal working format for inference on this hardware.
int8|8-bit integers. On the M5 the matrix units run int8 faster than fp16 (18.6 versus 15.4 TFLOPS), which inverts the usual assumption that half-precision floats are the fast path.
head dimension|The width of one attention head. A model splits attention across many heads; this is how wide each one is. MLX's attention speed swings by more than 50 percentage points depending on this single number.
GQA|Grouped-Query Attention: several query heads share one set of keys and values, shrinking the KV cache several-fold. Standard in modern models.
MoE|Mixture of Experts: the feed-forward layer is split into many "experts" and each token is routed to only a few of them. That buys large-model quality at small-model compute, but each token still drags its own experts' weights out of memory.
sdpa|Scaled dot-product attention, the core attention computation. MLX ships a hand-tuned version; this project's main finding is that it is far weaker at some head dimensions than others.
GEMM|A matrix-matrix multiply. The workhorse operation of machine learning, and the one Apple has clearly optimized hardest.
GEMV|Matrix-vector multiply: the special case a matrix-multiply collapses to when generating one token at a time. Same weights read, far less arithmetic, so it is bandwidth-bound.
Neural Accelerator|Dedicated matrix-multiply units inside each M5 GPU core, new to this chip generation. Measured here at 15.4 TFLOPS fp16 against 6.1 for the general-purpose shader units. Not the Apple Neural Engine, which MLX cannot reach.
ALU|The GPU's general-purpose arithmetic units, as opposed to dedicated matrix hardware.
gather|Reading memory at scattered, unpredictable addresses. The hardware still moves a whole cache line to serve a few useful bytes, so throughput collapses. 7.4 GB/s here versus 120 for sequential reads.
dispatch|Handing one kernel to the GPU. Each dispatch costs a fixed ~2.9 microseconds of CPU-side setup no matter how little work it does, so a layer built from many tiny operations pays mostly overhead.
kernel|A small program that runs on the GPU, executed by thousands of threads simultaneously.
launch|The fixed cost of dispatching an operation, as opposed to the work it does. A launch fraction of 0.77 means 77% overhead. The fix is to merge that operation with its neighbors, not to write a faster one.
dependent-chain|Timing operations back-to-back so each consumes the previous one's output, the way real decoding runs. Timing them independently lets the GPU overlap them and hide per-call latency, which is how this project first overestimated its own opportunity by 20 to 65 points.
sigma|Relative standard error: how much a measurement wobbles between repeats. Below about 1% is trustworthy. A speedup smaller than the noise is not a speedup.
winner|Pick the best of many noisy trials and you mostly select the luckiest noise rather than the best candidate. Re-measuring the apparent winner independently is the only defense.
MLX|Apple's open-source array and machine-learning framework, built around unified memory, with its own hand-written Metal GPU kernels. Mlx-lm is the language-model serving layer on top of it.
Metal|Apple's GPU programming API and shading language. Roughly the equivalent of CUDA on NVIDIA hardware.
unified memory|On Apple Silicon the CPU and GPU share one pool of physical RAM, so there are no copies between them. They also compete for the same bandwidth and the same capacity.
wired|Memory that cannot be paged out to disk. GPU buffers are wired, and exceeding the budget forces eviction churn that panicked my machine's kernel twice in one day.
strided|A window into a larger array whose elements are not laid out back-to-back. Demanding contiguous input forces a full copy, which is how a fast kernel turned into a 2x slowdown in real serving.
quantiz|Storing weights with fewer bits plus scale factors. At 4 bits a 30-billion-parameter model fits in about 16 GB instead of 60, at some cost in accuracy.
token|The unit a language model reads and writes. Roughly a word fragment.
context|How many tokens the model is attending over. Longer context means a bigger KV cache and more attention work per token.
evolutionary|An LLM proposes edits to a program; every candidate is measured; the best survive and get mutated further. Here the programs are GPU kernels and the fitness is measured speed against a verified-correct reference.
seed|The hand-written starting kernel that the search begins from and must beat.
champion|The best candidate a search produced, after independent re-verification.
holdout|Shapes and inputs the search never optimized against, used to check that a champion generalizes instead of overfitting.
bit-identical|Producing byte-for-byte the same output. Evidence that a kernel is correct, not merely fast.
lm_head|The final layer, projecting the model's hidden state across the whole vocabulary to choose the next token.
rope|Rotary position embedding: encodes where a token sits in the sequence by rotating pairs of numbers in its query and key.
rms_norm|A normalization step applied between layers to keep activations well-scaled.
swiglu|The gated activation function inside a feed-forward layer.
router|The small network deciding which experts each token is sent to in a Mixture-of-Experts model.
gather_qmm|MLX's fused operation that fetches each token's chosen expert weights and multiplies in one go. The Mixture-of-Experts workhorse.
quantized_matmul|MLX's matrix multiply that reads 4-bit weights directly, unpacking them inside the kernel.
kernel panic|A crash inside the operating-system kernel, here in Apple's GPU driver. It takes the whole machine down rather than just the offending program.
TFLOPS|Trillions of floating-point operations per second: a measure of raw arithmetic throughput.
Iron Law|A classic identity from processor design: time = instructions x cycles-per-instruction x seconds-per-cycle. Its point is that performance is a product of terms measured in TIME, so any metric that has divided time out (like a percentage of peak) cannot on its own tell you what an optimization is worth.
bandwidth|How fast data moves between memory and the processor, in gigabytes per second. The binding constraint for token generation.
'''

import csv
import collections
import sys
import html
import json
import re
import os
import statistics
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)   # so audit/ and harness/ import when run from docs/
TEL = os.path.join(ROOT, "telemetry")
OUT = os.path.join(ROOT, "docs", "results.html")


C = dict(champ="#f2ede2", held="#4ADE9C", amber="#E8B84B", bad="#F2705F",
         purple="#B48CFF", seed="#55677A", dim="#9c968a", line="#33322b")


# --------------------------------------------------------------- terminology

GLOSS = {}
for _l in GLOSS_SRC.strip().splitlines():
    _k, _v = _l.split("|", 1)
    GLOSS[_k.strip()] = _v.strip()

# Longest first so "head dimension" wins over "dimension", etc.
_TERMS = sorted(GLOSS, key=len, reverse=True)
_ALIAS = {"roofline": ["roofline", "rooflines"],
          "head dimension": ["head dimension", "head dimensions"],
          "hd": ["hd", "head_dim"],
          "H": ["H"], "KVH": ["KVH"],
          "fp16": ["fp16", "FP16", "half-precision"],
          "int8": ["int8", "INT8"],
          "time-to-first-token": ["time-to-first-token", "time to first token", "TTFT"],
          "Neural Accelerator": ["Neural Accelerator", "Neural Accelerators", "NA ceiling"],
          "winner": ["winner\u2019s curse", "winner's curse"],
          "quantiz": ["quantized", "quantised", "quantization"],
          "dependent-chain": ["dependent-chain", "dependent chain"],
          "sigma": ["sigma", "\u03c3"],
          "launch": ["launch fraction", "launch-bound", "launches"],
          "wired": ["wired-memory", "wired memory", "wired"],
          "strided": ["strided", "contiguous"],
          "evolutionary": ["evolutionary", "evolutionary loop", "evolutionary search"],
          "bit-identical": ["bit-identical", "bit-determinism"],
          "gather": ["gather floor", "Scattered reads", "scattered reads"],
          "context": ["context length", "context"],
          "champion": ["champion"], "seed": ["seed"], "kernel panic": ["kernel panics", "kernel panic"]}


def _pats_for(gloss):
    """(alias, term) pairs, longest alias first so specific beats generic."""
    out = []
    for t in sorted(gloss, key=len, reverse=True):
        for a in _ALIAS.get(t, [t]):
            out.append((a, t))
    return sorted(out, key=lambda r: -len(r[0]))


# The active vocabulary. A Report swaps this in on construction so a follow-up
# page can add its own terms without touching the shared glossary.
_ACTIVE = {"gloss": GLOSS, "pats": _pats_for(GLOSS)}


def use_glossary(extra=None):
    g = dict(GLOSS)
    g.update(extra or {})
    _ACTIVE["gloss"], _ACTIVE["pats"] = g, _pats_for(g)
    return g


def _wrap_text(txt, seen):
    """Annotate the first occurrence of each term in a bare text run.

    Matches are collected against the ORIGINAL string and spliced in one
    pass. Searching the string as it is mutated lets a later term match
    inside an already-inserted data-def attribute and shred the tag —
    which is how "black box to decode" once rendered as
    `black box to token.">decode`.
    """
    gloss, pats = _ACTIVE["gloss"], _ACTIVE["pats"]
    hits = []
    for alias, term in pats:
        if term in seen:
            continue
        m = re.search(r"(?<![\w-])" + re.escape(alias) + r"(?![\w-])", txt,
                      re.I if alias.islower() else 0)
        if not m:
            continue
        if any(m.start() < e and s_ < m.end() for s_, e, _ in hits):
            continue                      # overlaps a term already claimed here
        hits.append((m.start(), m.end(), term))
        seen.add(term)
    if not hits:
        return txt
    out, prev = [], 0
    for a, b, term in sorted(hits):
        out.append(txt[prev:a])
        out.append(f'<span class="t" tabindex="0" data-def="{esc(gloss[term])}">'
                   + txt[a:b] + "</span>")
        prev = b
    out.append(txt[prev:])
    return "".join(out)


def annotate(frag, seen):
    """Wrap glossary terms, skipping anything inside a tag."""
    out, i = [], 0
    for m in re.finditer(r"<[^>]*>", frag):
        out.append(_wrap_text(frag[i:m.start()], seen))
        out.append(m.group(0))
        i = m.end()
    out.append(_wrap_text(frag[i:], seen))
    return "".join(out)


def dref(label):
    """Definitions for an SVG label. Chart labels routinely pack two terms
    ("lm_head · GEMV", "sdpa decode · hd=128") and the element can only
    carry one tooltip, so return up to two, each named."""
    gloss, pats = _ACTIVE["gloss"], _ACTIVE["pats"]
    hits, spans = [], []
    for alias, term in pats:
        if term in [t for t, _ in hits]:
            continue
        m = re.search(r"(?<![\w-])" + re.escape(alias) + r"(?![\w-])", label, re.I)
        if not m or any(m.start() < e and s_ < m.end() for s_, e in spans):
            continue
        spans.append((m.start(), m.end()))
        hits.append((term, m.start()))
        if len(hits) == 2:
            break
    if not hits:
        return None
    hits.sort(key=lambda r: r[1])
    return "<br><br>".join(f"<b>{esc(t)}</b>: {esc(gloss[t])}"
                           for t, _ in hits)


# ------------------------------------------------------------------- svg bits

def esc(s):
    return html.escape(str(s), quote=True)



def _dattr(label):
    """class/data-def attributes for an SVG <text> label carrying jargon."""
    d = dref(label)
    return f' class="t" tabindex="0" data-def="{d}"' if d else ""


def hbars(items, width=1180, rowh=27, pad_l=310, vmax=110, ref=None, unit="%",
          title_unit="% of roofline", aria="percent of roofline", vlab=True,
          axis_note=None):
    """Horizontal bars. items: (label, value, colour, note).

    Values are % of roofline by default. A chart of seconds or of percentage
    points must say so: pass unit (tick suffix), title_unit (tooltip suffix),
    aria, and axis_note, and set vlab=False when the note already carries the
    value. The ticks once read "0%..75%" over bars that were seconds."""
    h = rowh * len(items) + 34
    x0, x1 = pad_l, width - 165
    sx = lambda v: x0 + (x1 - x0) * min(v, vmax) / vmax   # noqa: E731
    p = [f'<svg viewBox="0 0 {width} {h}" role="img" aria-label="{esc(aria)}">']
    step = 25 if vmax > 60 else (10 if vmax > 25 else 5)
    for g in range(0, int(vmax) + 1, step):
        p.append(f'<line x1="{sx(g):.1f}" y1="18" x2="{sx(g):.1f}" y2="{h-16}" '
                 f'class="grid"/>')
        p.append(f'<text x="{sx(g):.1f}" y="12" class="tick" '
                 f'text-anchor="middle">{g}{unit}</text>')
    if ref:
        p.append(f'<line x1="{sx(ref):.1f}" y1="18" x2="{sx(ref):.1f}" y2="{h-16}" '
                 f'stroke="{C["held"]}" stroke-width="1.4" stroke-dasharray="3 5" '
                 f'opacity=".55"/>')
    for i, (lab, val, col, note) in enumerate(items):
        y = 24 + i * rowh
        da = dref(lab)
        cls = "rowlab t" if da else "rowlab"
        extra = f' tabindex="0" data-def="{da}"' if da else ""
        p.append(f'<text x="{x0-10}" y="{y+11}" class="{cls}"{extra} '
                 f'text-anchor="end">{esc(lab)}</text>')
        w = max(sx(val) - x0, 1)
        p.append(f'<rect x="{x0}" y="{y}" width="{w:.1f}" height="15" rx="2" '
                 f'fill="{col}"><title>{esc(lab)}: {val:.1f}{title_unit}</title></rect>')
        p.append(f'<text x="{sx(val)+8:.1f}" y="{y+11.5}" class="vlabm" '
                 f'fill="{col}">{f"{val:.0f}%" if vlab else ""}</text>')
        if note:
            p.append(f'<text x="{x1+62}" y="{y+11.5}" class="barnote">{esc(note)}</text>')
    if axis_note:
        p.append(f'<text x="{x0}" y="{h-3}" class="tick">{esc(axis_note)}</text>')
    p.append("</svg>")
    return "".join(p)


def linechart(series, xs, width=540, height=300, ymax=100, xlab="", ylab=""):
    """series: list of (name, colour, [y...]). Direct-labeled at the end."""
    l, r, t, b = 44, 86, 18, 40
    sx = lambda i: l + (width - l - r) * i / max(len(xs) - 1, 1)   # noqa: E731
    sy = lambda v: height - b - (height - b - t) * v / ymax        # noqa: E731
    p = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(ylab)}">']
    if ylab:
        p.append(f'<text x="{l}" y="9" class="tick">{esc(ylab)}</text>')
    for g in range(0, ymax + 1, 25):
        p.append(f'<line x1="{l}" y1="{sy(g):.1f}" x2="{width-r}" y2="{sy(g):.1f}" '
                 f'class="grid"/>')
        p.append(f'<text x="{l-8}" y="{sy(g)+4:.1f}" class="tick" '
                 f'text-anchor="end">{g}%</text>')
    for i, x in enumerate(xs):
        da = dref(str(x))
        cls = "tick t" if da else "tick"
        extra = f' tabindex="0" data-def="{da}"' if da else ""
        p.append(f'<text x="{sx(i):.1f}" y="{height-b+18}" class="{cls}"{extra} '
                 f'text-anchor="middle">{esc(x)}</text>')
    for name, col, ys in series:
        pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(ys))
        p.append(f'<polyline points="{pts}" fill="none" stroke="{col}" '
                 f'stroke-width="2"/>')
        for i, v in enumerate(ys):
            p.append(f'<circle cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="4" fill="{col}" '
                     f'stroke="#1c1b15" stroke-width="2"><title>{esc(name)} '
                     f'{esc(xs[i])}: {v:.1f}%</title></circle>')
        p.append(f'<text x="{width-r+8}" y="{sy(ys[-1])+4:.1f}" class="endlab" '
                 f'fill="{col}">{esc(name)}</text>')
    p.append(f'<text x="{l}" y="{height-4}" class="tick">{esc(xlab)}</text>')
    p.append("</svg>")
    return "".join(p)


def groupbars(groups, series, width=540, height=300, ymax=120, note="", ylab=""):
    """groups: [label]; series: [(name, colour, [v per group])]."""
    l, r, t, b = 44, 16, 18, 52
    gw = (width - l - r) / len(groups)
    bw = min(26, (gw - 14) / len(series))
    sy = lambda v: height - b - (height - b - t) * min(v, ymax) / ymax  # noqa: E731
    p = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(ylab) or "grouped bars"}">']
    if ylab:
        p.append(f'<text x="{l}" y="9" class="tick">{esc(ylab)}</text>')
    for g in range(0, ymax + 1, 30):
        p.append(f'<line x1="{l}" y1="{sy(g):.1f}" x2="{width-r}" y2="{sy(g):.1f}" '
                 f'class="grid"/><text x="{l-8}" y="{sy(g)+4:.1f}" class="tick" '
                 f'text-anchor="end">{g}%</text>')
    p.append(f'<line x1="{l}" y1="{sy(100):.1f}" x2="{width-r}" y2="{sy(100):.1f}" '
             f'stroke="{C["held"]}" stroke-width="1.2" stroke-dasharray="3 5" '
             f'opacity=".5"/>')
    for gi, gl in enumerate(groups):
        cx = l + gw * (gi + 0.5)
        for si, (name, col, vals) in enumerate(series):
            v = vals[gi]
            x = cx - (len(series) * (bw + 2)) / 2 + si * (bw + 2)
            p.append(f'<rect x="{x:.1f}" y="{sy(v):.1f}" width="{bw:.1f}" '
                     f'height="{height-b-sy(v):.1f}" rx="2" fill="{col}">'
                     f'<title>{esc(name)} · {esc(gl)}: {v:.1f}%</title></rect>')
            p.append(f'<text x="{x+bw/2:.1f}" y="{sy(v)-5:.1f}" class="barlab" '
                     f'fill="{col}" text-anchor="middle">{v:.0f}</text>')
        dg = dref(str(gl))
        clsg = "tick t" if dg else "tick"
        exg = f' tabindex="0" data-def="{dg}"' if dg else ""
        p.append(f'<text x="{cx:.1f}" y="{height-b+18}" class="{clsg}"{exg} '
                 f'text-anchor="middle">{esc(gl)}</text>')
    if note:
        p.append(f'<text x="{l}" y="{height-8}" class="barnote">{esc(note)}</text>')
    p.append("</svg>")
    return "".join(p)



def stackbar(rows, width=1100, rowh=76):
    """100%-stacked composition bars. rows: (phase, total_label, [(seg, secs, col)]).
    Each row is normalized to its own width because the two phases differ by
    three orders of magnitude in absolute time — comparing their SHAPES is the
    point, so the absolute total is printed rather than encoded."""
    h = rowh * len(rows) + 16
    x0, x1 = 16, width - 150
    p = [f'<svg viewBox="0 0 {width} {h}" role="img" aria-label="phase time composition">']
    for i, (phase, total, segs) in enumerate(rows):
        y = 22 + i * rowh
        tot = sum(v for _, v, _ in segs)
        dp = dref(phase)
        clsp = "rowlab t" if dp else "rowlab"
        exp_ = f' tabindex="0" data-def="{dp}"' if dp else ""
        p.append(f'<text x="{x0}" y="{y-6}" class="{clsp}"{exp_}>{esc(phase)}</text>')
        p.append(f'<text x="{x1+12}" y="{y+21}" class="vlabm" fill="#f2ede2">{esc(total)}</text>')
        cx = x0
        for lab, v, col in segs:
            w = (x1 - x0) * v / tot
            p.append(f'<rect x="{cx:.1f}" y="{y}" width="{max(w-2,1):.1f}" height="30" '
                     f'rx="2" fill="{col}"><title>{esc(lab)}: {100*v/tot:.0f}% of '
                     f'{esc(total)}</title></rect>')
            if w > 62:
                p.append(f'<text x="{cx+w/2-1:.1f}" y="{y+19}" class="segl" '
                         f'text-anchor="middle">{100*v/tot:.0f}%</text>')
            dl = dref(lab)
            clsl = "barnote t" if dl else "barnote"
            exl = f' tabindex="0" data-def="{dl}"' if dl else ""
            p.append(f'<text x="{cx:.1f}" y="{y+45}" class="{clsl}"{exl}>{esc(lab)}</text>')
            cx += w
    p.append("</svg>")
    return "".join(p)


CSS = """
:root{--ink:#14140f;--panel:#1c1b15;--line:#33322b;--text:#e6e1d7;--dim:#9c968a;
--held:#4ADE9C;--champ:#f2ede2;--amber:#E8B84B;--bad:#F2705F;--purple:#B48CFF;
--mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;
--sans:-apple-system,system-ui,"Segoe UI",Roboto,sans-serif}
*{box-sizing:border-box}
body{margin:0;background:var(--ink);color:var(--text);font:15px/1.55 var(--sans)}
.wrap{max-width:1160px;margin:0 auto;padding:34px 22px 80px}
.eyebrow{font:600 11px/1 var(--mono);letter-spacing:.14em;text-transform:uppercase;color:var(--dim)}
h1{font:700 30px/1.15 var(--mono);letter-spacing:-.02em;margin:12px 0 0;color:#f2ede2;text-wrap:balance}
/* Full-bleed lede in two columns. CSS multi-column rather than a grid: with three
   paragraphs a 2-up grid leaves a ragged hole in the second row, whereas multicol
   reflows the text and balances the two column heights automatically. */
.lede{column-count:2;column-gap:38px;margin:36px 0 34px;padding:26px 0;
border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
@media(max-width:900px){.lede{column-count:1}}
.claim{max-width:none;margin:0 0 13px;font-size:14.5px;line-height:1.62}
.claim:last-child{margin-bottom:0}
.status{font:12px var(--mono);color:var(--dim);margin-top:2px}
.grid{display:grid;gap:14px;margin-top:14px}
.g-2{grid-template-columns:1fr 1fr}.g-3{grid-template-columns:repeat(3,1fr)}
.g-4{grid-template-columns:repeat(4,1fr)}.g-low{grid-template-columns:7fr 5fr}
@media(max-width:900px){.g-2,.g-3,.g-4,.g-low{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:3px;padding:18px 20px}
.panel h2{font:600 12px/1 var(--mono);letter-spacing:.12em;text-transform:uppercase;
color:var(--dim);margin:0 0 14px}
.vnum{font:700 42px/1 var(--mono);letter-spacing:-.03em;font-variant-numeric:tabular-nums}
.vnum.held{color:var(--held)}.vnum.bad{color:var(--bad)}.vnum.amber{color:var(--amber)}
.vnum.champ{color:var(--champ)}
.vs{color:var(--dim);font:12px var(--mono);margin-top:6px;line-height:1.5}
svg{width:100%;height:auto;display:block}
line.grid{stroke:var(--line);stroke-width:1}
.tick{fill:var(--dim);font:10px var(--mono)}
.rowlab{fill:var(--text);font:11.5px var(--mono)}
.vlabm{font:700 11px var(--mono)}
.barnote{fill:var(--dim);font:10px var(--mono)}
.barlab{font:600 10px var(--mono)}
.segl{fill:#14140f;font:700 11px var(--mono)}
.ironlaw{font:13px/1.7 var(--mono);color:#f2ede2;background:rgba(230,225,215,.06);border-left:3px solid var(--dim);padding:12px 16px;margin:14px 0 0}
.ironlaw i{color:var(--dim);font-style:normal;font-size:12px;display:block;margin-top:7px}
.endlab{font:600 11px var(--mono)}
.legend{display:flex;gap:16px;font:11px var(--mono);color:var(--dim);margin-top:10px;flex-wrap:wrap}
.sw{display:inline-block;width:10px;height:10px;margin-right:6px;vertical-align:-1px;border-radius:2px}
.kv{display:flex;justify-content:space-between;gap:12px;border-bottom:1px solid var(--line);padding:7px 0;font-size:13px}
.kv span{color:var(--dim)}.kv b{font:600 13px var(--mono);color:#f2ede2}
table{width:100%;border-collapse:collapse;font-size:13px}
td,th{padding:8px 8px 8px 0;border-bottom:1px solid var(--line);vertical-align:top;text-align:left}
th{font:600 10px var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--dim)}
.mono{font-family:var(--mono)}.dim{color:var(--dim)}.small{font-size:12px}
.chip{font:700 10px/1 var(--mono);letter-spacing:.06em;padding:4px 7px;border-radius:2px;white-space:nowrap}
.chip.ok{color:var(--held);border:1px solid var(--held)}
.chip.bad{color:var(--bad);border:1px solid var(--bad)}
.chip.warn{color:var(--amber);border:1px solid var(--amber)}
.callout{border-left:3px solid var(--dim);padding:10px 14px;background:rgba(230,225,215,.045);margin-top:14px;font-size:13px}
.callout.warn{border-left-color:var(--amber);background:rgba(232,184,75,.05)}
.callout.bad{border-left-color:var(--bad);background:rgba(242,112,95,.05)}
.ctx p{margin:0 0 10px;max-width:64ch;font-size:14px}.ctx p:last-child{margin-bottom:0}
.ctx b{color:#f2ede2}
.les{display:grid;grid-template-columns:1fr 1fr;gap:0 26px}
@media(max-width:900px){.les{grid-template-columns:1fr}}
.le{border-top:1px solid var(--line);padding:13px 0}
.le .h{font:600 13px/1.4 var(--mono);color:var(--amber);margin-bottom:5px}
.le .b{font-size:13px;color:var(--text)}
.le .f{font-size:12.5px;color:var(--dim);margin-top:5px;border-left:2px solid var(--line);
padding-left:10px}
.nw{border-top:1px solid var(--line);padding:12px 0}
.nw:first-of-type{border-top:none;padding-top:0}
.nw .h{font:600 13px/1.4 var(--mono);color:var(--amber);margin-bottom:4px}
.nw .b{font-size:13px;color:var(--text)}

.t{border-bottom:1px dotted rgba(156,150,138,.8);cursor:help;transition:color .12s,border-color .12s}
.t:hover,.t:focus-visible{color:#f2ede2;border-bottom-color:var(--amber);outline:none}
text.t{border:none;text-decoration:underline dotted rgba(156,150,138,.6);text-underline-offset:3px}
text.t:hover{fill:#f2ede2}
#tip{position:fixed;z-index:99;max-width:340px;background:#0f0e0a;border:1px solid var(--dim);
border-radius:4px;padding:11px 13px;font:13px/1.55 var(--sans);color:var(--text);
box-shadow:0 10px 30px rgba(0,0,0,.75);opacity:0;visibility:hidden;transition:opacity .12s;
pointer-events:none;text-transform:none;letter-spacing:normal}
#tip.on{opacity:1;visibility:visible}
#tip b{font:600 12.5px var(--mono);color:var(--amber)}
.hint{font:11.5px var(--mono);color:var(--dim);margin-top:10px}
.hint span{border-bottom:1px dotted rgba(156,150,138,.8)}
.how{font:11.5px/1.5 var(--mono);color:var(--dim);margin:-6px 0 10px;max-width:90ch}
a{color:inherit;text-decoration:none;border-bottom:1px solid var(--dim)}
a:hover{border-bottom-color:var(--amber)}
.backlink{display:inline-block;margin-bottom:12px;color:var(--dim);text-decoration:none;
border-bottom:1px solid var(--line)}
.backlink:hover{color:var(--champ);border-bottom-color:var(--champ)}
footer{display:block;margin-top:26px;color:var(--dim);font:11.5px var(--mono);line-height:1.7}
"""


TIPJS = ('<div id="tip" role="tooltip"></div><script>(function(){var tip=document.getElementById("tip"),cur=null;function show(el){var d=el.getAttribute("data-def");if(!d)return;cur=el;var lab=el.getAttribute("data-term")||el.textContent.trim();tip.innerHTML=(d.slice(0,3)==="<b>"?"":"<b>"+lab+"</b>: ")+d;tip.classList.add("on");var r=el.getBoundingClientRect(),t=tip.getBoundingClientRect();var x=r.left+r.width/2-t.width/2;x=Math.max(10,Math.min(x,window.innerWidth-t.width-10));var y=r.bottom+9;if(y+t.height>window.innerHeight-10){y=r.top-t.height-9;}tip.style.left=x+"px";tip.style.top=Math.max(8,y)+"px";}function hide(){tip.classList.remove("on");cur=null;}document.querySelectorAll("[data-def]").forEach(function(el){el.removeAttribute("title");el.addEventListener("mouseenter",function(){show(el)});el.addEventListener("mouseleave",hide);el.addEventListener("focus",function(){show(el)});el.addEventListener("blur",hide);el.addEventListener("click",function(e){e.stopPropagation();cur===el?hide():show(el)});});document.addEventListener("click",hide);window.addEventListener("scroll",hide,{passive:true});document.addEventListener("keydown",function(e){if(e.key==="Escape")hide()});})();</script>')



# ---------------------------------------------------------------- page builder

class Report:
    """Accumulates a page. Prose is glossary-annotated; SVG and script are not.

    Grids and panels are context managers so a report cannot emit an
    unbalanced <div>: the earlier version of this page tracked closing tags
    by hand inside string literals, and a dropped quote there was a silent
    corruption rather than an error.
    """

    def __init__(self, title, eyebrow, headline, gloss=None, favicon=None):
        self.title, self.eyebrow, self.headline = title, eyebrow, headline
        self.gloss = use_glossary(gloss)
        self.seen = set()
        self.parts = []
        self._open = []

    # -- primitives ---------------------------------------------------------
    def raw(self, frag):
        """Emit untouched. Use for SVG, script, or anything pre-escaped."""
        self.parts.append(frag)
        return self

    def add(self, frag):
        """Emit prose, annotating the first occurrence of each glossary term."""
        self.parts.append(annotate(frag, self.seen))
        return self

    # -- structure ----------------------------------------------------------
    def _enter(self, tag):
        self._open.append(tag)

    def _exit(self, tag):
        if not self._open or self._open[-1] != tag:
            raise RuntimeError(f"unbalanced {tag}: open stack {self._open}")
        self._open.pop()
        self.parts.append("</div>")

    def grid(self, cls=""):
        return _Block(self, f'<div class="grid {cls}">'.replace(" \"", "\""), "grid")

    def panel(self, heading=None, cls=""):
        open_tag = f'<div class="panel {cls}">'.replace(" \"", "\"")
        if heading:
            open_tag += f"<h2>{heading}</h2>"
        return _Block(self, open_tag, "panel", reset=True)

    # -- content ------------------------------------------------------------
    def lede(self, *paragraphs):
        self.raw('<div class="lede">')
        for p in paragraphs:
            self.add(p if p.startswith("<p") else f'<p class="claim">{p}</p>')
        self.raw("</div>")
        return self

    def status(self, text):
        return self.raw(f'<div class="status mono">{text}</div>')

    def hero(self, heading, value, note, tone="champ"):
        """A single large number with its caveat underneath."""
        with self.panel(heading):
            self.raw(f'<div class="vnum {tone}">{value}</div>')
            self.add(f'<div class="vs">{note}</div>')
        return self

    def kv(self, rows):
        for k, v in rows:
            self.add(f'<div class="kv"><span>{k}</span><b>{v}</b></div>')
        return self

    def callout(self, body, kind=""):
        cls = f"callout {kind}".strip()
        return self.add(f'<div class="{cls}">{body}</div>')

    def legend(self, items, note=None):
        out = ['<div class="legend">']
        for colour, label in items:
            out.append(f'<span><span class="sw" style="background:{colour}">'
                       f"</span>{label}</span>")
        if note:
            out.append(f'<span class="dim">{note}</span>')
        out.append("</div>")
        return self.add("".join(out))

    def table(self, headers, rows):
        out = ["<table><tr>"] + [f"<th>{h}</th>" for h in headers] + ["</tr>"]
        for r in rows:
            out.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
        out.append("</table>")
        return self.add("".join(out))

    def blocks(self, items, cls="nw", two_col=False):
        """Heading/body cards. `nw` for findings, `le` for lessons (which take
        an optional third field rendered as an indented consequence)."""
        if two_col:
            self.raw('<div class="les">')
        for item in items:
            head, body, *rest = item
            self.add(f'<div class="{cls}"><div class="h">{head}</div>'
                     f'<div class="b">{body}</div>'
                     + (f'<div class="f">{rest[0]}</div>' if rest else "")
                     + "</div>")
        if two_col:
            self.raw("</div>")
        return self

    def ironlaw(self, statement, attribution):
        return self.add(f'<div class="ironlaw">{statement}'
                        f"<i>{attribution}</i></div>")

    def note(self, text):
        return self.add(f'<div class="vs">{text}</div>')

    def how(self, text):
        """Method line under a chart title: what was measured, how, and what
        a bar or point means."""
        return self.add(f'<div class="how">{text}</div>')

    def footer(self, lines, hint=True, backlink=("/", "← dwijen.com")):
        if backlink:
            lines = [f'<a class="backlink" href="{backlink[0]}">{backlink[1]}</a>'] + list(lines)
        self.add("<footer>" + "<br>".join(lines) + "</footer>")
        if hint:
            self.raw('<div class="hint">Dotted terms carry definitions. Hover, '
                     'tap, or tab to them. <span tabindex="0" data-term="Like this" data-def="Exactly like this. Every dotted term on the page opens a short plain-language definition; they exist so the prose can stay technical without locking anyone out.">Like this.</span></div>')
        return self

    # -- output -------------------------------------------------------------
    def html(self):
        if self._open:
            raise RuntimeError(f"unclosed blocks: {self._open}")
        head = ('<meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                f"<title>{self.title}</title><style>{CSS}</style>")
        top = (f'<div class="wrap"><div class="eyebrow">{self.eyebrow}</div>'
               f"<h1>{self.headline}</h1>")
        return "\n".join([head, top] + self.parts + ["</div>", TIPJS])

    def write(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.html())
        import os
        return f"wrote {path}  ({os.path.getsize(path)/1024:.1f} KB)"


class _Block:
    def __init__(self, report, open_tag, kind, reset=False):
        self.r, self.open_tag, self.kind, self.reset = report, open_tag, kind, reset

    def __enter__(self):
        # A term is re-annotated once per panel: readers land mid-page and
        # should not have to hunt upward for the one definition on the page.
        if self.reset:
            self.r.seen.clear()
        self.r.raw(self.open_tag)
        self.r._enter(self.kind)
        return self.r

    def __exit__(self, *exc):
        if exc[0] is None:
            self.r._exit(self.kind)
        return False


def series(lines, width=1100, height=320, ylab="", xlab="", ymin=None,
           ymax=None, ref=None, ref_label=""):
    """Line chart on an arbitrary y-scale, for values that are not percentages.

    lines: [(name, colour, [(x, y), ...])]. Series are direct-labeled at their
    last point, so identity never depends on colour alone.
    """
    l, r, t, b = 52, 92, 18, 42
    xs = [x for _, _, pts in lines for x, _ in pts]
    ys = [y for _, _, pts in lines for _, y in pts] + ([ref] if ref else [])
    x0, x1 = min(xs), max(xs)
    y0 = ymin if ymin is not None else min(ys)
    y1 = ymax if ymax is not None else max(ys)
    y0, y1 = (y0 - (y1 - y0) * .08), (y1 + (y1 - y0) * .08)
    sx = lambda v: l + (width - l - r) * (v - x0) / max(x1 - x0, 1e-9)  # noqa: E731
    sy = lambda v: height - b - (height - b - t) * (v - y0) / max(y1 - y0, 1e-9)  # noqa: E731
    p = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(ylab)}">']
    for i in range(5):
        g = y0 + (y1 - y0) * i / 4
        p.append(f'<line x1="{l}" y1="{sy(g):.1f}" x2="{width-r}" y2="{sy(g):.1f}" '
                 f'class="grid"/><text x="{l-8}" y="{sy(g)+4:.1f}" class="tick" '
                 f'text-anchor="end">{g:.2f}</text>')
    for i in range(5):
        v = x0 + (x1 - x0) * i / 4
        p.append(f'<text x="{sx(v):.1f}" y="{height-b+18}" class="tick" '
                 f'text-anchor="middle">{v:.0f}</text>')
    if ref is not None:
        p.append(f'<line x1="{l}" y1="{sy(ref):.1f}" x2="{width-r}" y2="{sy(ref):.1f}" '
                 f'stroke="{C["dim"]}" stroke-width="1.4" stroke-dasharray="3 5" '
                 f'opacity=".7"/>')
        if ref_label:
            p.append(f'<text x="{l+6}" y="{sy(ref)-6:.1f}" class="endlab" '
                     f'fill="{C["dim"]}">{esc(ref_label)}</text>')
    for name, col, pts in lines:
        if not pts:
            continue
        d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        p.append(f'<polyline points="{d}" fill="none" stroke="{col}" stroke-width="2"/>')
        lx, ly = pts[-1]
        p.append(f'<circle cx="{sx(lx):.1f}" cy="{sy(ly):.1f}" r="4" fill="{col}" '
                 f'stroke="#1c1b15" stroke-width="2"/>')
        p.append(f'<text x="{sx(lx)+9:.1f}" y="{sy(ly)+4:.1f}" class="endlab" '
                 f'fill="{col}">{esc(name)}</text>')
    p.append(f'<text x="{l}" y="{height-6}" class="tick">{esc(xlab)}</text>')
    p.append("</svg>")
    return "".join(p)


def dots(points, width=1100, height=320, ylab="", xlab="", ref=None,
         ref_label=""):
    """Scatter, for per-candidate outcomes where the shape of the cloud is the
    point. points: [(x, y, colour, title)]."""
    l, r, t, b = 52, 24, 18, 42
    xs = [x for x, _, _, _ in points]
    ys = [y for _, y, _, _ in points] + ([ref] if ref else [])
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    pad = (y1 - y0) * .08
    y0, y1 = y0 - pad, y1 + pad
    sx = lambda v: l + (width - l - r) * (v - x0) / max(x1 - x0, 1e-9)  # noqa: E731
    sy = lambda v: height - b - (height - b - t) * (v - y0) / max(y1 - y0, 1e-9)  # noqa: E731
    p = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(ylab)}">']
    for i in range(5):
        g = y0 + (y1 - y0) * i / 4
        p.append(f'<line x1="{l}" y1="{sy(g):.1f}" x2="{width-r}" y2="{sy(g):.1f}" '
                 f'class="grid"/><text x="{l-8}" y="{sy(g)+4:.1f}" class="tick" '
                 f'text-anchor="end">{g:.2f}</text>')
    for i in range(5):
        v = x0 + (x1 - x0) * i / 4
        p.append(f'<text x="{sx(v):.1f}" y="{height-b+18}" class="tick" '
                 f'text-anchor="middle">{v:.0f}</text>')
    if ref is not None:
        p.append(f'<line x1="{l}" y1="{sy(ref):.1f}" x2="{width-r}" y2="{sy(ref):.1f}" '
                 f'stroke="{C["dim"]}" stroke-width="1.4" stroke-dasharray="3 5" '
                 f'opacity=".7"/>')
        if ref_label:
            p.append(f'<text x="{l+6}" y="{sy(ref)-6:.1f}" class="endlab" '
                     f'fill="{C["dim"]}">{esc(ref_label)}</text>')
    for x, y, col, title in points:
        p.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.6" fill="{col}" '
                 f'fill-opacity=".8" stroke="#1c1b15" stroke-width="1">'
                 f"<title>{esc(title)}</title></circle>")
    p.append(f'<text x="{l}" y="{height-6}" class="tick">{esc(xlab)}</text>')
    p.append("</svg>")
    return "".join(p)


def ascent(cands, bests, events, width=1100, height=340, ymax=None,
           xlab="iteration", ref=1.0, ref_label="parity with the library",
           extra_pts=None, ylab="fitness: speedup vs the shipping kernel (y)"):
    """A campaign in one picture: every candidate as a dot, the running best
    as a staircase, and named jump events flagged where they happened.

    cands:  [(iteration, score)] every evaluated candidate, failures at 0
    bests:  [(iteration, running_best)] staircase vertices
    events: [(iteration, score, label)] annotated jumps
    extra_pts: [(x, y, colour, label)] e.g. a re-verification that failed
    """
    l, r, t, b = 52, 30, 20, 42
    xs = [x for x, _ in cands] or [0, 1]
    ys = [y for _, y in cands] + [ref] + [y for _, y in bests]
    x0, x1 = min(xs), max(xs)
    y0, y1 = 0.0, (ymax if ymax is not None else max(ys) * 1.12)
    sx = lambda v: l + (width - l - r) * (v - x0) / max(x1 - x0, 1e-9)  # noqa: E731
    sy = lambda v: height - b - (height - b - t) * (v - y0) / max(y1 - y0, 1e-9)  # noqa: E731
    p = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="campaign ascent">']
    if ylab:
        p.append(f'<text x="{l}" y="12" class="tick">{esc(ylab)}</text>')
    for i in range(5):
        g = y0 + (y1 - y0) * i / 4
        p.append(f'<line x1="{l}" y1="{sy(g):.1f}" x2="{width-r}" y2="{sy(g):.1f}" '
                 f'class="grid"/><text x="{l-8}" y="{sy(g)+4:.1f}" class="tick" '
                 f'text-anchor="end">{g:.2f}</text>')
    for i in range(5):
        v = x0 + (x1 - x0) * i / 4
        p.append(f'<text x="{sx(v):.1f}" y="{height-b+18}" class="tick" '
                 f'text-anchor="middle">{v:.0f}</text>')
    p.append(f'<line x1="{l}" y1="{sy(ref):.1f}" x2="{width-r}" y2="{sy(ref):.1f}" '
             f'stroke="{C["dim"]}" stroke-width="1.4" stroke-dasharray="3 5" opacity=".7"/>')
    if ref_label:
        p.append(f'<text x="{width-r-4}" y="{sy(ref)-6:.1f}" class="endlab" '
                 f'text-anchor="end" fill="{C["dim"]}">{esc(ref_label)}</text>')
    for x, y in cands:
        col = C["bad"] if y <= 0.001 else C["dim"]
        yy = max(y, 0.0)
        p.append(f'<circle cx="{sx(x):.1f}" cy="{sy(yy):.1f}" r="3.2" fill="{col}" '
                 f'fill-opacity=".65" stroke="#1c1b15" stroke-width="1">'
                 f'<title>iteration {x}: {y:.4f}</title></circle>')
    if bests:
        pts, py = [], None
        for x, y in bests:
            if py is not None:
                pts.append(f"{sx(x):.1f},{sy(py):.1f}")
            pts.append(f"{sx(x):.1f},{sy(y):.1f}")
            py = y
        pts.append(f"{sx(x1):.1f},{sy(py):.1f}")
        p.append(f'<polyline points="{" ".join(pts)}" fill="none" '
                 f'stroke="{C["champ"]}" stroke-width="2.4"/>')
    for ev in (events or []):
        x, y, lab = ev[0], ev[1], ev[2]
        definition = ev[3] if len(ev) > 3 else lab
        # No on-chart text: jump markers carry their explanation in the same
        # hover-definition machinery the prose uses. Larger hit target + halo
        # so they read as interactive.
        p.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="10" '
                 f'fill="{C["champ"]}" fill-opacity=".16"/>')
        p.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="5.5" '
                 f'fill="{C["champ"]}" stroke="#1c1b15" stroke-width="2" '
                 f'style="cursor:pointer" tabindex="0" '
                 f'data-term="{esc(lab)}" data-def="{esc(definition)}"/>')
    for x, y, col, lab in (extra_pts or []):
        # Clamp to the plot: a point past the last iteration once landed at
        # x=1466 in an 1100-wide chart and was never visible.
        px = min(sx(x), width - r)
        near_edge = px > width - r - 80
        p.append(f'<text x="{px:.1f}" y="{sy(y)+5:.1f}" text-anchor="middle" '
                 f'font-size="15" font-weight="700" fill="{col}">✕</text>')
        p.append(f'<text x="{px - 8 if near_edge else px:.1f}" y="{sy(y)+22:.1f}" class="endlab" '
                 f'text-anchor="{"end" if near_edge else "middle"}" fill="{col}">{esc(lab)}</text>')
    p.append(f'<text x="{l}" y="{height-6}" class="tick">{esc(xlab)}</text>')
    p.append("</svg>")
    return "".join(p)
