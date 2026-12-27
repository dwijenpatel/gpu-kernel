# Methodology

How to measure Apple Silicon honestly, and how to tell whether a
framework is close to what the hardware can do.

This is the project's most durable output. The kernels are shape-specific
and will age out; the findings are one chip generation deep. The technique
for getting a number you can bet on transfers to any chip, any framework,
and any op.

**Every rule below is here because breaking it cost us something specific,
and the cost is recorded with the rule.** A methodology document without
the incidents is advice. With them it is evidence.

**Start at section 0.** Sections 1 to 6 are how to do each thing correctly;
section 0 is what order to do them in, which turned out to matter more.

## Updating this file

When a measurement technique is found to be wrong, or a better one is
found, **edit this file in the same commit as the finding.** Add a line
to the revision log at the bottom. If a rule here is contradicted by new
evidence, change the rule and say what changed it. Do not leave a
superseded rule standing because it was expensive to learn.

`CLAUDE.md` points every session here.

---

## 0. The order of operations

**Read this section first. It is the one that would have saved the most
time, and this project ran it almost exactly backwards.**

The techniques below are ordered by what they cost to run. That ordering
matters more than anything else here, because **each stage can veto every
stage after it, and each costs roughly ten times the one above.** Run them
out of order and you pay for an answer you could have had for nothing.

| # | stage | cost here | what it can veto |
|---|---|---|---|
| 1 | read the checkpoint's tensor shapes | milliseconds, no GPU | the whole model of what the model *is* |
| 2 | measure the device's ceilings | minutes | every `%roofline` downstream |
| 3 | measure the **product** end-to-end, warm, at the target context | ~1 min per config | the entire project |
| 4 | read the framework's dispatch source for the ops that carry time | hours, no GPU | which ops are even worth probing |
| 5 | probe ops in dependent chains, sweeping caller-side parameters | minutes of GPU | which op to work on |
| 6 | build a model and force it to close against stage 3 | hours, no GPU | every claim of expected value |
| 7 | hand-write one kernel for the top-priced op | a session | whether a search has anything to tune |
| 8 | run an evolutionary search to tune it | hours of GPU, ~\$70/campaign | — |

**Stage 3 is the one to move earliest, and it is the one we moved last.**
Scoring stock mlx-lm end-to-end against the *measured* peak took one
afternoon and found it already at **91% of roofline at 32k**. That single
number bounds every possible win on this machine at ~9%, and it was
knowable on day one. We produced it after two evolutionary campaigns had
already run. Before optimising anything, ask what fraction of the ceiling
the shipping product already reaches — the answer is often
"embarrassingly high", and it reprices everything.

**Stages 1 and 4 are nearly free and repeatedly found the biggest things.**
Reading MLX's dispatch source explained three separate measured anomalies
in twenty lines and, on a second pass, found the routed-expert tiling
defect that accounted for **13 of 26 unexplained seconds**. Reading
safetensors headers corrected active parameters by **23%**. Neither needs
a GPU. Both were done late, after the expensive stages had already
committed us to targets.

**The search does not diagnose. It executes a diagnosis.** In both
campaigns the winning idea was identified by analysis *before* the search
started — the search tuned around it. Campaign #2 cost 129 iterations,
2.5 GPU-hours and \$71.50 to produce a 1.23x kernel that the value model
later priced at **1.04x** end-to-end. Treat search as the last mile after
a hand-written kernel already beats the incumbent, never as the way to
find out what to build.

**What each stage costs is not what each stage is worth.** The two most
expensive stages produced the least here; the two cheapest produced the
most. That is not a coincidence about this project — cheap stages
constrain the search space, and an unconstrained search is what expensive
stages are for.

The honest counterfactual: run 1 → 8 in order and this project reaches its
current state in a fraction of the time, having skipped campaign #1
entirely (it targeted an op at 90–97% of roofline), repriced campaign #2
before spending on it, and found both source-level defects in week one.
Nothing here would have been *missed* by the cheap path. It would have
been found sooner and acted on better.

**What the expensive stages are genuinely for.** They are not wrong, they
are wrong *first*. Three things on this project could not have been
learned any other way: the strided-KV integration bug (only an end-to-end
patch reveals it), which of two kernel *families* the chip actually
selects (only building from source reveals it), and whether a fused kernel
beats an unfused one on real silicon (only writing it reveals it). Spend
there once the cheap stages have told you where.

---

## 1. Before measuring anything: establish the ceilings

Every "% of roofline" divides by a ceiling. Get it wrong and every
downstream number is wrong in the same direction, invisibly.

**Measure the ceiling; never take it from a spec sheet.** Apple publishes
153 GB/s for the base M5. It sustains **120.5**. The spec overstates by
27%, which would have inflated every gap on this project and pointed the
whole effort at the wrong target.

**Ceilings are per-device and belong in a file, not in source.** See
`harness/device.py` and `telemetry/devices/<arch>-<cores>core.json`. A
missing profile is a hard error rather than a default, because a borrowed
ceiling silently rescales everything.

**A ceiling depends on how you ask for it.** Our fp16 shader probe issued
scalar `half` FMAs and read 4.3 TFLOPS. Re-issued with packed `half2` it
reads **6.1**. The hardware did not change; the question did. Check that a
ceiling probe uses the widest operand form the hardware supports, and keep
both numbers, because the gap between them is itself a finding.

**Ceilings are generation-specific.** M5 has per-core matrix units; M4 and
earlier do not, which moves the compute ceiling roughly 4x. A "% of matrix
ceiling" figure is meaningless on hardware without those units.

**A bandwidth ceiling belongs to a memory path, not to a device.** The
Neural Engine streams activations at 24.1 GB/s (M5 Pro) and weights at 143
(M5 Pro) or 71 (this M5). The architecture page divided decode, which reads
weights, by the activation figure and put the engine 9.5x behind the GPU.
Measured on the right path it is 1.7x behind. Before using a ceiling, name
the path the workload uses and the exact chip the figure came from.

**Sweep widths off the powers of two.** The same weight stream reads 22 GB/s
at a layer width of 4096 and 70 at 4032 and 4160. A probe that sampled only
4096 would have reported the dip as the ceiling, a 3.2x error.

**Cross-check against someone else's measurement when one exists.** Scaling
published A19 per-core figures to this chip predicted 15.0 TFLOPS matrix
and 6.4 shader; we measured 15.4 and 6.1. That check confirmed one number
and caught the defect in the other. It was the first external check the
project ever had, and it should have happened months earlier.

## 2. How to measure an operation

**Time it in a dependent chain, not in isolation.** Decode is a dependency
chain: layer n+1 needs layer n. Independent calls overlap and the GPU
hides latency that real serving pays. Single-call timing inflated measured
headroom by **20 to 65 points**. One op read as "38 to 45% utilised" in
isolation and **87 to 92%** chained, which is the difference between a
large opportunity and none.

**Rotate the buffers.** Re-reading the same weights lets cache serve what
48 distinct layers would miss.

**Warm up before timing, in every harness, not just the one where you
learned it.** The first call at a new shape compiles kernels. The same
32k config measured **70.2s cold and 58.1s warm**, a 17% artifact that
inflated an "unexplained" residual by 12 seconds and sent me hunting a
mechanism that was not there. `chain_audit` had used time-based warmup
since the beginning; a harness written later did not, because the rule
lived in one file instead of in this one.

**Sweep a parameter; do not sample two values of it.** Two points cannot
tell a curve from a cliff. Sampling prefill chunk size at 512 and 2048
would have shown 11.5s against 9.3s and concluded it barely mattered. The
full sweep found the knee at 1024 and a **3x cliff** below 256. This
codebase had already produced one non-monotonic result (hd=192 sitting 30
points below both neighbours), which is reason enough to distrust two
points anywhere.

**Probe an op across the caller's parameter range, not at one
representative shape.** An op's efficiency can depend on a value the
caller chooses, which a fixed-shape probe holds constant and therefore
cannot see. MLX's routed-expert matmul runs at **5% of ceiling at 4 rows
per expert and 87% at 256** — a 16x swing — and rows per expert is not a
property of the op at all. It is `prefill_step * top_k / num_experts`,
set by the serving loop. Our audit probed prefill at chunk 2048 while the
product ran 512, so the audit measured a regime the product never enters
and 13 seconds of a 26-second unexplained residual hid in the difference.
Before probing an op, ask which of its inputs the caller picks, and sweep
those.

**The fastest setting and the feasible setting are different questions.**
Measure throughput where everything fits, then measure feasibility at the
target. Chunk 1024 is 26% faster than 512 at 8k and drove the machine into
paging churn at 32k, so 512 is correct at the context that matters.

**Report sigma per probe.** Below ~1% is trustworthy. A speedup smaller
than the noise is not a speedup.

**Reproduce the caller's memory layout.** Real serving passes strided
views into over-allocated buffers; a harness naturally allocates fresh
contiguous tensors. Ours demanded contiguous input, so the framework
copied the whole KV cache on every call, every layer, every token. Kernel
benchmarks said parity-to-better and end-to-end said **0.47x**.

**Drive the production code path, not a lookalike.** A KV-cache probe used
`mx.concatenate` and scored a reassuring 92% of bandwidth. The real cache
preallocates and writes one slot, an operation with entirely different
cost. The probe was correct about something nobody runs.

**Read the checkpoint, not the config.** A config tells you the fields its
author thought to expose; the tensor shapes tell you what is there.
Deriving a hybrid model's active parameters from config was wrong by
**23%**, and it missed two things that config.json never mentions: 30
gated-delta-net layers whose five projections were counted as zero, and a
vision tower that is resident but never touched by text inference. Reading
safetensors headers costs milliseconds and no GPU.

**Bytes and parameters are not interchangeable.** Decode is bandwidth
bound and wants bytes; prefill is compute bound and wants parameters. A
4-bit tensor packs 8 parameters per uint32, so conflating them is a 1.8x
error. This project made exactly that substitution while fixing a
different bug.

**Measure allocation; do not compute it.** `mx.get_peak_memory()` beats
adding up file sizes. Our disk-size arithmetic was wrong by **1.7 GiB**
once and by **0.83 GiB** in the other direction later.

**Prove the code under test actually ran — and that it computed the
right thing.** Invocation and correctness are separate gates and both
are cheap; skipping the second voided a measurement here. An end-to-end
A/B asserted 640 hook invocations and reported the patched arm 2.1x
SLOWER; the arm was real but was computing garbage — the kernel is fp16
and the model's activations are bf16, so `(device half*)` reinterpreted
the bits. Nothing crashed, generation produced 400 fluent-rate tokens of
nonsense nobody read, and the timing was attributed to the kernel. With
a quality gate (temp=0 prefix agreement between arms) the same patch
measured 1.13x FASTER. Dtype at an integration boundary is part of the
caller's contract, exactly like memory layout — and a wrong-dtype arm
can just as easily read as a speedup as a slowdown.

**Prove the code under test actually ran.** An optimisation that silently
fails to bind reports the same numbers as one that works and does nothing.
A patch bound only one model family's namespace, so a full day of
"optimised versus stock" comparisons were stock versus stock and read as
clean parity. Count invocations and fail loudly on zero.

**Score masked ops against the work the mask leaves visible, not the
full rectangle.** A causal-attention kernel skips key blocks past the
diagonal. A full-rectangle FLOP denominator credits the skipped work,
and the credit shrinks as context grows (25% of the rectangle at
qL=2048/kL=4096, 3% at 32k). A length sweep under that metric
manufactures a cliff that is not there: the fused hd256 causal prefill
read 82% at 4k falling to 59% at 32k; corrected to visible work it is
flat, 61.5% to 57.5%. The tell was hd128 reading 105% of the ceiling —
an impossible number is a broken denominator, not a fast kernel.
Cross-shape and cross-length comparisons need the corrected form;
same-shape before/after ratios are unaffected. `audit/op_sweep.py` reports
it as `pct_visible`, and the value model reads that column.

**Prove the framework is using the silicon your ceiling was measured on.**
MLX falls back to the shader ALUs when its build, its wheel or the macOS
version rules out the Neural Accelerators. Results stay correct and
nothing is logged. On this M5, fp16 matmul from the mlx 0.33.0 wheel for
macOS 15 runs at 3.8 TFLOPS, and from the wheel for macOS 26 at 13.7: a
3.6x error from an install detail. MLX does not expose the flag, so
`harness/nax_check.py` tests the behaviour: matmul must beat packed shader
FMAs by 1.5x. Both sides run in the same second on the same machine, so the
check needs no stored ceiling. `gpu_lock` runs it, and measurement stops if
it fails.

## 3. Knowing whether the measurement is real

Nine ways a plausible number has described something that was not
happening. The first six are measurement errors. The last three are
worse, because they leave no trace.

| # | failure | how it was caught |
|---|---|---|
| 1 | isolation timing measured the wrong regime | re-measured as a dependent chain |
| 2 | best-of-N selected noise, not a champion | independent re-verification in a fresh session |
| 3 | the optimisation never ran | invocation counters |
| 4 | benchmark memory layout was not production's | kernel and end-to-end disagreed by 2x |
| 5 | a confident root cause was never falsified | the next crash contradicted it |
| 6 | the probe measured an operation nobody calls | reading the production code path |
| 7 | **the model omitted a term** | **a scaling test contradicted its prediction** |
| 8 | **the kernel computed nothing at all** | **its "corrupt" output was exactly zero** |
| 9 | **a fallback path had never once executed** | **the fast path stopped absorbing every request** |

On the seventh: a wrong number gets caught by a sanity check, but a
missing term keeps a model self-consistent and its output plausible. Our
value model counted a hybrid's 10 attention layers and its experts and
counted **nothing** for the other 30 layers. Predicted time-to-first-token
came out **3x optimistic** and nothing anywhere read as an error.
**Enumerate what a model does not count, not only what it does.**

On the eighth: a tile configuration fed MLX's NAX matmul helper landed
outside both of its `if constexpr` branches, so the multiply compiled
away to a no-op and the kernel returned zeros — at full speed, with no
assert and no error. Nothing crashed and the timing would have looked
excellent. The correctness gate caught it because correctness runs
before timing, and the diagnosis took one comparison: the "corruption"
was exactly `|0 − ref|`, sitting at 4 sigma of the reference — which is
precisely what all-zeros looks like after a subtraction. **When output
is wrong, test the null output before debugging arithmetic**, and treat
an `if constexpr` dispatch chain with no `else` as a silent no-op
waiting for the config that misses every branch.

On the ninth: the server's prompt cache has a fast path (the re-rendered
prompt is a token prefix of the KV) and a structural fallback (splice the
stored token IDs and bridge the gap). The fast path matched every request
for months, so the hit rate read 96% and the fallback looked healthy. It
had never executed. Enabling thinking removed the fast path — reasoning
lands in the KV and the client never sees it, so no re-render can
reproduce it — and the rate went to **zero**, exposing two defects in the
fallback that had been there the whole time. A path that never runs is
not tested by a green suite or a good metric; the metric is being paid
for by the path that does run. **Exercise a fallback directly, or
disable the fast path and watch what the fallback does.**

The corollary is about diagnosis, and it cost three wrong fixes here.
The first instinct was that the entry was absent, and three changes were
made downstream of that belief before a test asserted it: the entry was
present and the guard that fired was elsewhere entirely. **Assert which
guard rejected, do not recall it.** A one-line assertion in a test
settles in seconds what a remembered diagnosis will keep mis-answering.

Two habits that catch these cheaply:

**Cross-check two measurements that must agree.** Every failure above was
caught by a disagreement, never by staring at one number. Kernel versus
end-to-end. Predicted versus measured. Ours versus someone else's.

**Prefer an experiment that discriminates between hypotheses over
inspecting the mechanism of one.** When prefill came in 3x slow we chased
two mechanisms by reading code and settled nothing. A scaling test settled
it in three minutes: attention grows as P-squared and everything else
grows linearly, so doubling the context tells you which you have. Measured
1.94x then 1.63x, not 4x, and the question was answered without knowing
which mechanism was responsible.

**A fallback is not automatically slow, and "fused" is not automatically
fast.** MLX's hd=256 prefill fallback runs at 44% of ceiling because it
is two large matmuls on the Neural Accelerators, not a naive loop.
Replacing it with a genuinely fused kernel on the general-purpose ALUs
measured **0.37x**. Before assuming a fused kernel wins, check which
silicon each path actually runs on: fusing into slower units loses to not
fusing on faster ones.

**Reading source tells you what exists; building tells you what runs.**
Source reading found one prefill kernel family and its head-dim list.
Building revealed two families, with the Neural-Accelerator one selected
on this chip and carrying a different, narrower list. The patch was
correct about a code path the machine never takes.

**When a measurement is anomalous, read the dispatch code before
theorising about the hardware.** Three separate anomalies here (a 43%
prefill efficiency at one head width, a cliff at another, and a mask
penalty that appeared at only one head width) had a single cause visible
in twenty lines of the framework's source: the fused kernel is compiled
for three head dimensions and everything else silently falls back. That
cost days of hypothesising about state traffic, register pressure and
recurrences. Free, no GPU, and it should come first.

**When source reading yields a mechanism, confirm it with a control that
varies only that mechanism's variable.** A throughput curve is consistent
with many explanations — cache pressure, occupancy, dispatch cost and tile
quantisation all bend a curve the same way. Source reading predicted that
MLX re-runs a full K-loop per distinct expert inside a 64-row tile, so we
timed the same run length in two tile phases: runs starting on a 64-row
boundary measured **11.94 TF**, the identical runs shifted by 32 measured
**6.85 TF**. Same arithmetic, same bytes, same run length; the only
difference is whether a run straddles a tile boundary. Nothing but the
proposed mechanism separates those two measurements, so nothing else can
explain the gap. Build the control that only the hypothesis survives — the
curve alone would have been suggestive and arguable.

**A sequential parameter sweep on a streaming workload is confounded by
monotonic page-cache warming.** Sweeping expert-cache slots 16 -> 128 in
one sequence produced a curve where the first point read 15.7 tok/s and
a later re-measurement of the identical configuration read 23.0 —
a 46% error, larger than the entire effect being measured. Two causes,
both position-dependent: a concurrent process early in the sequence
(their own protocol's pgrep check exists for this; running the test
suite during a measurement violates it just as much as another model
does), and the OS page cache warming monotonically across the sweep, so
later configurations always look better on a machine whose RAM can hold
a useful fraction of the streamed file. Before comparing points from a
sweep, re-measure the FIRST configuration LAST: if it no longer
reproduces, the sequence measured cache state, not the parameter.
Steady-state numbers are comparable only to steady-state numbers, and
the cold-machine curve is a separate experiment (and on small-RAM
machines, a different result).

**Price the platform's synchronization primitives before designing
around them, and distrust "obvious" bypasses.** A Metal
commit+waitUntilCompleted round trip costs ~207 us on M5 regardless of
kernel size (15 us empty, ~38 us amortized when 8 are pipelined) —
measured with a 40-line standalone binary before touching the runtime,
which turned a vague 9 ms/token "scheduling gap" into 40 x 207 us of
named, bounded cost in one sitting. The obvious bypass (GPU fence
store + CPU spin-poll) measured SLOWER (26.8 -> 22.8 tok/s,
bit-identical output): GPU shared-memory atomic stores only become
CPU-visible around command-buffer completion on this platform, so the
spin buys nothing and the burned core starves the I/O executor. When a
sync cost is irreducible from user space, the design answer is to
overlap useful work into the wait, not to fight the wait.

**On a bandwidth-saturated unified-memory chip, overlapping I/O into
GPU-busy time moves cost, it does not remove it.** An expert
prefetcher hit its own metric exactly as designed (I/O await -55%,
prediction recall 81.9%, outputs bit-identical) and made end-to-end
decode 10% SLOWER: the copies it hid from the idle window re-emerged
as memory-controller contention inside the busy window, plus the
predictor's own GPU cost. Overlap only pays when the overlapped
resource is genuinely idle - disk-latency-bound phases with an idle
GPU, not memcpy-bound phases on a saturated bus. Score any overlap
optimization on end-to-end time, never on the bucket it targets.

**Split a CPU-GPU wait into its parts before naming its cause.** Slipstream's
per-layer wait was filed as wake latency, and later as GPU time in the
linear-attention recurrence, the term left after subtracting the others.
Command buffer timestamps split it into driver work, queueing, running and
return. At 128 cache slots the driver took 0.39 to 0.56 ms per layer before the
GPU started, from declaring expert buffers one by one, and removing that made
plain decode 24 to 31 percent faster. The recurrence, timed in its own command
buffer, was 4.8 ms, against the roughly 50 it had been blamed for. A cost found by subtraction is a
guess: give it its own timer.

**Measure a change at every setting and context length people run.** The same
fix did nothing for short prompts at 64 slots, the default, because the driver
cost only appears with the larger pool. Speculative decoding that was 5 to 40
percent faster on four short prompts ran at 10.9 tokens per second against 26.5
at 24k tokens: its rounds were too short for the batched attention kernel and
fell back to one whose cost grows with the cache. Four prompts of one length
were one test, not four.

**Check today's control against the last recorded one before quoting a gain.**
The driver fix above was reported as 24 to 45 percent faster from same-day A/B
runs with controls that repeated within 3 percent. The unchanged commit was
itself 30 percent slower that day than in September, 22.5 tokens per second
against 31.9, so the fix may only recover a cost that appears when memory is
short. A drift control inside one session cannot see this: it compares the
session with itself. For anything that reads through the file cache, record
how much of the file is resident before each arm. Reading the model once
beforehand is not enough, because other applications can leave no room for it:
3.0 of 18.1 GB stayed resident, against about 7.5 in September.

**Run bit-exactness tests under Metal shader validation as well.** A new kernel
matched its reference in the normal build and missed it by one last-place step
with `MTL_SHADER_VALIDATION=1`, while the reference did not move. Its final sum
relied on fast math keeping an order that nothing required. Pinning the order
with `math_mode(safe)` made both runs match.

## 4. Turning op measurements into decisions

**Score the stock path before starting any optimisation.** A campaign
against an already-saturated op cannot win however long it runs. Campaign
#1 was launched against an op at 90 to 97% of roofline because the
measurement that said otherwise was a single-call artifact.

**Efficiency is not value. Multiply by share of time.** A
percentage-of-roofline score has already divided time out: it says how
well an op uses the machine while it runs, and nothing about how long it
runs. The Iron Law supplies the missing step. On the best case we found,
an op 30 points below its ceiling was worth **1.96x** while another was
worth **1.04x**. Ranking targets by gap alone is a category error.

**Make the model check itself, and fail loudly when it cannot.**
`audit/value_model.py` now compares its own output against measured runs
and refuses to offer time-to-first-token predictions for architectures
where too much of the measured time is unaccounted for. A model that
cannot say which of its outputs are trustworthy will be trusted for all
of them.

**Close the loop: op measurement, model, prediction, measurement.**
`audit/predict_e2e.py` predicts end-to-end from the op map, and it agrees
with the measured result to 0.2%. Until that loop closes, a model is a
hypothesis.

**Validating one output of a model does not validate the others.** The
same model was checked on decode to 0.2% and was 3x wrong on prefill,
because only the decode half had ever been compared with anything.

**A phase counter falling is not the same as time being saved. Score the
end-to-end number, and check whether the wait you are attacking was ever
idle.** Expert prefetch cut measured I/O await 56%, from 15.95 to 7.01 ms
per token, and made decode 11.2% SLOWER. The await had never been idle
time: the runtime already commits GPU work before issuing the fetch, so the
counter measured wall time spent in a wait that was overlapped by
construction, not reclaimable stall. Reclaiming 8.9 ms of it cost 14.1 ms
elsewhere. Twice now this optimisation has been killed by the end-to-end
number after its target counter improved, first at a large cache where the
bus was saturated, then at a small cache where the idle was assumed real.
Before optimising a wait, prove the machine is doing nothing during it.

**Architecture decides whether a gap is worth anything.** The same 34%
attention deficit is worth a large win on a model where every layer
attends and nearly nothing on a hybrid where 10 of 40 do. Check the target
architecture before pricing a fix.

**A plan that reuses a kernel outside its tuned regime prices the kernel,
not the plan. Microbench it at the target shape first.** The speculative
decoding M2' target (47 ms/round) assumed the runtime's "batched" QMM
matmuls read weights once for a 9-row batch. Measured at t=9 they cost
about t GEMVs (forcing QMM over the per-row policy moved a 183.6 ms round
to 180.5; a QMM-based batched head ran at ~8x its weights-once floor) -
which the kernel's own dispatch policy had been encoding all along as a
t>=32 crossover. A ten-minute microbench at t=9 would have corrected the
target before the build; instead a day of correct orchestration measured
3.8x off target. A tuning threshold in dispatch code is a measurement
someone already did: read it as data, then re-verify it at your shape.
Corollary of the missing-term rule (section 3, #7) at plan time: also
enumerate what the plan assumes each borrowed kernel amortizes - MoE
expert reads scale with VERIFIED tokens under speculative decoding, so a
"batched forward ~ 1.3x one token" model omitted a term that is 2.5x at
33.9 percent acceptance.

## 5. Running a search

**Do not start one until a hand-written kernel already beats the
incumbent.** See section 0: the search executes a diagnosis, it does not
produce one. Both campaigns here won on an idea identified by analysis
before the search began, and the search's contribution was tuning around
it. If you cannot beat the incumbent by hand, you do not yet understand
the op well enough to specify a fitness function that rewards the right
thing — and the search will happily optimise the wrong one for \$70.

**Best-of-N selects the luckiest measurement.** At sub-millisecond kernel
times the paired noise was ±3 to 5%, the same size as the gains being
chased. A reported 1.0595x champion re-verified at ~1.007 and was **worse
than the seed it started from**.

**The defence is independent re-measurement**, in a separate session, with
promotion gated on beating the incumbent by more than `max(2 sigma, 1%)`.

**Judge on shapes the search never optimised against**, plus
bit-determinism and an adversarial verifier that tries to catch cheating.

**Fit to a shape distribution, not one shape.** Both our champions
overfitted a single shape and needed post-hoc envelope guards. Worst-case
fitness across a real shape set prevents that at the source.

**Guard the envelope.** Serve only shapes measured faster; fall back
otherwise. A kernel outside its measured envelope is a liability.

**Log every candidate, including failures and safety rejections.** 252
candidates logged. A search that records only its winners cannot show you
a winner's curse.

## 6. Not killing the machine

Two kernel panics and one hard freeze, all self-inflicted.

**Never submit unbounded GPU work.** A deliberately non-terminating kernel
froze the machine for 40 minutes. Firmware lockup detection took minutes,
SIGKILL did not reclaim the command buffer, and WindowServer was killed by
its watchdog six minutes later. Screen evolved code statically before it
compiles, and keep a dead-man switch that disables all GPU work after one
timeout.

**Serialise GPU work machine-wide.** One flock for every GPU-heavy
entrypoint.

**The framework's memory guard is off by default and softer than it
looks.** MLX defaults `memory_limit` to 1.5x the working set, which on a
24 GiB machine sits above both the wired limit and the point where macOS
loses its non-pageable floor. Worse, it raises only when the limit is
exceeded **and swap is exhausted**: with swap available it pages past the
limit instead. A 64k run peaked 0.21 GiB above the rail and never raised.
Set it explicitly, at or below the wired limit, and treat it as a
guideline rather than a stop.

**Free-percentage is not a distress signal.** It measures utilisation. A
19 GiB model on a 24 GiB machine reads 7 to 10% free forever. It aborted a
healthy run that was 1.27 GiB below the rail while swap growth was
falling. Abort on **swap growth** and **proximity to the wired limit**,
which are the mechanisms that actually bite.

**Find the transient before blaming the obvious.** The memory that
decided whether a 35B model fit at 32k was not the KV cache, which was
0.62 GiB. It was the prefill chunk's logits: `chunk x vocab x 4 bytes`,
which on a 248k vocabulary is **1.89 GiB** at the default 2048 chunk.
Dropping the chunk to 512 saved 0.90 GiB and moved the edge from "fails at
4k" to "32k fits".

**A rule in this file is not a guard. Only code that refuses is a guard.**
The rule directly above — that MLX's memory limit pages instead of raising
— was written here days before it mattered, and then relied on anyway. On
2026-07-26 a chunk-size sweep at 32k was launched having predicted ~20.9
GB against a 20.80 GB cap. That prediction was already **over the cap**,
and it was called "marginal" and attempted because the harness set
`mx.set_memory_limit` and caught exceptions per step. No exception ever
came: the soft limit paged, wired oscillated between 16 and 22 GB with the
compressor cycling 1.6 to 16.3 GB, and after roughly six minutes the
kernel watchdog panicked and took the whole machine down. **A predicted
peak above the cap is a refusal, not an experiment.** `membudget.check()`
now runs per chunk, before the attempt, and the harness has no other
guard because there is no other guard to have.

**Never extrapolate a memory prediction past the range you have
measured.** Fitting the same prefill transient gives **3.41** score-matrix
copies at ctx=8192 across six points and **1.93** at ctx=32768 across two.
Both cannot be right, and the config that killed the machine sat outside
both fits. The gate now uses the measured peak when one exists,
interpolates between measured chunks, and **refuses outright** when asked
for a chunk larger than anything measured at that context. Measure the
next rung at a smaller context first, where failure is cheap.

**Two transients that are both linear in the parameter you are sweeping
are indistinguishable until you sweep a different one.** The chunk-scaling
memory here fits `chunk x vocab x 4` (prefill logits) and
`heads x chunk x ctx x 2` (the unfused score matrix) equally well at fixed
context, because both are linear in chunk. They separate only on context:
logits are context-independent and the score matrix is not. The 32k points
sit between the two predictions, so both terms are probably live and the
single-context fit attributed all of it to one. Sweep the second axis
before naming a mechanism.

**The wired limit does not survive a reboot.** `iogpu.wired_limit_mb`
returns to its default, which on this machine drops the cap from 22.33 GB
to 19.07 GB — below what every 32k config here needs. Re-check it at the
start of any session that follows a restart, especially a restart *caused
by* a memory incident, which is exactly when the limit is gone and the
config that crashed will now refuse for a different reason.

**Test the edge attended, on a ladder, with the abort thresholds armed**
(`harness/edge_test.py`). Peak, pressure and swap recorded at every rung.

---

## Revision log

| date | change | what forced it |
|---|---|---|
| 2026-09-01 | a third-party hardware constant is generation-scoped: label the generation on it, and re-measure before it enters a design calculation; prefer 2-3 independent probes that must converge before naming a capacity | the M1/M2 ~60 KiB threadgroup pool was used to derive M5 tile occupancy ("32 KiB -> 1 resident"); the measured M5 pool is ~128 KiB (chase knee + occupancy staircase + stream collapse all agree), so the derived penalty was overstated 4x |
| 2026-07-22 | dependent-chain timing replaces single-call | headroom inflated 20 to 65 points |
| 2026-07-23 | static screen + dead-man switch | full system freeze from an unbounded kernel |
| 2026-07-24 | sigma-gated promotion, spaced re-verification | winner's curse produced a champion worse than its seed |
| 2026-07-24 | machine-wide GPU lock | first IOGPU kernel panic |
| 2026-07-24 | invocation counters and a hard assert | a day of stock-versus-stock read as parity |
| 2026-07-24 | benchmarks must use the caller's memory layout | kernel said 1.0x, end-to-end said 0.47x |
| 2026-07-24 | ceilings probed per device, never hardcoded | every %roofline was relative to one laptop |
| 2026-07-24 | score stock %-of-roofline before campaigning | campaign #1 ran against a saturated op |
| 2026-07-25 | Iron Law: efficiency times share of time | largest gap and largest prize were different ops |
| 2026-07-25 | ceiling probes must use packed operands | shader ceiling read 4.3 instead of 6.1 |
| 2026-07-25 | cross-check against external measurements | confirmed one ceiling, caught a defect in another |
| 2026-07-25 | measure peak allocation, never compute it | disk arithmetic wrong by 1.7 GiB |
| 2026-07-25 | abort on swap growth, not free-percentage | a healthy run halted 1.27 GiB below the rail |
| 2026-07-25 | enumerate what a model does not count | 30 of 40 layers modelled as free, TTFT 3x optimistic |
| 2026-07-25 | prefer discriminating experiments to mechanism inspection | scaling test settled in 3 min what code reading could not |
| 2026-07-26 | read the checkpoint, not the config | config-derived active params wrong by 23%; missed 30 layers and a vision tower |
| 2026-07-26 | never substitute bytes for parameters | decode wants bytes, prefill wants params; 4-bit packs 8 per uint32 |
| 2026-07-26 | models self-validate and refuse where they cannot | decode closed to 4%, prefill left 54% unexplained and said so |
| 2026-07-26 | warm up in EVERY harness, not just where the rule was learned | same config read 70.2s cold and 58.1s warm; 12s of a "residual" was compilation |
| 2026-07-26 | sweep a parameter, never sample two values | 512-vs-2048 would have missed both the knee at 1024 and a 3x cliff below 256 |
| 2026-07-26 | fastest setting and feasible setting are separate questions | chunk 1024 is 26% faster at 8k and unrunnable at 32k |
| 2026-07-26 | read the dispatch code before theorising about hardware | three anomalies, one cause, twenty lines of source, no GPU |
| 2026-07-26 | reading source finds what exists, building finds what runs | patched the wrong kernel family; M5 uses the NA path, not the simdgroup one |
| 2026-07-26 | check which silicon a path uses before assuming fusion wins | fused simdgroup kernel measured 0.37x against two NA matmuls |
| 2026-07-26 | sweep the parameters the CALLER picks, not just the op's | routed-expert matmul swings 16x on rows-per-expert; audit probed a chunk size the product never uses |
| 2026-07-26 | confirm a source-read mechanism with a control that isolates it | same run length, two tile phases: 11.94 TF vs 6.85 TF |
| 2026-07-26 | section 0 added: run the stages in cost order, cheapest first | the project ran them backwards; stage 3 cost one afternoon and bounded the whole effort at ~9%, and we did it after two campaigns |
| 2026-07-26 | no search until a hand-written kernel beats the incumbent | search executes a diagnosis, it does not produce one |
| 2026-07-26 | a rule in this file is not a guard; only code that refuses is | the soft-limit rule was written here, then relied on, and the machine died |
| 2026-07-26 | never extrapolate a memory prediction past the measured range | same transient fits 3.41 copies at 8k and 1.93 at 32k |
| 2026-07-26 | sweep a second axis before naming a transient | logits and score matrix are both linear in chunk and confounded at one context |
| 2026-07-26 | re-check iogpu.wired_limit_mb after any reboot | it resets to default, dropping the cap 22.33 -> 19.07 GB |
| 2026-07-26 | correctness-gate every kernel variant BEFORE timing it | a tile config compiled to a no-op and returned zeros at full speed |
| 2026-07-26 | when output is corrupt, test the null output first | the "corruption" was exactly \|0 - ref\|; if-constexpr with no else no-ops silently |
| 2026-07-26 | treat sub-1% in-process sigma as a floor, not the error bar | same binary, same config read 25.6% and 27.8% in different processes |
| 2026-07-26 | E2E A/Bs gate output quality, not just invocation | a bf16->half reinterpretation ran a whole arm on garbage and read as a 2.1x slowdown; with the gate and a cast it is a 1.13x win |
| 2026-07-26 | dtype at an integration boundary is caller contract, like layout | checkpoint is bf16; the kernel is half; nothing warned |
| 2026-08-01 | re-measure the first sweep point last on streaming workloads | slots sweep first point read 15.7 tok/s, identical config later read 23.0; page-cache warming + a concurrent test suite dwarfed the effect under study |
| 2026-08-01 | price sync primitives standalone first; test bypasses A/B before adopting | 207 us/waitUntilCompleted explained the whole 9 ms/token gap; the fence-spin "fix" was bit-identical and 15% slower |
| 2026-08-01 | score overlap optimizations end-to-end, not on the target bucket | prefetch cut I/O await 55% and slowed decode 10%; saturated unified-memory bus re-collects the bytes |
| 2026-08-05 | microbench a borrowed kernel at the target shape before pricing a plan on it | "batched" QMM cost ~t GEMVs at t=9; M2' round measured 3.8x its target, predicted by the kernel's own t>=32 dispatch crossover |
| 2026-08-06 | a phase counter falling is not time saved; prove the wait was idle before optimising it | prefetch cut I/O await 56% and cost 11.2% throughput at small cache, after the same result at large cache |
| 2026-08-06 | exercise a fallback directly; a fast path that absorbs every request hides a broken one | the prompt cache's structural path had never executed, read 96% hit, and went to 0 the moment the fast path stopped applying |
| 2026-08-06 | assert which guard rejected, do not recall it | three fixes landed downstream of a misremembered "entry was nil"; the entry was present and a different guard fired |
| 2026-08-06 | two points cannot separate a fixed cost from a size-varying rate | a 2-point fit "measured" a 0.71s per-request floor; a 7-point sweep showed ~220 tok/s over a ~1.1s offset, 0.86s of which was expert paging |
| 2026-08-06 | check the optimisation target is inside the quantity you are optimising | incremental tokenization was queued against ttft; tokenization runs before the prefill window ttft measures, and costs 6-13 ms against a 1.3-2.0 s ttft |
| 2026-08-06 | warm the whole arm list, not each cell; the confound accumulates across cells | ordered sweep with double-run cells still drifted 24% on the control (18.53 -> 22.99 tok/s, identical config); round-robin passes cut it to 7.4% |
| 2026-08-06 | prefer a deterministic mechanism counter to a timing measurement where one exists | hit rate read 46.5% and 87 427 misses BOTH times while tok/s on those same two runs drifted 24% |
| 2026-08-06 | a mechanism curve does not price itself; score it end to end | 192 slots had the best hit rate (97.7%) and the worst throughput (19.32 tok/s), because the cache evicted the page cache serving its own misses |
| 2026-08-06 | a deterministic agent trajectory is a BETTER benchmark than a synthetic prompt | mini at temperature 0 replayed byte-identical requests across four runs, so a 16-vs-64 slots A/B had zero drift and isolated the arm exactly |
| 2026-08-06 | a default declared in N places is a default you cannot change; single-source it and TEST the surfaces against each other | expertCacheSlots lived in six sites, a measured 16 -> 64 reached two, and the Mac app's persisted settings kept shipping 16 with the build green |
| 2026-08-07 | absolute throughput drifts ~24% across a day; only within-session alternating arms compare | same binary, prompt and 78.7% hit rate read 27.76 tok/s at 16:49 and 21.17 at 00:20 |
| 2026-08-07 | check that a probe cannot corrupt the workload it measures | a thermal canary against a single-slot prompt cache would have evicted the agent's entry and cost 200-500 s of re-prefill per sample |
| 2026-08-10 | first contact with an unfamiliar inference binary is ONE bounded probe on an idle machine, never an unattended sweep; check free-RAM headroom against the model size before launch, and put the heaviest-memory arm LAST | a 10-cell llama.cpp sweep launched during active use, heaviest arm (full 16.5 GB wire, slots=0) first, froze the machine within about a minute and forced a hard restart - the third memory-pressure freeze on record, and the second guard (no other model processes) was green the whole time |
| 2026-08-11 | a claim read out of source is a hypothesis; measure it before it enters the durable record or an upstream ticket | wrote that a VM's "air64_v27" defeated mlx's NAX gate by parsing to 27, from a partial read; the parser assumes a trailing letter, actually yields 2, and one host run with the string forced (360.1 us vs 272.8) showed the gate working - the issue would have been filed on a fiction |
| 2026-08-25 | before using a repo's test suite as evidence, read its CURRENT documented invocation (docs + CI config), and read the diff of any suspect commit before building around it | ran mlx tests via unittest from habit the same morning upstream documented a new launcher and moved the TF32 env pin into it; ~1,247 phantom failures bisected like a real regression across five builds, while the causal commit's stat (mlx_tests.py -7) was already on screen mid-bisect and its docs diff held the answer |
| 2026-08-27 | masked ops scored against visible work | a phantom 23-point long-context cliff; hd128 read 105% of ceiling |
| 2026-12-24 | a bandwidth ceiling belongs to a memory path; name the path and the exact chip | ANE decode was scored against the M5 Pro activation path (24.1 GB/s); the weight path here is 71, so 9.5x behind became 1.7x |
| 2026-12-24 | sweep widths off the powers of two | ANE weight stream reads 22 GB/s at width 4096, 70 at 4032 and 4160 |
| 2026-12-27 | check at run time that MLX is on the Neural Accelerators, by behaviour | the macOS 15 wheel of mlx 0.33.0 runs fp16 matmul at 3.8 TFLOPS against 13.7, silently; the harness had no check |
| 2026-12-27 | the visible-work rule from 2026-08-27 is now code, not advice | `op_sweep` still scored hd64 prefill at 113% and hd128 at 101% of ceiling four months after the rule was written |
| 2026-12-27 | split CPU-GPU waits by timestamp; never name a cause by subtraction | the recurrence was blamed for about 50 ms per round and costs 4.8; the driver cost 0.39 to 0.56 ms per layer and was invisible |
| 2026-12-27 | measure a change at every setting and context length people run | speculative decoding was 5 to 40% faster on short prompts and 2.4x slower at 24k; the residency set is worth 24 to 31% at 128 slots and nothing at 64 |
| 2026-12-27 | compare today's control with the last recorded one; record file-cache residency per arm | a 24 to 45% gain was quoted against a baseline that was itself 30% below September's |
| 2026-12-27 | bit-exactness tests also run under shader validation | a kernel that matched only by compiler choice, off by one last-place step |
