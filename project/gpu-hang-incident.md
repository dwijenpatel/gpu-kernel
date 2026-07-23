---
type: Report
title: Incident — full system freeze from GPU hang-recovery testing (2026-07-23)
description: A deliberately-submitted infinite Metal kernel wedged a GPU data master; firmware lockup detection took minutes, host-process SIGKILL did not reclaim the command buffer, WindowServer died 6 minutes later, machine froze hard. Root cause, evidence, judgment errors, and the resulting safety policy for evolved-kernel campaigns.
tags: [project, incident, metal, gpu-hang, safety, m5]
timestamp: 2026-07-23T11:30:00Z
---

# What happened

While preparing the overnight MoE campaign, I (the agent) tested the
evaluator's hang-recovery path by submitting deliberately
non-terminating Metal kernels via `mx.fast.metal_kernel`. The third
variant used a `volatile` device read in the loop condition — the
compiler cannot eliminate it, so it truly spins. It was run **twice**
(~10:27 and ~10:31). The machine froze completely ~10:37 and required
a hard reboot (~11:14).

# Evidence (from /Library/Logs/DiagnosticReports)

- `gpuEvent-python3.14-2026-07-23-103134.ips`: GPU firmware event,
  guilty process `python3.14`, `restart_reason_desc:
  "firmware-detected lockup"`, `guilty_dm: 3` (a wedged data master),
  command buffer trace id recorded. So lockup detection exists but is
  **firmware-level and takes minutes**, and it fingered exactly our
  spin kernel.
- `WindowServer_2026-07-23-103751...userspace_watchdog_timeout.spin`:
  six minutes later the userspace watchdog declared WindowServer
  "returned not alive" and killed it. With the GPU in a half-restarted
  state, the respawn could not recover → total freeze.

# Root-cause chain

1. **No timely preemption or watchdog for compute command buffers on
   this machine.** The spin kernel ran >240s under observation with no
   OS kill; firmware lockup detection fired on its own schedule,
   minutes in.
2. **SIGKILL of the host process does not reclaim in-flight GPU
   work.** The command buffer lives in firmware queues; killing
   python orphans it, still spinning.
3. **Two orphaned spinners** (the test was run twice) wedged data
   master(s); the firmware's restart attempt left the GPU degraded.
4. **WindowServer is the fragile downstream consumer.** It starved,
   the watchdog killed it, recovery failed → freeze.

# False confidence during the incident

After each test, "GPU alive" probes (fresh MLX matmul, llama-server
health) PASSED — new Metal contexts could still be scheduled on other
channels while the zombie work stayed wedged. Those probes measure
schedulability, not GPU health. The freeze arrived ~6 minutes delayed.

# Judgment errors (for the record)

1. Ran an unbounded-by-design kernel when a **bounded long kernel**
   (e.g. 30s countdown spin) would have measured watchdog latency
   with a built-in exit. The unbounded version added risk and no
   information.
2. Re-ran the dangerous test to diagnose anomalous output instead of
   stopping to think — doubling the zombie load.
3. Treated passing health probes as clearance to continue.

# Policy (agreed with operator: no risky tests without explicit approval)

1. **Never submit deliberately non-terminating GPU work on this
   machine.** Hang-recovery testing, if ever needed again, uses
   bounded spins with compile-time exit, only with explicit operator
   approval, work saved, nothing else running.
2. **Prevention over recovery for evolved kernels.** LLM-written MSL
   is screened statically before compilation: `while`, `do{`, `goto`,
   `for(;;)`, `volatile`, and (for now) `threadgroup_barrier`/
   `simdgroup_barrier` are rejected with artifact feedback. This op
   class needs only shape-bounded `for` loops; the barrier ban costs
   some design space (threadgroup caching) and can be revisited with
   a stronger screen.
3. **Dead-man switch in the evaluator**: any evaluation that hits the
   subprocess hang-timeout writes a kill-file; from then on the
   evaluator refuses ALL further GPU work (fast-fails every candidate)
   until a human removes the file. A wedged-but-not-yet-frozen machine
   gets no additional GPU submissions.
4. Process isolation (subprocess + SIGKILL) remains — it protects the
   run from stalling — but it is understood to NOT protect the
   machine.

# Publication note

This incident is itself a data point for the project story: consumer
Apple Silicon has no effective containment for adversarial compute
workloads — a 30-line kernel can take down the machine. Evolutionary
kernel search on end-user hardware must therefore be
prevention-first. Diagnostic reports preserved in this repo's
telemetry are listed above by filename.
