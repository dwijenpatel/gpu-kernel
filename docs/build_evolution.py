"""Generate docs/evolution.html: how the candidate search actually behaved.

Companion to docs/results.html. That page reports WHAT was measured; this
one reports what the evolutionary loop did to get there, from the
per-candidate logs in telemetry/evolve*.jsonl.

Every visual decision is imported from report_kit, so this page matches the
results page without copying a stylesheet, a chart function, or a colour.
Vocabulary specific to evolutionary search is added on top of the shared
glossary via Report(gloss=...).

    uv run python docs/build_evolution.py

STATUS: scaffold. The data plumbing and three panels below are real and
render from telemetry. The narrative sections are stubs, marked TODO, and
should be written only against what the traces actually support.
"""

import collections
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TEL = os.path.join(ROOT, "telemetry")
OUT = os.path.join(ROOT, "docs", "evolution.html")

from report_kit import C, Report, dots, hbars, series  # noqa: E402

# Terms this page needs that the results page did not.
GLOSS_EXTRA = {
    "island": "A subpopulation that breeds separately from the others, with "
              "occasional migration between them. Islands keep a search from "
              "collapsing onto one idea early, at the cost of exploring some "
              "dead ends in parallel.",
    "generation": "One round of proposing, measuring and selecting candidates.",
    "lineage": "The chain of parents a candidate descends from. Following it "
               "shows which edit actually produced a gain and which merely "
               "inherited one.",
    "mutation": "An edit an LLM proposes to a parent program. Here the "
                "programs are GPU kernels, so a mutation is a rewritten inner "
                "loop, a different tiling, or a changed memory access pattern.",
    "cascade": "Cheap checks run before expensive ones: a candidate must "
               "compile and pass a tiny-shape gate before it is allowed any "
               "real GPU time.",
    "MAP-Elites": "Keeping the best candidate found in each cell of a feature "
                  "space rather than one global best, so a search retains "
                  "diverse strategies instead of many copies of one.",
    "static screen": "A source-level check applied before compilation. Here it "
                     "rejects unbounded loops and barriers, because a wedged "
                     "GPU kernel on this machine is unrecoverable.",
}


def load(name):
    p = os.path.join(TEL, name)
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p):
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    return out


def gather():
    ev = load("evolve.jsonl")
    d = {"rows": ev}
    d["by_campaign"] = collections.Counter(r.get("campaign") for r in ev)
    d["by_stage"] = collections.Counter(r.get("stage") for r in ev)

    scored, failed = [], collections.Counter()
    for r in ev:
        m = r.get("metrics") or {}
        if m.get("combined_score"):
            scored.append(r)
        else:
            fail = r.get("fail") or {}
            failed[next(iter(fail), "unscored")] += 1
    d["scored"], d["failures"] = scored, failed

    # best-so-far per campaign, ordered by the iteration each was found at
    d["curves"] = {}
    for camp in d["by_campaign"]:
        pts, best = [], 0.0
        rows = sorted((r for r in scored if r.get("campaign") == camp),
                      key=lambda r: r.get("iteration_found") or 0)
        for i, r in enumerate(rows):
            s = (r["metrics"] or {}).get("combined_score", 0)
            best = max(best, s)
            pts.append((r.get("iteration_found") or i, best))
        d["curves"][camp] = pts
    d["cloud"] = {c: [(r.get("iteration_found") or 0,
                       (r["metrics"] or {}).get("combined_score", 0), r)
                      for r in scored if r.get("campaign") == c]
                  for c in d["by_campaign"]}
    return d


def build():
    d = gather()
    total = len(d["rows"])
    r = Report(
        title="Evolving GPU kernels on Apple M5: how the search behaved",
        eyebrow="Apple M5 · evolutionary kernel search · candidate-level record",
        headline="What the search actually did",
        gloss=GLOSS_EXTRA)

    # TODO: lede. Write it against the traces, not from memory. The results
    # page tells the reader what was measured; this one owes them the
    # mechanism, including how many candidates were wasted and on what.
    r.lede(
        "This page is a scaffold. The panels below render from "
        f"<span class='mono'>telemetry/evolve.jsonl</span> and cover all "
        f"{total} candidates the two campaigns produced, including every "
        "failure and safety rejection.",
        "The narrative is not written yet. It should be built from the "
        "lineage traces in <span class='mono'>evolve_trace_*.jsonl</span>, "
        "which record each parent, each child, the mutation that was "
        "proposed, and what it measured.")
    r.status(f"{total} candidates · "
             + " · ".join(f"{k} {v}" for k, v in d["by_campaign"].items()))

    with r.grid():
        with r.panel("Best score found so far, by iteration"):
            r.raw(series(
                [(camp, col, pts) for (camp, pts), col in
                 zip(sorted(d["curves"].items()), (C["champ"], C["amber"]))
                 if pts],
                ylab="combined score", xlab="iteration the candidate was found at",
                ref=1.0, ref_label="seed"))
            r.callout(
                "A best-so-far curve only ever rises, which is exactly why it "
                "flatters a search. The honest reading of these two campaigns "
                "is on the results page: the first champion did not survive "
                "re-verification. <b>Treat this chart as a record of what the "
                "loop believed at the time.</b>", "warn")

    with r.grid("g-2"):
        with r.panel("Every scored candidate"):
            pts = []
            for camp, cloud in d["cloud"].items():
                col = C["champ"] if camp == "sdpa_decode" else C["amber"]
                for x, y, row in cloud:
                    pts.append((x, y, col, f"{camp} · {row.get('program_id','')[:8]}"
                                           f" · {y:.4f}"))
            r.raw(dots(pts, height=300, ylab="combined score",
                       xlab="iteration", ref=1.0, ref_label="seed"))
            r.note("one dot per candidate that produced a score")

        with r.panel("Where candidates died"):
            fails = d["failures"].most_common()
            tot_f = sum(n for _, n in fails) or 1
            r.raw(hbars([(k, 100 * n / tot_f,
                          C["bad"] if "fail" in k else C["purple"], str(n))
                         for k, n in fails],
                        width=560, pad_l=190, vmax=100, rowh=28))
            r.note(f"{tot_f} of {total} candidates produced no score")

    # TODO: lineage panel. evolve_trace_*.jsonl carries parent_id, child_id,
    # island_id, generation, improvement_delta and the LLM's own description of
    # each change. That is enough to show which single edit produced the
    # campaign-#2 win, which is the question this page exists to answer.

    # TODO: cost panel. Spend per campaign, candidates per accepted change,
    # and the share of GPU time spent on candidates that were never going to
    # beat the seed.

    r.footer([
        "Companion to <span class='mono'>results.html</span>. "
        "Styling, charts and definitions come from "
        "<span class='mono'>docs/report_kit.py</span>.",
        "Raw data: <span class='mono'>telemetry/evolve.jsonl · "
        "evolve_trace_moe_ffn.jsonl · evolve_trace_sdpa.jsonl</span>",
        "Regenerate: <span class='mono'>python docs/build_evolution.py</span>",
    ])
    return r


if __name__ == "__main__":
    print(build().write(OUT))
