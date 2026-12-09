# AI Use Disclosure

**EE49904 Term Project — Brief 2: Split Inference (Team Station `S1-2`)**
Members: Dai Nghia Tran, Duc Cuong Nguyen, Kyuhee Bak

| Tool / model | Used for | Extent of involvement |
|---|---|---|
| Claude Code (Claude Opus 5.5) | Evaluation scripts (unified policy loop, monotonic profile, Q1/Q2 wrappers, switch-cost measurement, figure script); running experiments, including re-running them with the final repository code; result summaries | Generated code and summaries; we reviewed, re-ran, and checked every number against result files. |
| Claude Code (Claude Opus 5.5) | Drafting, paragraph-by-paragraph review, revision, and shortening of the final report; cross-checking its numbers against the result files | Drafted and revised text; we approved every change and checked each number. |
| Antigravity (Gemini) | Implementing and integrating adaptive split policies; adding NHWC monotonic profiling; running NCHW/NHWC evaluations | Generated and edited code, evaluation commands, and progress summaries; we reviewed the design, ran the experiments on an M5, and verified every number against the result CSV files. |
| Antigravity coding assistant (Gemini) | Repository unification, evaluation and ablation scripts, offline workshop UI, sanity unit tests, and dataset preparation; paper reading and a survey for the policy | Drafted and refactored code, UI, tests, and literature summaries; we specified the protocol, reviewed every module, verified bit-for-bit parity against team runs, and tested all outputs. |
