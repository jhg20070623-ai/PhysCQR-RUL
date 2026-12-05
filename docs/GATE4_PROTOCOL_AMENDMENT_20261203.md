# Gate-4 checkpoint selection protocol amendment — 2026-12-03

User explicitly approved this amendment after reviewing FD001 and FD002 test summaries and before the FD003 formal run. The prior 2026-12-01 Stage-1-only discussion is superseded for the main analysis, not erased or represented as prospective preregistration.

Main table: best_all, minimum validation val_Composite over epochs 1–25, using the same existing code and epoch budget for all ten variants and all four subsets. No test metric is used for within-run checkpoint selection. The amendment itself is retrospective for FD001/FD002; disclose that distinction in the paper. Preserve original results and all logs, no reruns solely for this change. Preserve best_stage1, best_stage2 and last_ep diagnostic comparisons for A5/A6 (table1b) and A5/A5_NoFiLM (table1c). Do not claim stage sensitivity for variants without those saved checkpoints. Retain the earlier A5 primary architecture designation; any subsequent model choice based on observed test results is exploratory and requires independent confirmation.

Frozen source SHA-256: c8e62e042a9e277de19f6d85f3a3339ae0b706f7177516af9671331e22fe6cc7
Execution: FD003_NB, five seeds 42/102/202/302/402, ten variants, CPU, no MC25/UQ-Guard supplements, unchanged P3 weights and all other training settings. Existing FD001/FD002 outputs remain untouched.
