# TraceTrust P19 campaign

The `p19-campaign` branch runs four ChampSim configurations across forty DPC-4 traces. Automated gates verify the full-length baseline and then one trace from each suite before launching the remaining 36 trace jobs. Each trace is downloaded once per job and reused for its four measurements.

- ChampSim is pinned to `6513c5c45212ca677a9f046a51f278a70b0360f0`, using the single-core full-bandwidth DPC-4 platform.
- The official Berti plus Pythia configuration stays the reference for speedup. No prefetch is the fourth comparison configuration in this 160-run campaign.
- The frozen manifest records ten seeded draws per benchmark suite from the public DPC-4 catalog. The measured window uses 250 million instructions and zero warmup for consistency with the verified full-length baseline run.
- The final artifact includes the validated 160-row CSV, frozen manifest, Bootstrap confidence intervals, random and MPKI-stratified ranking stability, inversion tables, and plots. MPKI strata are equal-sized groups ranked by residual baseline MPKI with trace ID breaking ties.
- The reported minimum is the smallest tested size that reaches 95% exact ranking agreement and 0.90 mean Kendall tau at that size and every larger tested size. The finding applies to this pilot sample.
- If a trace job fails, its evidence artifact can identify the failing configuration. Rerun failed jobs from the Actions run page after addressing the cause.
