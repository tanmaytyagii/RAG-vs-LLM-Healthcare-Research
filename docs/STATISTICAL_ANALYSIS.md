# Statistical analysis

Pair scores by run and question. Analyze one run at a time. The selected question universe and ledger retain both-arm failures and all-null metrics. Nonfinite values are missing. Available-case arm means and complete-pair differences can use different sets. A relative difference requires nonzero baseline paired mean.

The percentile bootstrap resamples complete question pairs using the run seed. Its intervals rely on representative independent units and can be unstable for small, discrete or clustered samples. Exact two-sided McNemar uses discordant pairs for the native binary endpoint. When every pair agrees, the report records zero discordances and omits a test result. The missingness sensitivity bounds allow each missing binary difference to range from −1 to +1. They are bounds over the selected sample.

A declared secondary family can use signed-rank tests when paired differences have an appropriate symmetric distribution. The code records zero differences and applies Holm adjustment across that family. SciPy's automatic method can vary with version, ties, and zeros. Cohen's d_z uses the sample SD of paired differences. Rank-biserial correlation divides the difference of signed rank sums by their total over nonzero differences. Degenerate effect sizes are unavailable.

Power is unassessed by default. Call `stats_analysis.paired_binary_power(n, difference=..., disagreement=..., alpha=...)` for an independent-pair design with a prespecified effect and assumed discordance. Explore plausible assumptions and inflate recruitment for unusable pairs. Clustered questions need a design or simulation that preserves clustering. Open-ended outcomes need a separate plan based on paired variability and rubric reliability.
