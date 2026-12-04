"""ECG-MetaEval: meta-evaluation of ECG report-generation metrics.

Sub-packages
------------
data         PTB-XL, PTB-XL+, MIMIC-IV-ECG loaders and structured records
checks       the three week-1 data checks
ecgerr       error injection, realization (template / bank / LLM), checker A, controls
metrics      every metric behind one interface: score(candidate, reference) -> float
extractor_b  learned SCP extractor B and the F1-ECGBERT reproduction
judges       vLLM client, rubric judges, ECGJudge and its four baselines
generation   ECG image rendering + report generators for E7/E9
stats        D_p, FAR, bootstrap, Holm, TOST, Kendall, kappa, alpha, mixed models
experiments  E1..E9 analysis scripts
figures      F1..F6
"""

__version__ = "0.1.0"
