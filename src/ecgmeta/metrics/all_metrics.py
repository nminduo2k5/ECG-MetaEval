"""Import every metric module so that the registry is complete."""
from . import bertscore, label_f1, struct_rule, text, transfer  # noqa: F401
from ..judges import baselines, ecgjudge, rubrics  # noqa: F401

# Final metric list (RULES.md, mục 6.1). Order = order in tables.
FINAL_METRICS = [
    "bleu4", "rougeL", "meteor", "ciderD",                    # text
    "bertscore",                                              # embedding
    "scp_f1", "f1_ecgbert", "ce_f1",                          # label
    "report_score", "gem_grounded", "deepecgtok", "ecg_llm",  # ECG LLM judges
    "green", "crimson", "ratescore",                          # transferred from chest X-ray
    "struct_rule",                                            # rules
    "ecgjudge",                                               # multi-agent
]
ECGJUDGE_BASELINES = ["struct_rule", "single_same_info", "single_with_tool", "single_same_budget"]
ABLATIONS = ["ecgjudge_minus_a2", "ecgjudge_minus_a3", "ecgjudge_minus_a4", "ecgjudge_minus_a5", "ecgjudge_minus_a6"]
# E5 = #8-#12 (+ #14 only if it had been reconstructed on a backbone; CRIMSON runs its own model: decision 22)
LLM_JUDGE_RUBRICS_E5 = ["ce_f1", "report_score", "gem_grounded", "deepecgtok", "ecg_llm"]
NO_GPU_METRICS = ["bleu4", "rougeL", "meteor", "ciderD"]
