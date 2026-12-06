"""JSON schemas for structured output (vLLM guided decoding)."""
from __future__ import annotations

from ..config import all_error_types
from ..ecgerr.lexicon import get_lexicon

CERT = {"type": "string", "enum": ["definite", "probable", "possible"]}
FIELDS = ["HR", "PR", "QRS", "QT", "QTc", "AXIS"]


def _codes_enum() -> list[str]:
    return list(get_lexicon().codes) + ["OTHER"]


def extraction_schema() -> dict:
    """Agent 1 output. A finding has no 'stage' field (acute / old infarction): stage is not compared
    (METR-13, RULES.md §14.7)."""
    finding = {"type": "object", "properties": {
        "code": {"type": "string", "enum": _codes_enum()}, "statement": {"type": "string"},
        "location": {"type": "string"}, "certainty": CERT, "negated": {"type": "boolean"}},
        "required": ["code", "statement", "certainty", "negated"]}
    meas = {"type": "object", "properties": {"field": {"type": "string", "enum": FIELDS}, "raw": {"type": "string"}},
            "required": ["field", "raw"]}
    side = {"type": "object", "properties": {"findings": {"type": "array", "items": finding},
                                             "measurements": {"type": "array", "items": meas}},
            "required": ["findings", "measurements"]}
    return {"type": "object", "properties": {"reference": side, "candidate": side}, "required": ["reference", "candidate"]}


def errors_schema(types: list[str], with_measurement_fields: bool = False) -> dict:
    props = {"type": {"type": "string", "enum": types},
             "reference_statement": {"type": ["string", "null"]}, "candidate_statement": {"type": ["string", "null"]},
             "explanation": {"type": "string"}}
    if with_measurement_fields:
        props.update({"field": {"type": ["string", "null"], "enum": FIELDS + [None]},
                      "level": {"type": ["string", "null"], "enum": ["L1", "L2", None]},
                      "reference_value": {"type": ["number", "null"]}, "candidate_value": {"type": ["number", "null"]}})
    item = {"type": "object", "properties": props, "required": ["type", "explanation"]}
    return {"type": "object", "properties": {"errors": {"type": "array", "items": item}}, "required": ["errors"]}


def measurements_schema() -> dict:
    side = {"type": "object", "properties": {f: {"type": ["number", "null"]} for f in FIELDS}, "required": FIELDS}
    return {"type": "object", "properties": {"reference": side, "candidate": side}, "required": ["reference", "candidate"]}


def contradictions_schema() -> dict:
    item = {"type": "object", "properties": {"statements": {"type": "array", "items": {"type": "string"}},
                                             "explanation": {"type": "string"}}, "required": ["explanation"]}
    return {"type": "object", "properties": {"contradictions": {"type": "array", "items": item}}, "required": ["contradictions"]}


AGENT_TYPES = {
    "a2_rhythm": ["rhythm_sub", "omission", "fabrication", "negation", "certainty"],
    "a4_conduction": ["bbb_swap", "avb_grade", "omission", "fabrication", "negation", "certainty"],
    "a5_ischemia": ["mi_location", "omission", "fabrication", "negation", "certainty"],
}


def all_types() -> list[str]:
    return all_error_types()


def non_measurement_types() -> list[str]:
    return [t for t in all_error_types() if t not in ("interval", "qtc", "axis", "hr")]
