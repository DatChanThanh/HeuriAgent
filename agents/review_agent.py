"""Safety and validity review: explicit rules, optional shared-LLM diagnosis.

A static acceptance is provisional: the worker must independently check
actual parameter counts, FLOPs, shapes, numerical validity and execution.
No second model is loaded and no candidate code is executed by Reviewer.
"""
from __future__ import annotations

import ast
import json
import re
from agents.prompt_templates import ROLES
from agents.coder_agent import analyze_quality
from tools.candidate_validation import static_check


def extract_forward_body(code: str) -> str:
    """Recover forward's source with AST boundaries, not substring matching."""
    tree = ast.parse(code)
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef) and cls.name == 'HeuristicEnhancer':
            for method in cls.body:
                if isinstance(method, ast.FunctionDef) and method.name == 'forward':
                    return ast.get_source_segment(code, method) or ''
    return ''


def _qualified_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _qualified_name(node.value) + '.' + node.attr
    return ''


def rule_check(code: str) -> dict:
    """Detailed source-level diagnostics aligned to frozen-CNN constraints."""
    checks = []
    def record(name, passed, detail):
        checks.append({'rule': name, 'passed': bool(passed), 'detail': detail})
    try:
        tree = ast.parse(code)
    except (SyntaxError, TypeError) as exc:
        record('syntax', False, str(exc))
        return {'accepted': False, 'feedback': str(exc), 'checks': checks}
    record('syntax', True, 'Python syntax parsed')
    try:
        static_check(code)
        record('static_constraints', True, 'Approved imports and constructs')
    except (SyntaxError, ValueError) as exc:
        record('static_constraints', False, str(exc))
    quality = analyze_quality(code)
    record('enhancer_interface', quality.accepted,
           '; '.join(quality.errors) or 'HeuristicEnhancer forward interface')
    calls = {_qualified_name(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    # Additional checks are based on concrete calls, not comments/docstrings.
    train_calls = sorted(c for c in calls if c.split('.')[-1] in
                         {'backward', 'requires_grad_', 'zero_grad', 'optimizer', 'Adam', 'AdamW', 'SGD'})
    record('no_training', not train_calls, ', '.join(train_calls) or 'No recognized training calls')
    param_calls = sorted(c for c in calls if c.split('.')[-1] in {'Parameter', 'Linear', 'Conv2d'})
    record('non_parametric', not param_calls, ', '.join(param_calls) or 'No recognized parametric constructors')
    # Full spatial attention is explicitly disallowed; do not reject legitimate
    # 3x3 channel covariance products solely because they use H*W reductions.
    attention_calls = sorted(c for c in calls if c.split('.')[-1] in
                             {'MultiheadAttention', 'scaled_dot_product_attention', 'TransformerEncoder'})
    record('no_full_attention', not attention_calls, ', '.join(attention_calls) or 'No recognized attention calls')
    forbidden_defs = sorted(n.name for n in ast.walk(tree) if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                            and n.name in {'WaveformClassifier', 'train_model', 'evaluate_model'})
    record('no_classifier_replacement', not forbidden_defs, ', '.join(forbidden_defs) or 'Preprocessor only')
    errors = [f"{r['rule']}: {r['detail']}" for r in checks if not r['passed']]
    return {'accepted': not errors, 'feedback': '; '.join(errors) or 'Static review passed; runtime gates required.',
            'checks': checks, 'quality_observations': list(quality.observations),
            'runtime_checks_pending': ['registered_parameters', 'estimated_flops', 'shape', 'float32', 'determinism', 'finite_output']}


def parse_reviewer_text(raw: str) -> dict:
    """Fail closed on ambiguous responses, unlike the old default-SAFE parser."""
    if not isinstance(raw, str):
        raise ValueError('Reviewer response must be text')
    raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.S | re.I).strip()
    raw = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.I).strip()
    data = json.loads(raw)
    if not isinstance(data, dict) or type(data.get('accepted')) is not bool or not isinstance(data.get('feedback'), str):
        raise ValueError('Reviewer must return accepted boolean and feedback string')
    return data


class ReviewerAgent:
    """Independent rule review, with optional LLM diagnosis on same endpoint."""

    def __init__(self, client, use_llm_review=True):
        self.client = client
        self.use_llm_review = bool(use_llm_review)

    def build_prompt(self, code: str, report: dict) -> str:
        return '\n'.join([ROLES['common'], ROLES['reviewer'],
                          'Static review (runtime checks still pending):', json.dumps(report, ensure_ascii=False),
                          'Candidate source:', code])

    def review(self, code: str) -> dict:
        report = rule_check(code)
        report['method'] = 'rule_based'
        if not report['accepted'] or not self.use_llm_review:
            return report
        try:
            raw = self.client.invoke('reviewer', self.build_prompt(code, report))
            response = parse_reviewer_text(raw)
        except Exception as exc:
            return {**report, 'accepted': False, 'method': 'hybrid',
                    'feedback': f'LLM review unavailable or invalid: {exc}'}
        return {**report, 'accepted': response['accepted'], 'method': 'hybrid',
                'feedback': response['feedback'], 'llm_review': response}

    def rule_check(self, code: str) -> dict:
        return rule_check(code)
