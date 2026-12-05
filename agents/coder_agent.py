"""Constraint-aware mathematical heuristic synthesis and repair.

The original Coder's strategy library, parsing, quality analysis and bounded
regeneration are explicit here. Code is never executed inside this agent.
The independent worker remains the authority on runtime shape, parameters,
FLOPs and deterministic execution. No historical champion is injected.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agents.prompt_templates import ROLES
from tools.candidate_validation import static_check

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = json.loads((ROOT / 'prompts' / 'strategies.json').read_text())
ADVANCED = {'fft', 'fft2', 'rfft2', 'irfft2', 'eigh', 'svd', 'matmul',
            'einsum', 'hann_window', 'hamming_window', 'bmm', 'mm'}


class GenerationError(ValueError):
    """No valid source was obtained within the configured internal attempts."""


def select_strategy(generation: int, slot: int, population: int) -> dict:
    """A fixed rotation shared by all ablations (not selected by test scores)."""
    if min(generation, slot, population) < 1:
        raise ValueError('Generation, slot and population must be positive')
    idx = ((generation - 1) * population + slot - 1) % len(STRATEGIES)
    return dict(STRATEGIES[idx])


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _call_name(node.value) + '.' + node.attr
    return ''


def _enhancer(tree: ast.Module) -> ast.ClassDef:
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'HeuristicEnhancer']
    if len(classes) != 1:
        raise ValueError('Exactly one HeuristicEnhancer class is required')
    return classes[0]


def parse_heuristic_function(text: str) -> str:
    """Parse one Python response; add only missing conventional safe imports.

    Unlike the legacy parser, do not silently inject strategy coefficients or
    remove potentially meaningful code. Reject ambiguous multiple candidates.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Empty model response')
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S | re.I).strip()
    blocks = re.findall(r'```(?:python|py)?[ \t]*\n(.*?)```', text, re.S | re.I)
    if len(blocks) > 1:
        raise ValueError('Return exactly one Python candidate')
    code = (blocks[0] if blocks else text).strip()
    tree = ast.parse(code)
    _enhancer(tree)
    aliases = {a.asname or a.name.split('.')[0]
               for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
               for a in n.names}
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    conventional = {'torch': 'import torch', 'nn': 'import torch.nn as nn',
                    'F': 'import torch.nn.functional as F', 'math': 'import math'}
    # Do not move imports ahead of a module docstring; no other auto-repairs.
    additions = [line for name, line in conventional.items()
                 if name in used and name not in aliases]
    if additions:
        code = '\n'.join(additions) + '\n' + code
    static_check(code)
    return code.rstrip() + '\n'


@dataclass(frozen=True)
class QualityReport:
    accepted: bool
    errors: tuple[str, ...] = ()
    observations: tuple[str, ...] = ()
    reachable_methods: tuple[str, ...] = ()
    operators: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {'accepted': self.accepted, 'errors': list(self.errors),
                'observations': list(self.observations),
                'reachable_methods': list(self.reachable_methods),
                'operators': list(self.operators)}


def inspect_forward(tree: ast.Module) -> tuple[dict, list, set]:
    """Traverse helpers reachable from forward, not imports or dead methods.

    This is a conservative syntactic analysis, not a proof of execution.
    Runtime validation is mandatory even for an accepted report.
    """
    cls = _enhancer(tree)
    methods = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}
    if 'forward' not in methods:
        raise ValueError('Missing forward method')
    visited, calls, queue = set(), set(), ['forward']
    while queue:
        name = queue.pop()
        if name in visited:
            continue
        visited.add(name)
        for n in ast.walk(methods[name]):
            if isinstance(n, ast.Call):
                target = _call_name(n.func)
                calls.add(target)
                if target.startswith('self.') and target[5:] in methods:
                    queue.append(target[5:])
    return methods, sorted(visited), calls


def analyze_quality(code: str) -> QualityReport:
    """Restore quality diagnostics without imposing undocumented search gates."""
    try:
        tree = static_check(code)
        methods, reachable, calls = inspect_forward(tree)
    except (SyntaxError, ValueError) as exc:
        return QualityReport(False, (str(exc),))
    errors, notes = [], []
    forward = methods['forward']
    positional = forward.args.posonlyargs + forward.args.args
    if len(positional) != 2 or forward.args.vararg or forward.args.kwarg:
        errors.append('forward must accept self and one input tensor')
    returns = [n.value for n in ast.walk(forward) if isinstance(n, ast.Return)]
    if not returns or all(v is None for v in returns):
        errors.append('forward has no returned tensor')
    if any(isinstance(n, ast.Constant) and n.value is Ellipsis
           for method in reachable for n in ast.walk(methods[method])):
        errors.append('Unimplemented ellipsis in reachable method')
    input_name = positional[1].arg if len(positional) > 1 else 'x'
    if returns and all(isinstance(v, ast.Name) and v.id == input_name for v in returns):
        # Could be an in-place update; retain as diagnostic rather than claim
        # proof of identity. Runtime gate independently checks input mutation.
        notes.append('Forward returns input by name; inspect identity/in-place updates')
    advanced = sorted(c for c in calls if set(c.split('.')) & ADVANCED)
    if not advanced:
        notes.append('No FFT/linalg/window call reachable from forward; simple transforms are allowed')
    if len(reachable) < 4:
        notes.append('Compact implementation; helper count is not a validity criterion')
    if any('adaptiveavgpool' in c.lower() for c in calls) and not advanced:
        notes.append('Check whether channel gating alone provides useful refinement')
    if advanced and not any(c.endswith('.float') for c in calls):
        notes.append('Verify float32 FFT/linalg execution in worker')
    return QualityReport(not errors, tuple(errors), tuple(notes), tuple(reachable), tuple(sorted(calls)))


class CoderAgent:
    """Build a plan-specific prompt and perform bounded source regeneration."""

    def __init__(self, client):
        self.client = client

    def build_prompt(self, context: dict, errors: list[str]) -> str:
        # Preserve full best code and failed code rather than truncate mid-method.
        task = 'Repair the rejected candidate' if context.get('failed_code') else 'Generate a new candidate'
        sections = [ROLES['common'], ROLES['coder'], 'Task: ' + task,
                    'Scientific context and mutation plan:',
                    json.dumps(context, ensure_ascii=False, sort_keys=True),
                    'Prior rejection diagnostics:', json.dumps(errors, ensure_ascii=False)]
        return '\n'.join(sections)

    def generate(self, context: dict, errors: list[str]) -> str:
        """One model call. Public entry point retained for compatibility."""
        return self.client.invoke('coder', self.build_prompt(context, errors))

    def quality_check(self, code: str) -> QualityReport:
        return analyze_quality(code)

    def design_code(self, context: dict, errors: list[str], *, max_attempts: int,
                    on_attempt: Callable[[int, dict], None] | None = None) -> str:
        """Internal retry loop, called once per outer Reviewer round.

        The caller owns the 3-round outer limit and fallback decision. This
        method never returns a fallback that could masquerade as generated code.
        """
        if max_attempts < 1:
            raise ValueError('max_attempts must be positive')
        for attempt in range(max_attempts):
            row = {'attempt': attempt + 1, 'accepted': False}
            try:
                raw = self.generate(context, errors)
                code = parse_heuristic_function(raw)
                report = self.quality_check(code)
                row.update(code=code, quality=report.as_dict(), accepted=report.accepted)
                if not report.accepted:
                    raise GenerationError('; '.join(report.errors))
            except Exception as exc:
                errors.append(str(exc))
                row.update(error=str(exc), accepted=False)
            if on_attempt:
                on_attempt(attempt, row)
            if row['accepted']:
                return code
        raise GenerationError('Internal generation attempts exhausted')
