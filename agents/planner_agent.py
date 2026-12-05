"""Knowledge-grounded mutation planning for a frozen classifier.

The planner interprets validation history and diagnostic feedback; it does not
score candidates, change the classifier, or read held-out test measurements.
"""
from __future__ import annotations

import json
import math
import re
from agents.prompt_templates import ROLES


def _accuracy(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and 0 <= value <= 1:
            return float(value)
    return None


class PlannerAgent:
    def __init__(self, client):
        self.client = client

    @staticmethod
    def summarize_generation(record: dict | None) -> dict:
        """Summarize actual evaluated slots, including unsuccessful proposals."""
        if not record:
            return {'generation': None, 'evaluated_slots': 0, 'executable_slots': 0}
        candidates = record.get('candidates', [])
        scores = [_accuracy(c.get('accuracy')) for c in candidates if c.get('executable')]
        scores = [v for v in scores if v is not None]
        errors = [str(c['error']) for c in candidates if c.get('error')]
        return {
            'generation': record.get('generation'),
            'evaluated_slots': len(candidates),
            'executable_slots': len(scores),
            'best_slot_accuracy': max(scores) if scores else None,
            'mean_executable_accuracy': sum(scores) / len(scores) if scores else None,
            'failure_diagnostics': errors,
            'feedback_rule': record.get('feedback_rule'),
        }

    def analyze_memory(self, memory: dict) -> dict:
        """Prepare an interpretable state summary without inventing scores."""
        best = _accuracy(memory.get('best_validation_accuracy'))
        baseline = _accuracy(memory.get('baseline_validation_accuracy'))
        last = self.summarize_generation(memory.get('last_generation'))
        history = memory.get('generation_history', [])
        summaries = [self.summarize_generation(r) for r in history]
        return {
            'generation': memory.get('generation'),
            'baseline_validation_accuracy': baseline,
            'best_validation_accuracy': best,
            'improvement_over_baseline': best - baseline if best is not None and baseline is not None else None,
            'has_best_heuristic': bool(memory.get('best_code')),
            'last_generation_summary': last,
            'generation_summaries': summaries,
            'current_feedback': memory.get('feedback', ''),
        }

    def build_context(self, context: dict) -> dict:
        """Use retrieved evidence, champion source and observed diagnostics."""
        memory = context.get('memory') or {}
        return {'knowledge': context.get('knowledge', {}),
                'memory_analysis': self.analyze_memory(memory),
                'best_heuristic_code': memory.get('best_code'),
                'feedback': memory.get('feedback', ''),
                'strategy': context.get('strategy'),
                'constraints': context.get('constraints', {})}

    def build_prompt(self, context: dict) -> str:
        return '\n'.join([ROLES['common'], ROLES['planner'],
                          json.dumps(self.build_context(context), ensure_ascii=False, sort_keys=True)])

    @staticmethod
    def parse_plan(raw: str) -> str:
        """Support the original plain-English plan and optional structured JSON."""
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError('Planner returned an empty plan')
        raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.S | re.I).strip()
        cleaned = re.sub(r'^```(?:json|text)?\s*|\s*```$', '', raw, flags=re.I).strip()
        if not cleaned:
            raise ValueError('Planner returned no plan')
        try:
            parsed = json.loads(cleaned)
        except ValueError:
            return cleaned
        if isinstance(parsed, dict):
            steps = parsed.get('architecture_steps', parsed.get('mutation_steps', []))
            extra = parsed.get('instructions_for_coder', '')
            if isinstance(steps, list) and all(isinstance(s, str) for s in steps):
                text = '\n'.join(steps + ([extra] if isinstance(extra, str) and extra else []))
                if text.strip():
                    return text
        return cleaned

    def plan(self, context: dict) -> str:
        """One explicit planning call per generation; controller logs failures."""
        return self.parse_plan(self.client.invoke('planner', self.build_prompt(context)))
