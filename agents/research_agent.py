"""Knowledge-grounded Research Agent with frozen dual-domain retrieval.

Preserve the original equation/context extraction and evidence-fusion ideas,
with explicit preparation-only discovery and immutable experimental retrieval.
PDF text extraction is imperfect: equation detection is a documented heuristic,
not a claim of exact semantic separation. Every retrieved chunk has provenance.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from agents.corpus_builder import sha256
from agents.prompt_templates import ROLES

MATH = re.compile(
    r'\b(equation|theorem|lemma|covariance|eigenvalue|fourier|fft|wavelet|'
    r'whitening|normalization|normalisation|windowing|spectral|matrix|'
    r'transform|filtering|denoising|gradient|convolution)\b', re.I)
ARCH = re.compile(
    r'\b(architecture|network|backbone|layer|cnn|transformer|mobilenet|'
    r'classifier|classification|attention|inference|tensor|feature|model)\b', re.I)
# Legacy LaTeX-style equation delimiters plus conservative PDF text cues.
EQUATION = re.compile(
    r'\$\$.*?\$\$|(?<!\$)\$[^$\n]+\$(?!\$)|\\\[.*?\\\]|'
    r'\\begin\{(equation\*?|align\*?|eqnarray\*?)\}.*?\\end\{\1\}', re.S)
PDF_MATH_SYMBOL = re.compile(r'[∑∫∏√∂∇≤≥≈±≠]|\b\w+(?:\([^\n]{1,30}\))?\s*=\s*[^\n]+')


def chunks(text, size=800, overlap=150):
    """Deterministic character windows, with stable normalized-text offsets."""
    if not isinstance(size, int) or not isinstance(overlap, int) or size <= 0 or not 0 <= overlap < size:
        raise ValueError('Invalid chunk parameters')
    text = ' '.join(text.split())
    for start in range(0, len(text), size - overlap):
        yield start, text[start:start + size]
        if start + size >= len(text):
            break


def equation_spans(text: str) -> list[tuple[int, int]]:
    """Identify explicit equation blocks and equation-like extracted PDF lines."""
    spans = [(m.start(), m.end()) for m in EQUATION.finditer(text)]
    cursor = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        # A short equation-like line is a cue, not a proven equation. Avoid
        # classifying entire paragraphs or reference lists as formulas.
        if 0 < len(stripped) <= 180 and PDF_MATH_SYMBOL.search(stripped):
            spans.append((cursor, cursor + len(line)))
        cursor += len(line)
    merged = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def decouple_content(text: str, paper: str, page: int, *, size=800, overlap=150, context_radius=300) -> list[dict]:
    """Extract equation neighborhoods, then route remaining text into two streams.

    Equation contexts may overlap architecture prose; the record streams are
    distinct, not asserted to contain mutually exclusive semantic knowledge.
    If extraction loses equations, mathematical prose is still retrievable.
    """
    if context_radius < 0:
        raise ValueError('Equation context radius must be nonnegative')
    spans = equation_spans(text)
    docs = []
    def add(stream, source, start, content, span=None):
        if not content.strip():
            return
        row = {'id': f'{paper}:{page}:{source}:{start}', 'paper': paper,
               'page': page, 'stream': stream, 'source_type': source, 'text': content}
        if span is not None:
            row['equation_span_extracted_text'] = list(span)
        docs.append(row)
    # Keep the original ±300-character context principle, chunk long contexts.
    for lo, hi in spans:
        region = text[max(0, lo-context_radius):min(len(text), hi+context_radius)]
        for offset, content in chunks(region, size, overlap):
            add('math', f'equation_{lo}', offset, content, (lo, hi))
    # Remove the detected equation expressions from the architecture text.
    remaining, cursor = [], 0
    for lo, hi in spans:
        remaining.extend([text[cursor:lo], ' '])
        cursor = hi
    remaining.append(text[cursor:])
    for offset, content in chunks(''.join(remaining), size, overlap):
        math_hits = len(MATH.findall(content))
        arch_hits = len(ARCH.findall(content))
        stream = 'math' if math_hits > arch_hits else 'arch'
        add(stream, 'prose', offset, content)
    # Stable ordering, exact-content duplicate removal within each domain.
    seen, unique = set(), []
    for row in docs:
        key = (row['stream'], row['text'])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def load_corpus(cfg):
    """Verify frozen file identities before parsing; never fetch live records."""
    from pypdf import PdfReader
    r = cfg['rag']
    if r.get('mode', 'frozen') != 'frozen':
        raise ValueError('Experimental retrieval requires frozen mode; use discover_papers.py for discovery')
    root = Path(r['corpus'])
    lock = json.loads((root / 'corpus.lock.json').read_text())
    manifest = json.loads((root / 'corpus_manifest.json').read_text())
    papers = lock['papers']
    ids = [p['id'] for p in papers]
    if len(ids) != 10 or len(set(ids)) != 10 or ids != [p['id'] for p in manifest['papers']]:
        raise ValueError('Expected the same ten distinct papers as the locked manifest')
    if sha256(root / 'corpus_manifest.json') != lock['manifest_sha256']:
        raise ValueError('Manifest changed since corpus lock')
    if sha256(root / 'external_records.json') != lock['external_sha256']:
        raise ValueError('External records changed since corpus lock')
    external = json.loads((root / 'external_records.json').read_text())
    if not isinstance(external, list) or len(external) > 5:
        raise ValueError('Expected up to five frozen external records')
    if any(not isinstance(rec, dict) or not all(rec.get(k) for k in ('title','url','text')) for rec in external):
        raise ValueError('Invalid frozen external record')
    docs = []
    for paper in papers:
        path = root / paper['file']
        allowed_parents = {root.resolve(), (root / 'papers').resolve()}
        if path.resolve().parent not in allowed_parents or path.suffix.lower() != '.pdf':
            raise ValueError('Corpus PDF must be inside the corpus directory or papers subdirectory')
        if sha256(path) != paper['sha256']:
            raise ValueError(f'Corpus changed: {path}')
        reader = PdfReader(path)
        paper_docs = []
        for page, p in enumerate(reader.pages, 1):
            paper_docs.extend(decouple_content(p.extract_text() or '', paper['id'], page,
                size=r['chunk_size'], overlap=r['overlap'], context_radius=r.get('equation_context_chars', 300)))
        if not paper_docs:
            raise ValueError(f'No extractable text in locked paper {paper["id"]}')
        docs.extend(paper_docs)
    return docs, external, lock


class ResearchAgent:
    """Ingest documents, build independent FAISS indices, and fuse evidence."""
    def __init__(self, cfg, client=None):
        self.cfg = cfg
        self.client = client
        self.documents = None
        self.external_records = None
        self.lock = None
        self.embeddings = None
        self.vectors = None
        self.indices = {}

    def discover(self, session=None, use_llm=True):
        """Generate search queries and collect real provider metadata before experiments."""
        from agents.research_discovery import search_objective
        return search_objective(self.cfg['rag']['discovery'], self.client, session, use_llm)

    def prepare_knowledge_corpus(self, report, freeze=False):
        """Select and download ten actual PDFs; optionally freeze the completed snapshot."""
        from agents.research_discovery import build_from_report
        from agents.corpus_builder import lock_corpus
        rag = self.cfg['rag']
        result = build_from_report(rag['corpus'], report,
            max_attempts=rag['discovery'].get('max_download_attempts',40),
            external_limit=rag['external_limit'])
        if freeze:
            result['lock'] = lock_corpus(rag['corpus'])
        return result

    def ingest(self):
        self.documents, self.external_records, self.lock = load_corpus(self.cfg)
        return self.documents

    def _embed(self):
        from sentence_transformers import SentenceTransformer
        r = self.cfg['rag']
        self.embeddings = SentenceTransformer(r['embedding_model'], revision=r['embedding_revision'],
                                               device='cpu', local_files_only=True)
        self.vectors = np.ascontiguousarray(self.embeddings.encode(
            [d['text'] for d in self.documents], normalize_embeddings=True,
            show_progress_bar=False), dtype='float32')
        if not np.isfinite(self.vectors).all():
            raise ValueError('Non-finite document embeddings')

    def build_indices(self, mixed=False):
        import faiss
        if self.documents is None:
            self.ingest()
        if self.vectors is None:
            self._embed()
        r = self.cfg['rag']
        groups = {'mixed': list(range(len(self.documents)))} if mixed else {
            stream: [i for i, d in enumerate(self.documents) if d['stream'] == stream]
            for stream in ('arch', 'math')}
        self.indices = {}
        for name, ids in groups.items():
            k = r['top_k'] * (2 if name == 'mixed' else 1)
            if len(ids) < k:
                raise ValueError(f'Insufficient chunks in {name}: {len(ids)} < {k}')
            index = faiss.IndexFlatIP(self.vectors.shape[1])
            index.add(self.vectors[ids])
            self.indices[name] = (index, ids, k)
        return self.indices

    def _rank(self, query_vector, index, ids, k):
        # Retrieve all scores to resolve exact ties deterministically by ID.
        scores, positions = index.search(query_vector, len(ids))
        ranked = sorted(((float(s), ids[int(j)]) for s, j in zip(scores[0], positions[0]) if j >= 0),
                        key=lambda v: (-v[0], self.documents[v[1]]['id']))[:k]
        return [{**self.documents[i], 'similarity': score} for score, i in ranked]

    def retrieve(self, query, mixed=False):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Research query must not be empty')
        # Reverify lock on each retrieval, even if a ResearchAgent is reused.
        self.ingest()
        self.vectors = None
        self.build_indices(mixed=mixed)
        q = np.ascontiguousarray(self.embeddings.encode([query], normalize_embeddings=True), dtype='float32')
        if not np.isfinite(q).all():
            raise ValueError('Non-finite query embedding')
        selected = {name: self._rank(q, index, ids, k)
                    for name, (index, ids, k) in self.indices.items()}
        return {'query': query, 'retrieved': selected,
                'external_records': self.external_records[:self.cfg['rag']['external_limit']],
                'corpus_hashes': {p['id']: p['sha256'] for p in self.lock['papers']},
                'retrieval_metadata': {'mode': 'mixed' if mixed else 'dual',
                    'chunk_counts': {s: sum(d['stream']==s for d in self.documents) for s in ('arch','math')},
                    'embedding_model': self.cfg['rag']['embedding_model'],
                    'embedding_revision': self.cfg['rag']['embedding_revision'],
                    'segmentation': 'equation_context_and_prose_v3'}}

    @staticmethod
    def parse_design_record(raw, knowledge):
        """Keep actual evidence available if the LLM output is malformed."""
        try:
            cleaned = re.sub(r'<think>.*?</think>', '', raw, flags=re.S | re.I).strip()
            cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', cleaned, flags=re.I).strip()
            data = json.loads(cleaned)
            if not isinstance(data, dict) or not data:
                raise ValueError('Expected a JSON object')
            return data
        except (ValueError, TypeError, AttributeError):
            return {'parse_failure': True, 'retrieved_evidence': knowledge}

    def synthesize(self, knowledge):
        """Translate the retrieved evidence into a structured design record."""
        if self.client is None:
            raise ValueError('Research synthesis requires an LLM client')
        raw = self.client.invoke('research', ROLES['research'] + '\n' + json.dumps(knowledge))
        return self.parse_design_record(raw, knowledge)

    def analyze(self, query, mixed=False):
        """Convenience entry point; use separate methods when logging evidence."""
        knowledge = self.retrieve(query, mixed=mixed)
        return self.synthesize(knowledge)
