"""Academic discovery adapters. Network access is explicit and preparation-only.

Use public metadata APIs, never scrape Google Scholar or bypass paywalls.
Record failures without logging credentials or secret-bearing request URLs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET

import requests

ARXIV = 'https://export.arxiv.org/api/query'
SEMANTIC = 'https://api.semanticscholar.org/graph/v1/paper/search'
IEEE = 'https://ieeexploreapi.ieee.org/api/v1/search/articles'
NS = {'a': 'http://www.w3.org/2005/Atom', 'arxiv': 'http://arxiv.org/schemas/atom'}


def clean(value):
    return ' '.join(str(value or '').split())


def title_key(value):
    return ''.join(c for c in unicodedata.normalize('NFKC', clean(value)).casefold() if c.isalnum())


def doi_key(value):
    return re.sub(r'^https?://(?:dx\.)?doi\.org/|^doi:\s*', '', clean(value), flags=re.I).lower()


def arxiv_key(value):
    value = re.sub(r'^https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/|^arxiv:', '', clean(value), flags=re.I)
    return re.sub(r'v\d+$', '', value.removesuffix('.pdf')) if re.fullmatch(r'(?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?(?:\.pdf)?', value, re.I) else ''


def identity_keys(row):
    keys = [('title', title_key(row.get('title'))), ('doi', doi_key(row.get('doi'))),
            ('arxiv', arxiv_key(row.get('arxiv_id') or row.get('id') or row.get('url')))]
    return {f'{kind}:{value}' for kind, value in keys if value}


def deduplicate_papers(rows):
    """Merge overlapping DOI/arXiv/title identities, including transitive matches."""
    groups = []
    for row in rows:
        keys = identity_keys(row)
        if not keys:
            continue
        matches = [g for g in groups if g[0] & keys]
        merged = [row]
        for g in matches:
            keys |= g[0]
            merged.extend(g[1])
            groups.remove(g)
        groups.append((keys, merged))
    out = []
    for keys, members in groups:
        # Keep a single actual abstract, not a generated or concatenated one.
        best = sorted(members, key=lambda r: (-len(r.get('text') or ''), r['source'], r['url']))[0]
        record = dict(best)
        for field in ('doi', 'arxiv_id', 'pdf_url', 'year', 'venue'):
            if not record.get(field):
                record[field] = next((r[field] for r in members if r.get(field)), None)
        record['sources'] = sorted({r['source'] for r in members})
        record['provenance'] = sorted({(r['source'], r['query'], r['url']) for r in members})
        record['identity_keys'] = sorted(keys)
        record['record_id'] = hashlib.sha256('|'.join(sorted(keys)).encode()).hexdigest()[:16]
        out.append(record)
    return out


SIGNAL = re.compile(r'\b(radar|waveform|modulation|radio|spectrogram|spwvd|wigner|time.frequency|rf|signal processing)\b', re.I)
METHOD = re.compile(r'\b(filter\w*|denois\w*|whiten\w*|covariance|fourier|fft|window\w*|normaliz\w*|grad.cam|mobilenet\w*|classification|preprocess\w*|noise|restoration|shrinkage|threshold\w*|neural network\w*)\b', re.I)


def filter_relevant_papers(rows, local_papers, allow_general_math=False):
    """Conservative lexical shortlist, not proof of scientific suitability."""
    local_keys = set().union(*(identity_keys(p) for p in local_papers))
    eligible = []
    for row in deduplicate_papers(rows):
        if set(row['identity_keys']) & local_keys or not row.get('text') or not row.get('url'):
            continue
        title, text = row['title'], row['text']
        signal = len(set(x.lower() for x in SIGNAL.findall(title+' '+text)))
        method = len(set(x.lower() for x in METHOD.findall(title+' '+text)))
        if not method or (not signal and not (allow_general_math and re.search(r"\b(image|time.series|covariance|whiten\w*|fourier|wavelet|normaliz\w*|restoration|denois\w*)\b", title+' '+text, re.I))):
            continue
        score = 3*len(SIGNAL.findall(title)) + 2*len(METHOD.findall(title)) + signal + method
        eligible.append({**row, 'relevance_score': score})
    return sorted(eligible, key=lambda r: (-r['relevance_score'], title_key(r['title']), r['record_id']))


class AcademicSearch:
    """Independent adapters, bounded queries, rate pacing and source diagnostics."""
    def __init__(self, config, session=None, sleeper=time.sleep):
        self.cfg = config
        self.session = session or requests.Session()
        self.sleep = sleeper
        self.last_request = {}

    def _get(self, provider, url, params, headers=None):
        delay = max(3.0 if provider == 'arxiv' else 1.0, float(self.cfg.get('request_interval_seconds', 3)))
        if provider in self.last_request:
            self.sleep(max(0, delay - (time.monotonic() - self.last_request[provider])))
        self.last_request[provider] = time.monotonic()
        response = self.session.get(url, params=params, headers={'User-Agent': 'HeuriAgent-research/4.0', **(headers or {})}, timeout=self.cfg.get('timeout_seconds', 30))
        response.raise_for_status()
        return response

    def search_arxiv(self, query, limit):
        # The queries in configuration are plain words; no arbitrary API syntax.
        words = re.findall(r'[\w-]+', query)
        if not words:
            raise ValueError('Empty arXiv query')
        expression = ' AND '.join('all:'+w for w in words)
        response = self._get('arxiv', ARXIV, {'search_query': expression, 'start': 0, 'max_results': limit, 'sortBy': 'relevance'})
        root = ET.fromstring(response.content)
        rows = []
        for item in root.findall('a:entry', NS):
            get = lambda name: clean(item.findtext(name, default='', namespaces=NS))
            url = get('a:id').replace('http://', 'https://', 1)
            if not arxiv_key(url):
                continue
            pdf = next((link.get('href') for link in item.findall('a:link', NS) if link.get('title') == 'pdf'), None)
            rows.append(dict(source='arxiv', query=query, title=get('a:title'), text=get('a:summary'), url=url,
                arxiv_id=url.split('/abs/',1)[-1], doi=get('arxiv:doi'), year=get('a:published')[:4],
                authors=[clean(a.findtext('a:name', namespaces=NS)) for a in item.findall('a:author', NS)],
                venue=get('arxiv:journal_ref'), pdf_url=pdf.replace('http://','https://',1) if pdf else None))
        return rows

    def search_semantic_scholar(self, query, limit):
        key = os.getenv('SEMANTIC_SCHOLAR_API_KEY')
        response = self._get('semantic_scholar', SEMANTIC, {'query': query, 'limit': limit,
            'fields': 'paperId,title,abstract,url,year,authors,venue,externalIds,openAccessPdf'}, {'x-api-key':key} if key else {})
        rows = []
        for p in response.json().get('data', []):
            ids = p.get('externalIds') or {}
            rows.append(dict(source='semantic_scholar',query=query,title=clean(p.get('title')),text=clean(p.get('abstract')),
                url=p.get('url') or ('https://www.semanticscholar.org/paper/'+p['paperId'] if p.get('paperId') else ''),
                arxiv_id=ids.get('ArXiv'),doi=ids.get('DOI'),year=p.get('year'),venue=p.get('venue'),
                authors=[a.get('name','') for a in p.get('authors') or []],pdf_url=(p.get('openAccessPdf') or {}).get('url')))
        return rows

    def search_ieee_xplore(self, query, limit):
        key = os.getenv('IEEE_XPLORE_API_KEY')
        if not key:
            raise ValueError('IEEE_XPLORE_API_KEY is missing')
        response = self._get('ieee_xplore', IEEE, {'apikey':key,'querytext':query,'max_records':limit,'start_record':1,'format':'json'})
        rows = []
        for p in response.json().get('articles', []):
            access = clean(p.get('access_type')).lower().replace(' ','_')
            rows.append(dict(source='ieee_xplore',query=query,title=clean(p.get('title')),text=clean(p.get('abstract')),
                url=p.get('abstract_url') or ('https://ieeexplore.ieee.org/document/'+str(p['article_number']) if p.get('article_number') else ''),
                doi=p.get('doi'),year=p.get('publication_year'),venue=p.get('publication_title'),
                authors=[a.get('full_name','') for a in (p.get('authors') or {}).get('authors',[])],
                pdf_url=p.get('pdf_url') if access in ('open_access','openaccess') else None))
        return rows

    def discover(self, local_papers):
        limit = int(self.cfg.get('results_per_query', 10))
        if not 1 <= limit <= 25:
            raise ValueError('results_per_query must be between 1 and 25')
        queries = self.cfg['queries']
        if not isinstance(queries,list) or not 1 <= len(queries) <= 10 or any(not isinstance(q,str) or not q.strip() for q in queries):
            raise ValueError('Provide 1–10 non-empty search queries')
        methods = {'arxiv':self.search_arxiv,'semantic_scholar':self.search_semantic_scholar,'ieee_xplore':self.search_ieee_xplore}
        rows, diagnostics = [], []
        for provider, search in methods.items():
            if not self.cfg['sources'].get(provider,False):
                continue
            for query in queries:
                try:
                    found = search(query,limit)
                    rows.extend(r for r in found if r.get('title') and r.get('url'))
                    diagnostics.append(dict(source=provider,query=query,status='ok',count=len(found)))
                except Exception as exc:
                    # HTTP exception strings may include the IEEE key in the URL.
                    status = getattr(getattr(exc,'response',None),'status_code',None)
                    missing = provider=='ieee_xplore' and not os.getenv('IEEE_XPLORE_API_KEY')
                    diagnostics.append(dict(source=provider,query=query,status='skipped_missing_key' if missing else 'failed',error_type=type(exc).__name__,http_status=status))
        return dict(schema_version=1,created_at=datetime.now(timezone.utc).isoformat(),
                    purpose='new_discovery_not_historical',queries=queries,diagnostics=diagnostics,
                    raw_record_count=len(rows),candidates=filter_relevant_papers(rows,local_papers,self.cfg.get('allow_general_math',False)))


def freeze_external_records(root, report, selected_ids, limit=5):
    """Explicit approval only. Never overwrite a locked or existing nonempty snapshot."""
    root = Path(root)
    if (root/'corpus.lock.json').exists():
        raise FileExistsError('Corpus already locked; create a new corpus directory')
    target = root/'external_records.json'
    if target.exists() and json.loads(target.read_text(encoding='utf8')) != []:
        raise FileExistsError('External records already exist; use a new corpus version')
    if not 1 <= len(selected_ids) <= min(5,limit) or len(set(selected_ids)) != len(selected_ids):
        raise ValueError('Approve 1–5 distinct external record IDs')
    candidates = {r['record_id']:r for r in report['candidates']}
    manifest = json.loads((root/'corpus_manifest.json').read_text(encoding='utf8'))
    local_keys = set().union(*(identity_keys(p) for p in manifest['papers']))
    selected = []
    for rid in selected_ids:
        if rid not in candidates:
            raise ValueError(f'Unknown record: {rid}')
        row = candidates[rid]
        if identity_keys(row) & local_keys or set(row.get('identity_keys',[])) & local_keys:
            raise ValueError('External paper duplicates a local paper')
        if not all(row.get(k) for k in ('title','url','text')):
            raise ValueError('Incomplete academic record')
        selected.append({**row,'retrieved_at':report['created_at'],'text_type':'provider_abstract','approval':'explicit_selection'})
    if len(deduplicate_papers(selected)) != len(selected):
        raise ValueError('Duplicate external papers')
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(selected,indent=2,ensure_ascii=False),encoding='utf8')
    temporary.replace(target)
    return selected
