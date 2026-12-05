"""Research Agent preparation: objective → LLM queries → verified API evidence.

The LLM generates search phrases, never paper identities or download URLs.
Selection uses a deterministic topical ranking over returned metadata, with
coverage across multiple operator families. Actual PDF identity is checked.
"""
from __future__ import annotations

import json
import re
import tempfile
import shutil
from datetime import datetime, timezone
from pathlib import Path

from agents.academic_sources import AcademicSearch, identity_keys, title_key
from agents.corpus_builder import (CORPUS_SIZE, require_unlocked, read_json,
    write_json, download_pdf, sha256, verify_pdf, validate_entries, lock_corpus)

QUERY_PROMPT = '''You are the Research Agent for a scientific heuristic-search framework.
Propose concise academic search phrases for the given research objective.
Cover architectural guidance (lightweight, residual and shape-preserving
processing) and mathematical operators (time-frequency enhancement, statistical
normalization, windowing, spectral filtering, covariance regularization and
noise suppression). Seek diverse methods, not a preselected final heuristic.
Use 2–5 meaningful words per query, no Boolean syntax, titles, citations, DOI,
URLs, or invented papers. Return JSON only: {"queries": ["..."]}.
Return 6–10 distinct English queries.''' 

FAMILIES = {
    'waveform_architecture': r'\b(radar|waveform|modulation|spectrogram|radio)\b.*\b(classif\w*|recognit\w*|network\w*)\b|\b(classif\w*|recognit\w*)\b.*\b(radar|waveform|modulation|spectrogram|radio)\b',
    'residual_lightweight': r'\b(residual|lightweight|identity mapping|efficient network|parameter.free)\b',
    'spectral_filtering': r'\b(fourier|fft|spectral|frequency.domain|filter\w*)\b',
    'normalization': r'\b(normaliz\w*|normalis\w*|standardiz\w*|robust statistic\w*)\b',
    'covariance_whitening': r'\b(whiten\w*|covariance|decorrelat\w*|eigenvalue\w*)\b',
    'temporal_windowing': r'\b(window\w*|taper\w*|time.frequency|wavelet\w*|wigner|spwvd)\b',
    'noise_suppression': r'\b(denois\w*|noise suppression|shrinkage|threshold\w*|restoration)\b',
}
FAMILIES = {k:re.compile(v,re.I) for k,v in FAMILIES.items()}


def parse_queries(raw):
    raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.S|re.I).strip()
    raw = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.I)
    queries = json.loads(raw)['queries']
    if not isinstance(queries,list):
        raise ValueError('Expected a JSON query list')
    out=[]
    for q in queries:
        if not isinstance(q,str) or not re.fullmatch(r'[A-Za-z0-9 -]{5,85}',q.strip()):
            raise ValueError('Invalid search phrase')
        q=' '.join(q.strip().split())
        if not 2<=len(q.split())<=7:
            raise ValueError('Query length outside bounds')
        if q.casefold() not in {v.casefold() for v in out}:
            out.append(q)
    if not 6<=len(out)<=10:
        raise ValueError('Require 6–10 distinct queries')
    return out


def query_plan(config, client, use_llm=True):
    objective=config['objective']
    if use_llm:
        if client is None:
            raise ValueError('LLM query planning needs a configured local client')
        raw=client.invoke('research_discovery', QUERY_PROMPT+'\nResearch objective: '+objective)
        # Fail explicitly rather than pretending the LLM produced fallback queries.
        return {'objective':objective,'queries':parse_queries(raw),'query_source':'local_llm','raw_query_response':raw}
    return {'objective':objective,'queries':config['queries'],'query_source':'configured_queries'}


def enrich_candidates(rows, config):
    """Filter by configured publication years and domain-relevant operator cues."""
    output=[]
    for row in rows:
        try: year=int(row.get('year'))
        except (TypeError,ValueError): continue
        if not config['year_min']<=year<=config['year_max']:
            continue
        title=row['title']; body=row['text']; combined=title+' '+body
        families=[k for k,p in FAMILIES.items() if p.search(combined)]
        if not families: continue
        # Broad image/signal-processing methods can be relevant even without radar.
        direct=bool(re.search(r'\b(radar|waveform|modulation|spectrogram|time.frequency|signal processing)\b',combined,re.I))
        title_hits=sum(bool(p.search(title)) for p in FAMILIES.values())
        score=int(row['relevance_score'])+3*title_hits+2*len(families)+3*int(direct)
        output.append({**row,'year':year,'topics':families,'selection_score':score})
    return sorted(output,key=lambda r:(-r['selection_score'],-r['year'],title_key(r['title']),r['record_id']))


def search_objective(config, client, session=None, use_llm=True):
    plan=query_plan(config,client,use_llm)
    api_config={**config,'queries':plan['queries'],'allow_general_math':True}
    report=AcademicSearch(api_config,session=session).discover([])
    report.update(plan)
    report['year_range']=[config['year_min'],config['year_max']]
    report['candidates']=enrich_candidates(report['candidates'],config)
    return report


def ranked_for_coverage(rows):
    """Greedy ranking adds topic coverage without requiring a hardcoded paper list."""
    remaining=list(rows); covered=set()
    while remaining:
        best=min(remaining,key=lambda r:(-(r['selection_score']+4*len(set(r['topics'])-covered)),
            -r['year'],title_key(r['title']),r['record_id']))
        remaining.remove(best)
        covered.update(best['topics'])
        yield best


def select_external(report, local_papers, limit=5):
    keys=set().union(*(identity_keys(p)|set(p.get('identity_keys',[])) for p in local_papers))
    result=[]
    for r in report['candidates']:
        identity=identity_keys(r)|set(r.get('identity_keys',[]))
        if keys & identity or not all(r.get(k) for k in ('title','url','text')):
            continue
        result.append({**r,'retrieved_at':report['created_at'],'text_type':'provider_abstract','approval':'automatic_ranked_selection'})
        keys |= identity
        if len(result)>=limit: break
    return result if limit else []


def build_from_report(root, report, *, max_attempts=40, external_limit=5, downloader=download_pdf):
    """Download ten successful distinct PDFs; preserve manual files and locked snapshots.

    Failed downloads are recorded; a partial selection is never committed as
    a complete corpus. Use a fresh corpus directory for a different snapshot.
    """
    root=Path(root); root.mkdir(parents=True,exist_ok=True); require_unlocked(root)
    folder=root/'papers'; folder.mkdir(exist_ok=True)
    if any(p.is_file() and p.suffix.lower()=='.pdf' for p in folder.iterdir()):
        raise FileExistsError('papers/ already contains PDFs; use manual registration or a new corpus')
    if read_json(root/'corpus_manifest.json',{'papers':[]})['papers'] or read_json(root/'external_records.json',[]):
        raise FileExistsError('Existing registered papers/external records; use a new corpus')
    attempts=[]; entries=[]; seen_hashes=set()
    report_path=root/'automatic_selection_report.json'
    if report_path.exists():
        raise FileExistsError('Selection report exists; keep it and use a new corpus directory for another attempt')
    with tempfile.TemporaryDirectory(prefix='heuri_corpus_',dir=root) as temp:
        staged=Path(temp); (staged/'papers').mkdir()
        for r in ranked_for_coverage(report['candidates']):
            if len(entries)==CORPUS_SIZE or len(attempts)>=max_attempts: break
            if not r.get('pdf_url'): continue
            if not re.fullmatch(r'[0-9a-f]{16}',r['record_id']):
                raise ValueError('Invalid discovery record ID')
            file=staged/'papers'/f"{r['record_id']}.pdf"
            try:
                actual_url=downloader(r,file)
                reader=verify_pdf(file); digest=sha256(file)
                if digest in seen_hashes:
                    raise ValueError('Duplicate PDF content')
                seen_hashes.add(digest)
                entries.append({**r,'id':r['record_id'],'file':file.relative_to(staged).as_posix(),
                    'sha256':digest,'pages':len(reader.pages),'downloaded_from':actual_url,
                    'downloaded_at':datetime.now(timezone.utc).isoformat(),'title_source':'provider_metadata_checked_against_pdf'})
                attempts.append({'record_id':r['record_id'],'title':r['title'],'status':'downloaded'})
            except Exception as exc:
                file.unlink(missing_ok=True)
                attempts.append({'record_id':r['record_id'],'title':r['title'],'status':'failed','error_type':type(exc).__name__})
        write_json(report_path,{'purpose':'new_corpus_not_historical','discovery':report,'attempts':attempts,
                    'selected_count':len(entries),'selected_ids':[r['id'] for r in entries]})
        if len(entries)!=CORPUS_SIZE:
            raise RuntimeError(f'Only {len(entries)}/10 PDFs downloaded; no corpus committed. See {report_path}.')
        # Validate the complete staged corpus before publishing any selected files.
        validate_entries(staged,entries)
        external=select_external(report,entries,external_limit)
        require_unlocked(root)
        for p in entries:
            shutil.move(str(staged/p['file']),str(root/p['file']))
        write_json(root/'corpus_manifest.json',{'status':'automatic_revision_corpus_not_historical','papers':entries})
        write_json(root/'external_records.json',external)
    return {'papers':entries,'external_records':external,'selection_report':str(report_path)}
