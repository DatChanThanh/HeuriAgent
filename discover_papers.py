"""Preparation-only academic discovery and optional automatic corpus construction."""
import argparse
import json
from pathlib import Path
from agents.academic_sources import freeze_external_records
from agents.research_agent import ResearchAgent
from agents.research_discovery import select_external
from agents.corpus_builder import require_unlocked, read_json, write_json
from agents.llm_client import LLMClient


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/default.json')
    p.add_argument('--corpus',help='Use a fresh corpus directory instead of the configured path')
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('search','auto'):
        s=sub.add_parser(name)
        s.add_argument('--output',default='discovery_report.json')
        s.add_argument('--configured-queries',action='store_true',help='Do not call local LLM; use fixed configured phrases')
        if name=='auto': s.add_argument('--freeze',action='store_true',help='Freeze only after ten verified PDFs are downloaded')
    build=sub.add_parser('build-from-report'); build.add_argument('--report',default='discovery_report.json'); build.add_argument('--freeze',action='store_true')
    ext=sub.add_parser('freeze-external'); ext.add_argument('--report',default='discovery_report.json'); ext.add_argument('--ids',nargs='+',required=True)
    ext_auto=sub.add_parser('select-external'); ext_auto.add_argument('--report',default='discovery_report.json')
    a=p.parse_args(); cfg=json.loads(Path(a.config).read_text(encoding='utf8'))
    if a.corpus: cfg['rag']['corpus']=a.corpus
    root=Path(cfg['rag']['corpus']); researcher=ResearchAgent(cfg)
    if a.command in ('search','auto'):
        path=Path(a.output)
        if path.exists(): p.error('Report already exists; choose another --output')
        if a.command=='auto':
            require_unlocked(root)
            folder=root/'papers'
            if folder.exists() and any(x.suffix.lower()=='.pdf' for x in folder.iterdir()):
                p.error('papers/ already contains PDFs; use --manual or another --corpus')
        if not a.configured_queries:
            researcher.client=LLMClient(cfg,path.with_suffix('.llm_calls.jsonl'))
        report=researcher.discover(use_llm=not a.configured_queries)
        write_json(path,report)
        for row in report['candidates'][:20]:
            print(row['record_id'],row['selection_score'],row['year'],row['title'])
        for status in report['diagnostics']:
            if status['status']!='ok': print('Source diagnostic:',status)
        print('Candidates:',len(report['candidates']),'Report:',path)
        if not report['candidates']: return 1
        if a.command=='auto':
            result=researcher.prepare_knowledge_corpus(report,freeze=a.freeze)
            print('Downloaded:',len(result['papers']),'External:',len(result['external_records']),'Frozen:',a.freeze)
    elif a.command=='build-from-report':
        report=read_json(Path(a.report)); result=researcher.prepare_knowledge_corpus(report,freeze=a.freeze)
        print('Downloaded:',len(result['papers']),'External:',len(result['external_records']),'Frozen:',a.freeze)
    elif a.command=='freeze-external':
        records=freeze_external_records(root,read_json(Path(a.report)),a.ids,cfg['rag']['external_limit'])
        print('Approved:',len(records))
    else:
        require_unlocked(root)
        target=root/'external_records.json'
        if read_json(target,[]): raise FileExistsError('Existing external records')
        manifest=read_json(root/'corpus_manifest.json')
        if not manifest or len(manifest['papers'])!=10: raise ValueError('Register ten local papers first')
        records=select_external(read_json(Path(a.report)),manifest['papers'],cfg['rag']['external_limit'])
        write_json(target,records); print('Selected external records:',len(records))
    return 0

if __name__=='__main__': raise SystemExit(main())
