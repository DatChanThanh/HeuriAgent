"""Register any ten manually supplied PDFs, verify and freeze the corpus."""
import argparse
from pathlib import Path
from agents.corpus_builder import (sha256, verify_pdf, manual_manifest, validate_entries,
                                   lock_corpus, write_json, read_json)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',default='knowledge_base_v2')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--manual',action='store_true',help='Register any ten PDF filenames in papers/')
    mode.add_argument('--status',action='store_true')
    mode.add_argument('--lock',action='store_true',help='Freeze a registered manifest and external records')
    args=p.parse_args(); root=Path(args.corpus)
    if args.status:
        folder=root/'papers'
        paths=sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower()=='.pdf') if folder.exists() else []
        valid=0
        for path in paths:
            try:
                verify_pdf(path); valid+=1; print('[OK]',path.name)
            except Exception as exc: print('[INVALID]',path.name,type(exc).__name__)
        print(f'Readable PDFs: {valid}/10; total PDFs: {len(paths)}')
        manifest=read_json(root/'corpus_manifest.json',{'papers':[]})
        print('Registered:',len(manifest['papers']),'Frozen:',(root/'corpus.lock.json').exists())
        if (root/'corpus.lock.json').exists():
            from agents.research_agent import load_corpus
            # Status validates file and manifest hashes without requiring embeddings.
            lock=read_json(root/'corpus.lock.json'); validate_entries(root,lock['papers'])
            if sha256(root/'corpus_manifest.json')!=lock['manifest_sha256'] or sha256(root/'external_records.json')!=lock['external_sha256']:
                raise ValueError('Frozen metadata changed')
        return 0 if valid==len(paths)==10 else 1
    if args.manual:
        manifest=manual_manifest(root); write_json(root/'corpus_manifest.json',manifest)
        print('Registered ten PDFs. Review corpus_manifest.json; add metadata if needed. Run --lock to freeze.')
        return 0
    lock=lock_corpus(root)
    print('Frozen',len(lock['papers']),'PDFs; external record hash:',lock['external_sha256'])
    return 0

if __name__=='__main__':
    raise SystemExit(main())
