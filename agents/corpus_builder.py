"""Prepare a new ten-paper corpus; no live access from experimental retrieval.

Manual PDFs and automatic discovery are independent entry points. No guessed
bibliographic facts or historical records are manufactured. A frozen snapshot
can only be created from ten distinct, readable PDFs.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import socket
import tempfile
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from datetime import datetime, timezone

import requests
from pypdf import PdfReader
from agents.academic_sources import identity_keys, title_key, doi_key

CORPUS_SIZE = 10
MAX_PDF_BYTES = 60 * 1024 * 1024


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path, default=None):
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else default


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write('\n')
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def require_unlocked(root):
    if (Path(root) / 'corpus.lock.json').exists():
        raise FileExistsError('Corpus is frozen; use a new corpus directory, not an overwrite.')


def verify_pdf(path):
    path = Path(path)
    if not 0 < path.stat().st_size <= MAX_PDF_BYTES:
        raise ValueError('PDF file size outside allowed range')
    with path.open('rb') as f:
        if f.read(5) != b'%PDF-':
            raise ValueError(f'Not a PDF: {path.name}')
    reader = PdfReader(path)
    if not len(reader.pages) or not any((p.extract_text() or '').strip() for p in reader.pages):
        raise ValueError(f'PDF has no extractable text: {path.name}')
    return reader


def pdf_title(reader):
    meta = reader.metadata or {}
    title = ' '.join(str(meta.get('/Title') or '').split())
    return title if title and title.lower() not in ('untitled', 'unknown') else None


def title_matches(reader, expected):
    """Conservative identity check, not proof of authorship or publication status."""
    key = title_key(expected)
    if not key:
        return False
    first = reader.pages[0].extract_text() or ''
    if key in title_key(first) or key == title_key(pdf_title(reader)):
        return True
    # Handle hyphenation/line breaks and minor formatting differences.
    tokens = set(re.findall(r'\w+', expected.casefold()))
    extracted = set(re.findall(r'\w+', (first + ' ' + (pdf_title(reader) or '')).casefold()))
    return len(tokens) >= 4 and len(tokens & extracted) / len(tokens) >= .9


def _public_https(url):
    p = urlsplit(url)
    if p.scheme != 'https' or not p.hostname or p.username or p.password or p.port not in (None, 443):
        raise ValueError('Only public HTTPS PDF URLs are accepted')
    for info in socket.getaddrinfo(p.hostname, 443, type=socket.SOCK_STREAM):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ValueError('Private or non-public PDF destination')


def download_pdf(record, path, session=None):
    """Use only provider-supplied open-access links, bounded size and redirects."""
    url = record.get('pdf_url')
    if not url:
        raise ValueError('No open-access PDF URL')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    session = session or requests.Session()
    try:
        for _ in range(6):
            _public_https(url)
            with session.get(url, stream=True, timeout=(15, 90), allow_redirects=False,
                             headers={'User-Agent':'HeuriAgent corpus preparation/5.0'}) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers['Location'])
                    continue
                response.raise_for_status()
                size = 0
                with tmp.open('wb') as f:
                    for block in response.iter_content(1024 * 1024):
                        size += len(block)
                        if size > MAX_PDF_BYTES:
                            raise ValueError('PDF exceeds size limit')
                        f.write(block)
                reader = verify_pdf(tmp)
                if not title_matches(reader, record['title']):
                    raise ValueError('PDF text does not match candidate title; inspect manually')
                tmp.replace(path)
                return url
        raise ValueError('Too many redirects')
    finally:
        tmp.unlink(missing_ok=True)


def manual_manifest(root):
    """Register filenames without imposing a preselected list or arXiv IDs.

    Optional manual_metadata.json maps exact filenames to user-verified
    title, authors, year, DOI, URL, etc. Missing metadata stays missing.
    """
    root = Path(root)
    require_unlocked(root)
    folder = root / 'papers'
    folder.mkdir(parents=True, exist_ok=True)
    paths = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower()=='.pdf'), key=lambda p:p.name.casefold())
    if len(paths) != CORPUS_SIZE:
        raise ValueError(f'Expected exactly {CORPUS_SIZE} PDFs in {folder}; found {len(paths)}')
    metadata = read_json(root/'manual_metadata.json', {})
    if not isinstance(metadata, dict) or set(metadata) - {p.name for p in paths}:
        raise ValueError('manual_metadata.json must map existing PDF filenames to metadata objects')
    entries = []
    for path in paths:
        if path.is_symlink():
            raise ValueError('Use actual PDF files, not symlinks')
        reader = verify_pdf(path)
        supplied = metadata.get(path.name, {})
        if not isinstance(supplied, dict):
            raise ValueError('Invalid manual metadata object')
        digest = sha256(path)
        title = supplied.get('title') or pdf_title(reader)
        entry = {k: supplied[k] for k in ('authors','year','doi','url','venue','arxiv_id') if k in supplied}
        if supplied.get('title') and not title_matches(reader, supplied['title']):
            raise ValueError(f'Manual title does not match PDF: {path.name}')
        entry.update(id='manual_'+digest[:20], file='papers/'+path.name, title=title or path.stem,
                     title_source='user_metadata' if supplied.get('title') else ('pdf_metadata_unverified' if title else 'filename_unverified'),
                     source='user_supplied_pdf', sha256=digest, pages=len(reader.pages))
        if not entry.get('authors') and reader.metadata and reader.metadata.get('/Author'):
            entry['pdf_author_unverified'] = str(reader.metadata['/Author'])
        entries.append(entry)
    validate_entries(root, entries)
    return {'status':'manual_revision_corpus_not_historical', 'papers':entries}


def validate_entries(root, papers):
    root = Path(root)
    if len(papers)!=CORPUS_SIZE or len({p['id'] for p in papers})!=CORPUS_SIZE:
        raise ValueError('Exactly ten distinct paper IDs are required')
    hashes, keys, files, verified = set(), set(), set(), []
    for p in papers:
        file = root / p['file']
        if file.resolve().parent != (root/'papers').resolve() or file.is_symlink() or file.suffix.lower()!='.pdf':
            raise ValueError('PDF must be a real file inside papers/')
        if file.resolve() in files:
            raise ValueError('Duplicate file path')
        files.add(file.resolve())
        reader = verify_pdf(file)
        digest = sha256(file)
        if p.get('sha256') and p['sha256'] != digest:
            raise ValueError(f'PDF changed since registration: {file.name}')
        identity = identity_keys(p)
        if digest in hashes or keys & identity:
            raise ValueError(f'Duplicate paper: {file.name}')
        hashes.add(digest); keys |= identity
        verified.append({**p, 'sha256':digest, 'pages':len(reader.pages)})
    actual = {p.resolve() for p in (root/'papers').iterdir() if p.is_file() and p.suffix.lower()=='.pdf'}
    if actual != files:
        raise ValueError('papers/ must contain exactly the ten registered PDFs')
    return verified


def lock_corpus(root):
    root = Path(root)
    require_unlocked(root)
    manifest_path = root/'corpus_manifest.json'
    manifest = read_json(manifest_path)
    papers = validate_entries(root, manifest['papers'])
    external_path = root/'external_records.json'
    records = read_json(external_path, [])
    if not isinstance(records, list) or len(records)>5:
        raise ValueError('Expected zero to five external records')
    keys = set().union(*(identity_keys(p) for p in papers))
    for record in records:
        if not isinstance(record, dict) or not all(record.get(k) for k in ('title','url','text')):
            raise ValueError('External record requires title, URL and actual provider text')
        identity = identity_keys(record) | set(record.get('identity_keys', []))
        if keys & identity:
            raise ValueError('External record duplicates a local or external paper')
        keys |= identity
    if not external_path.exists():
        write_json(external_path, [])
    result = {'status':'locked_new_corpus', 'created_at':datetime.now(timezone.utc).isoformat(),
              'papers':papers, 'manifest_sha256':sha256(manifest_path), 'external_sha256':sha256(external_path)}
    # Exclusive creation prevents accidental replacement of a locked snapshot.
    with (root/'corpus.lock.json').open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False)
    return result
