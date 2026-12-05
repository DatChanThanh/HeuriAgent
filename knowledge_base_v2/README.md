# Active ten-paper corpus (v5)

Put exactly ten real PDF papers in `papers/`, with arbitrary filenames, then run from the project root:

```
python prepare_corpus.py --manual
python prepare_corpus.py --lock
```

Or let the local Research Agent find and download ten papers from actual provider metadata:

```
python check_llm.py --probe
python discover_papers.py auto
python prepare_corpus.py --lock
```

Review bibliographic metadata and external records before locking. For manual registration, copy `manual_metadata.example.json` to `manual_metadata.json` and replace its illustrative filename and fields with your actual verified records if needed. Omit any unknown field. The example is not a real citation. No PDF has been supplied in this active directory. The old suggested corpus is archived under legacy and is not read by the active pipeline. See `docs/CORPUS_AUTOMATION.md` and the root README. Do not modify an already frozen corpus; create a new corpus version instead.
