"""List local models and optionally make one real test completion."""
import argparse
import json
from pathlib import Path
from agents.llm_client import LLMClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/default.json')
    parser.add_argument('--probe',action='store_true')
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text(encoding='utf8'))
    client=LLMClient(cfg,'runs/llm_connection_check.jsonl')
    print('Endpoint:',client.base_url)
    models=client.list_models()
    print('Available model IDs:',json.dumps(models,indent=2))
    if cfg['llm']['model'] not in models:
        parser.error('Configured model ID not in server list; copy exact ID into configs/default.json')
    if args.probe:
        print('Test completion:',client.invoke('connection_check','Reply with exactly: LOCAL_API_OK'))
    print('Configured model ID:',cfg['llm']['model'])

if __name__=='__main__': main()
