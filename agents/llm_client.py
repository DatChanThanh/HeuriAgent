"""Shared local OpenAI-compatible LLM client for all four HeuriAgent roles.

No hidden retries: the evolution/agent layer owns the retry budget. API keys
come from environment variables and are never stored in the call log.
"""
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests


class LLMClient:
    def __init__(self, cfg, log):
        self.cfg = cfg['llm']
        self.log = Path(log)
        self.calls = 0
        self.base_url = self.cfg['base_url'].rstrip('/')
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError('Invalid local LLM base URL')
        self.log.parent.mkdir(parents=True,exist_ok=True)

    def _headers(self):
        key = os.getenv(self.cfg.get('api_key_env','LM_STUDIO_API_KEY')) or 'lm-studio'
        return {'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'}

    def list_models(self):
        response = requests.get(self.base_url+'/models',timeout=self.cfg['timeout'],headers=self._headers())
        response.raise_for_status()
        return [r['id'] for r in response.json()['data'] if r.get('id')]

    def invoke(self, role, prompt):
        c = self.cfg
        payload = {'model':c['model'],'temperature':c['temperature'],'max_tokens':c['max_tokens'],
                   'messages':[{'role':'user','content':prompt}]}
        for key,value in c.get('extra_decoding',{}).items():
            if key in payload:
                raise ValueError(f'Extra decoding overrides {key}')
            payload[key] = value
        self.calls += 1
        started = time.time()
        answer = error = raw = None
        try:
            response = requests.post(self.base_url+'/chat/completions',json=payload,
                                     timeout=c['timeout'],headers=self._headers())
            response.raise_for_status()
            raw = response.json()
            answer = raw['choices'][0]['message']['content']
            if not isinstance(answer,str) or not answer.strip():
                raise ValueError('Empty/non-text model response')
            return re.sub(r'<think>.*?</think>','',answer,flags=re.S|re.I).strip()
        except Exception as exc:
            error = type(exc).__name__
            raise
        finally:
            row = {'call':self.calls,'role':role,'payload':payload,'response':answer,'error':error,
                   'seconds':time.time()-started,'response_model':raw.get('model') if isinstance(raw,dict) else None,
                   'usage':raw.get('usage') if isinstance(raw,dict) else None}
            with self.log.open('a',encoding='utf8') as f:
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
