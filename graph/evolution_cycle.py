"""Revision v2: validation-only search, explicit retry limits, immutable run artifacts."""
import ast, json, random, subprocess, sys, time, re, hashlib
from pathlib import Path
from agents.llm_client import LLMClient
from agents.planner_agent import PlannerAgent
from agents.coder_agent import CoderAgent, GenerationError, select_strategy, parse_heuristic_function
from agents.review_agent import ReviewerAgent
from experiments.combined_agent import SingleAgent
from agents.research_agent import ResearchAgent
from tools.candidate_validation import static_check
from tools.frozen_models import load_frozen
from tools.frozen_training import evaluate_classifier
from tools.real_env import make_loader
from tools.xai_engine import balanced_indices,TEMPLATES,PRIORITY

ROOT=Path(__file__).resolve().parents[1]
CONFIGS=('full','single_agent','no_roles','mixed_rag','fitness_only','random_feedback','fixed_expert')

def dump(path,obj): Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def extract_code(text):
    return parse_heuristic_function(text)

def fallback_code():
    # A declared fixed fallback, not the historical champion or a manufactured result.
    return '''import torch\nimport torch.nn as nn\nclass HeuristicEnhancer(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.register_buffer("strength", torch.tensor(0.05))\n    def forward(self,x):\n        centered=x-x.mean(dim=(-2,-1),keepdim=True)\n        normalized=centered/torch.sqrt((centered*centered).mean(dim=(-2,-1),keepdim=True)+1e-6)\n        return x+self.strength*(torch.tanh(normalized)-x)\n'''

def worker(cfg,code,folder,mode='validation',indices=None):
    folder.mkdir(parents=True,exist_ok=False); source=folder/'candidate.py'; source.write_text(code)
    # Only necessary split paths go into worker config. No test loader during search.
    local=json.loads(json.dumps(cfg)); local['data']={k:v for k,v in local['data'].items() if k not in ('train','test','validation') or k==('test' if mode=='test' else 'validation')}
    local['training']['checkpoint']=str(Path(cfg['training']['checkpoint']).resolve())
    config=folder/'config.json'; dump(config,local); result=folder/'result.json'
    args=[sys.executable,'-m','tools.candidate_worker','--config',str(config.resolve()),'--code',str(source.resolve()),'--output',str(result.resolve()),'--mode',mode]
    if indices is not None:
        ip=folder/'indices.json'; dump(ip,indices); args+=['--indices',str(ip.resolve())]
    error=None
    with (folder/'worker.log').open('w') as f:
        try:
            proc=subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=cfg['search']['candidate_timeout_seconds'])
            if proc.returncode: error=f'Worker exit {proc.returncode}'
        except subprocess.TimeoutExpired: error='Candidate worker timeout'
    row=json.loads(result.read_text()) if result.exists() else {'valid':False,'executable':False}
    if error: row.update(executable=False,error=error)
    dump(result,row); return row


def run_evolution(cfg,run_dir,device):
    import shutil
    mode=cfg['configuration']; assert mode in CONFIGS
    if cfg['rag'].get('mode', 'frozen') != 'frozen':
        raise ValueError('Evolution requires frozen RAG mode; run discover_papers.py separately')
    if cfg['search'].get('review_mode','hybrid') not in ('hybrid','rule_based'):
        raise ValueError('review_mode must be hybrid or rule_based')
    run_dir=Path(run_dir); run_dir.mkdir(parents=True,exist_ok=False)
    cfg['training']['checkpoint']=str(Path(cfg['training']['checkpoint']).resolve())
    dump(run_dir/'config.json',cfg); shutil.copytree(ROOT/'prompts',run_dir/'prompt_snapshot')
    client=LLMClient(cfg,run_dir/'llm_calls.jsonl'); s=cfg['search']; rng=random.Random(cfg['seed'])
    planner=PlannerAgent(client); coder=CoderAgent(client); reviewer=ReviewerAgent(client, use_llm_review=s.get('review_mode','hybrid')=='hybrid'); single=SingleAgent(client)
    validation=make_loader(cfg,'validation'); ds=validation.dataset
    base=load_frozen(cfg['training']['checkpoint'],device); baseline=evaluate_classifier(base,validation,device)['accuracy']; del base
    dump(run_dir/'baseline.json',{'validation_accuracy':baseline,'checkpoint_sha256':hashlib.file_digest(open(cfg['training']['checkpoint'],'rb'),'sha256').hexdigest()})
    indices=balanced_indices(ds.targets,cfg['xai']['samples_per_class'],cfg['xai']['subset_seed']) if mode in ('full','no_roles','mixed_rag') else []
    dump(run_dir/'xai_subset.json',[{'index':i,'path':ds.samples[i][0],'label':ds.targets[i]} for i in indices]); del validation,ds
    query='Non-parametric preprocessing for radar-communication SPWVD waveform classification: time-frequency filtering, normalization, architecture constraints and robust signal representations.'
    knowledge={}
    if mode!='single_agent':
        researcher=ResearchAgent(cfg,client)
        knowledge=researcher.retrieve(query,mixed=mode=='mixed_rag'); dump(run_dir/'retrieval.json',knowledge)
        insight=researcher.synthesize(knowledge)
    else: insight={}
    dump(run_dir/'research_insight.json',insight)
    best_acc=baseline; best_code=None; best_gen=0; feedback=''; history=[]; attempts=valid=executable=converged=0; fallback_count=0
    started=time.time(); initial_calls=client.calls
    def generate(context,folder,limit,repair=False):
        nonlocal fallback_count
        folder.mkdir(parents=True,exist_ok=False); errors=[]
        # Unguided single agent has no extra review/repair; no_roles combines roles in one call.
        combined=mode in ('single_agent','no_roles')
        rounds=1 if mode=='single_agent' else limit
        internal=1 if mode=='single_agent' else s['internal_attempts']
        for review_idx in range(rounds):
            code=None
            if combined:
                for inner in range(internal):
                    try:
                        code=extract_code(single.generate(context,errors))
                        (folder/f'proposal_{review_idx}_{inner}.py').write_text(code)
                        break
                    except Exception as e:
                        errors.append(str(e))
                        dump(folder/f'proposal_{review_idx}_{inner}.json',{'error':str(e)})
            else:
                def log_attempt(inner,row):
                    record=dict(row)
                    source=record.pop('code',None)
                    if source is not None:
                        path=folder/f'proposal_{review_idx}_{inner}.py'
                        path.write_text(source)
                        record['code_file']=path.name
                    dump(folder/f'proposal_{review_idx}_{inner}.json',record)
                try:
                    code=coder.design_code(context,errors,max_attempts=internal,on_attempt=log_attempt)
                except GenerationError:
                    continue
            if code is None: continue
            if combined:
                rev=reviewer.rule_check(code)
                dump(folder/f'review_{review_idx}.json',{**rev,'method':'combined_agent_plus_static_gate','errors':errors})
                if rev['accepted']: return code
                errors.append(rev['feedback']); continue
            try:
                rev=reviewer.review(code); dump(folder/f'review_{review_idx}.json',rev)
                if rev.get('accepted') is True: return code
                errors.append(str(rev.get('feedback','Rejected')))
            except Exception as e: errors.append(str(e))
        dump(folder/'generation_failure.json',errors)
        if mode=='single_agent': return None
        fallback_count+=1
        code=fallback_code()
        report=reviewer.rule_check(code)
        dump(folder/'fallback_review.json',report)
        return code if report['accepted'] else None
    for gen in range(1,s['generations']+1):
        gen_dir=run_dir/f'g{gen:02d}'; gen_dir.mkdir(); records=[]
        memory={'best_code':best_code,'best_validation_accuracy':best_acc,'baseline_validation_accuracy':baseline,'last_generation':history[-1] if history else None,'generation_history':history,'feedback':feedback,'generation':gen}
        context={'knowledge':insight,'memory':memory,'constraints':{'parameter_limit':s['parameter_limit'],'flops_limit':s['flops_limit'],'shape':[3,224,224]}}
        if mode not in ('single_agent','no_roles'):
            try: context['plan']=planner.plan(context)
            except Exception as e: context['plan']='No plan available: '+str(e)
        dump(gen_dir/'memory_input.json',context)
        for slot in range(1,s['population']+1):
            folder=gen_dir/f'c{slot:02d}'; folder.mkdir(); attempts+=1; before=client.calls
            slot_context={**context,'slot':slot,'strategy':select_strategy(gen,slot,s['population'])}
            dump(folder/'mutation_context.json',slot_context)
            code=generate(slot_context,folder/'generation',s['review_attempts']); result={'valid':False,'executable':False}; passed=False
            if code is not None:
                for e in range(1,(1 if mode=='single_agent' else s['execution_attempts'])+1):
                    result=worker(cfg,code,folder/f'execution_{e}'); passed|=result.get('valid',False)
                    if result.get('executable'): break
                    if e<s['execution_attempts'] and mode!='single_agent':
                        code=generate({**slot_context,'failed_code':code,'error':result.get('error','execution failed')},folder/'repair',s['repair_attempts'],True)
                        if code is None: break
            # Successful convergence is explicit: evaluated candidate exceeds initial baseline.
            improved=bool(result.get('executable') and result['accuracy']>baseline)
            valid+=int(passed); executable+=int(result.get('executable',False)); converged+=int(improved)
            row={'slot':slot,'valid':passed,'executable':result.get('executable',False),'accuracy':result.get('accuracy'),'llm_calls':client.calls-before,'above_baseline':improved,'error':result.get('error')}
            if row['executable']:
                (folder/'accepted.py').write_text(code); row['code_file']=str((folder/'accepted.py').resolve())
            records.append(row); dump(folder/'summary.json',row)
        good=[r for r in records if r['executable']]; champ=max(good,key=lambda r:r['accuracy']) if good else None
        if champ and champ['accuracy']>best_acc:
            best_acc=champ['accuracy']; best_gen=gen; best_code=Path(champ['code_file']).read_text(); (run_dir/'best_heuristic.py').write_text(best_code)
        if mode in ('full','no_roles','mixed_rag'):
            if champ:
                x=worker(cfg,Path(champ['code_file']).read_text(),gen_dir/'xai','xai',indices); diag=x.get('xai',{'rule':'fallback','feedback':TEMPLATES['fallback'],'error':x.get('error')})
            else: diag={'rule':'fallback','feedback':TEMPLATES['fallback'],'error':'No executable champion'}
        elif mode=='random_feedback':
            rule=rng.choice(PRIORITY); diag={'rule':rule,'feedback':TEMPLATES[rule]}
        elif mode=='fixed_expert': diag={'rule':'fixed','feedback':'Use deterministic frequency-domain filtering and temporal windowing while preserving informative signal structures.'}
        else: diag={'rule':'none','feedback':''}
        feedback=diag['feedback']; dump(gen_dir/'feedback.json',diag)
        hist={'generation':gen,'candidates':records,'champion':champ,'best_validation_accuracy':best_acc,'feedback_rule':diag['rule']}; history.append(hist); dump(run_dir/'history.json',history)
        print(f'Generation {gen}: best validation accuracy {best_acc:.6f}',flush=True)
    metrics={'configuration':mode,'seed':cfg['seed'],'candidate_cycles':attempts,'valid_architecture_rate':100*valid/attempts,'executable_rate':100*executable/attempts,'successful_convergence_rate':100*converged/attempts,'best_validation_accuracy_pct':100*best_acc,'generation_of_best':best_gen,'average_llm_calls_per_candidate':(client.calls-initial_calls)/attempts,'total_llm_calls':client.calls,'fallback_count':fallback_count,'seconds':time.time()-started,'selected_heuristic':best_code is not None}
    dump(run_dir/'metrics.json',metrics); return metrics
