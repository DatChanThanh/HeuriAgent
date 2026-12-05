"""Static restrictions plus measured analytical FLOP gate; NOT a security sandbox."""
import ast
import torch
from tools.flops_budget import check_heuristic, BudgetedHeuristic

ALLOWED_IMPORTS={'torch','torch.nn','torch.nn.functional','math'}
DENIED_NAMES={'open','exec','eval','compile','getattr','setattr','delattr','globals','locals','vars','input','__import__','breakpoint','os','sys','subprocess','pathlib','requests','socket','pickle','importlib'}
DENIED_ATTR={'load','save','from_file','frombuffer','storage','untyped_storage','data_ptr','set_','share_memory_','cuda','cpu','numpy','backward','requires_grad_','manual_seed','seed','Generator','rand','randn','rand_like','randn_like','randint','random','empty','empty_like','dropout','Parameter','Conv2d','Linear'}

def static_check(code):
    tree=ast.parse(code)
    if not any(isinstance(n,ast.ClassDef) and n.name=='HeuristicEnhancer' for n in tree.body): raise ValueError('Missing HeuristicEnhancer')
    for n in tree.body:
        if not isinstance(n,(ast.Import,ast.ImportFrom,ast.ClassDef)) and not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str)):
            raise ValueError('Only imports, class definitions and docstrings allowed at module level')
    for n in ast.walk(tree):
        if isinstance(n,ast.Import) and any(a.name not in ALLOWED_IMPORTS for a in n.names): raise ValueError('Unapproved import')
        if isinstance(n,ast.ImportFrom) and (n.level or n.module not in ALLOWED_IMPORTS or any(a.name=='*' for a in n.names)): raise ValueError('Unapproved import')
        if isinstance(n,ast.Name) and (n.id in DENIED_NAMES or n.id.startswith('__')): raise ValueError('Forbidden name: '+n.id)
        if isinstance(n,ast.Attribute) and (n.attr in DENIED_ATTR or (n.attr.startswith('_') and n.attr!='__init__')): raise ValueError('Forbidden attribute: '+n.attr)
        if isinstance(n,(ast.While,ast.Global,ast.Nonlocal,ast.With,ast.AsyncWith,ast.Try,ast.Delete,ast.Lambda)): raise ValueError('Unsupported construct: '+type(n).__name__)
    return tree


def compile_candidate(code,cfg,device):
    tree=static_check(code); scope={}; exec(compile(tree,'<candidate>','exec'),scope)
    model=scope['HeuristicEnhancer']().to(device).eval()
    params=sum(p.numel() for p in model.parameters())
    if params>cfg['search']['parameter_limit'] or params: raise ValueError('Non-parametric gate / parameter budget violated')
    cost=check_heuristic(model,device,cfg['search']['flops_limit'])
    probe=torch.randn((1,3,224,224),generator=torch.Generator().manual_seed(91)).to(device)
    wrapped=BudgetedHeuristic(model,cfg['search']['flops_limit'])
    with torch.no_grad():
        a=wrapped(probe); b=wrapped(probe.clone())
        if a.dtype!=torch.float32 or not torch.equal(a,b): raise ValueError('Non-deterministic or non-float32 output')
        if not torch.equal(probe,torch.randn((1,3,224,224),generator=torch.Generator().manual_seed(91)).to(device)): raise ValueError('Input modified in place')
    return wrapped,{'parameters':params,**cost}
