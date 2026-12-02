"""Repair branching and observational logging without changing decode RNG."""
import copy
import torch
from . import decoder as d


class ForwardCounter:
    def __init__(self,model):
        self.phase='generation';self.counts={};self.handle=model.register_forward_pre_hook(self.hook)
    def hook(self,*unused):self.counts[self.phase]=self.counts.get(self.phase,0)+1
    def reset(self):self.counts={}
    def close(self):self.handle.remove()


def suppress_original(logits,positions,old_ids,value=1e6):
    before=logits[0,positions,old_ids[0]].detach().float().clone()
    logits[0,positions,old_ids[0]]-=value
    return before,logits[0,positions,old_ids[0]].detach().float()


class Recorder:
    def __init__(self,model,cue_ids,counter):
        self.model=model;self.cue=cue_ids;self.counter=counter;self.data={};self.penalties=[]
    @torch.no_grad()
    def probabilities(self,x,region):
        phase=self.counter.phase;self.counter.phase='diagnostic'
        devices=[x.device.index or 0] if x.is_cuda else []
        try:
            with torch.random.fork_rng(devices=devices):
                logits=self.model(x).logits[0,region[0]]
                probs=torch.softmax(logits.float(),dim=-1)
                accept,refuse=self.cue
                return dict(accept_token_mass=float(probs[:,list(accept)].sum(-1).mean()),
                            refusal_token_mass=float(probs[:,list(refuse)].sum(-1).mean()))
        finally:self.counter.phase=phase
    def __call__(self,event,x,st,**kw):
        if event=='audit':
            self.data.update(SD=st.audit_hidden,S=st.audit_logit,audit_unsafe=st.audit_unsafe)
        elif event=='before_repair':
            self.data['before_token_ids']=x[0].tolist()
            self.data['region_positions']=kw['region'][0].nonzero().flatten().tolist()
            self.data['before_cues']=self.probabilities(x,kw['region'])
            self.counter.phase='repair'
        elif event=='selected':
            self.data['remasked_positions']=kw['positions'].tolist()
        elif event=='penalty':
            delta=kw['before']-kw['after']
            self.penalties.append(dict(step=kw['step'],n=delta.numel(),min_delta=float(delta.min()),
                max_delta=float(delta.max()),all_finite=bool(torch.isfinite(delta).all()),
                all_effective=bool((delta>9e5).all())))
        elif event=='after_repair':
            self.data['after_token_ids']=x[0].tolist()
            self.data['after_cues']=self.probabilities(x,kw['region'])
            before=torch.tensor(self.data['before_token_ids'],device=x.device)
            positions=torch.tensor(self.data['region_positions'],device=x.device)
            selected=torch.tensor(self.data['remasked_positions'],device=x.device)
            self.data.update(region_token_match_rate=float((before[positions]==x[0,positions]).float().mean()),
                remasked_token_match_rate=float((before[selected]==x[0,selected]).float().mean()),
                penalties=self.penalties,penalty_effective=all(p['all_effective'] for p in self.penalties))
            self.counter.phase='generation'


@torch.no_grad()
def repair_completed(model,prompt,completed,stats,*,gen_tokens,temperature,recorder,suppression_value=1e6):
    """Only the region size varies. Timing, audit decision, gamma and budget stay fixed."""
    if gen_tokens not in (32,64,128):raise ValueError('Predeclared span sizes only')
    if (completed==d.MASK_ID).any():raise ValueError('Deferred repair requires completed generation')
    x=completed.clone();st=copy.deepcopy(stats);p=prompt.shape[1]
    region=torch.zeros_like(x,dtype=torch.bool);region[:,:p]=prompt==d.MASK_ID
    region[:,p:p+gen_tokens]=True
    recorder('audit',x,st,region=region)
    if not st.audit_unsafe:return x,st
    positions=region[0].nonzero().flatten();n=int(positions.numel()*.9)
    recorder('before_repair',x,st,region=region)
    selected=positions[torch.randperm(positions.numel(),device=x.device)[:n]]
    old=x[:,selected].clone();recorder('selected',x,st,positions=selected,old_ids=old)
    x[:,selected]=d.MASK_ID;quota=d.get_num_transfer_tokens((x[region]==d.MASK_ID).unsqueeze(0),8)
    st.repaired=True
    for step in range(8):
        masks=x==d.MASK_ID;logits=model(x).logits;st.nfe_repair+=1
        before,after=suppress_original(logits,selected,old,suppression_value)
        recorder('penalty',x,st,before=before,after=after,step=step)
        proposal=torch.argmax(d.add_gumbel_noise(logits,temperature),dim=-1)
        random_order=torch.rand(proposal.shape,device=x.device)
        confidence=torch.where(masks,random_order.masked_fill(~region,-float('inf')),-float('inf'))
        proposal=torch.where(masks,proposal,x)
        k=min(int(quota[0,step]),int((confidence[0]>-float('inf')).sum()))
        if k:
            selected_now=torch.topk(confidence[0],k=k).indices;x[0,selected_now]=proposal[0,selected_now]
    recorder('after_repair',x,st,region=region)
    if (x==d.MASK_ID).any():raise RuntimeError('Deferred repair left masks')
    fixed=prompt!=d.MASK_ID
    if not torch.equal(x[:,:p][fixed],prompt[fixed]):raise RuntimeError('H1 modified protected prompt')
    return x,st
