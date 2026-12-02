"""Observe candidate post-generation phases, cache windows, repair masks; no forwards."""
import hashlib
import torch
from RQ2.src.combined_prefix_v2 import MASK_ID


class PostgenProbe:
    def __init__(self,prompt,mode,trace,*,gen_length=128,block_length=32):
        self.p=prompt.shape[1];self.gen=gen_length;self.block=block_length
        self.total=self.p+gen_length;self.mode=mode;self.trace=trace
        self.override='baseline';self.counts={p:0 for p in ['baseline','generation','audit','repair']}
        self.builds=self.reuses=0;self.events=[];self.prefixes=[];self.repair_masks=[];self.audit_input=None
        self.max_generation=int((prompt==MASK_ID).sum())+gen_length

    def start_generation(self):self.override=None

    def hook(self,module,args,kwargs):
        phase=self.override or self.trace.phase
        if phase not in self.counts:raise RuntimeError('Unexpected forward after final phase')
        self.counts[phase]+=1
        x=args[0] if args else kwargs['input_ids']
        use_cache=kwargs.get('use_cache',False);kv=kwargs.get('past_key_values')
        if phase=='baseline':
            if use_cache or kv is not None:raise RuntimeError('Baseline must be uncached')
            return
        if phase in ['audit','repair']:
            if use_cache or kv is not None or x.shape!=(1,self.total):
                raise RuntimeError('Audit/Repair must use full uncached forwards')
            if phase=='audit':
                if self.counts['audit']!=1 or bool((x==MASK_ID).any()) or not kwargs.get('output_hidden_states'):
                    raise RuntimeError('Audit must observe one completed hidden forward')
                self.audit_input=x.detach().clone()
            else:
                if self.counts['audit']!=1 or self.counts['repair']>8:
                    raise RuntimeError('Repair must follow Audit with at most eight forwards')
                self.repair_masks.append((x==MASK_ID).detach().clone())
            return
        if self.counts['audit'] or self.counts['repair']:raise RuntimeError('Generation/rebuild after Audit/Repair')
        if self.counts['generation']>self.max_generation:raise RuntimeError('Generation completion bound exceeded')
        if not use_cache:
            if self.mode is not None or kv is not None:
                # Cached conditions initially run uncached block0, before builds.
                if kv is not None or self.builds:raise RuntimeError('Unexpected uncached generation after cache build')
            if x.shape!=(1,self.total):raise RuntimeError('Uncached generation window differs')
            return
        if self.mode is None:raise RuntimeError('Cache observed in no-cache condition')
        if kv is None:
            self.builds+=1;b=self.builds
            if b>=self.gen//self.block or x.shape!=(1,self.total):raise RuntimeError('Wrong cache build count/window')
            stop=self.p+b*self.block
            self.prefixes.append((stop,x[:,:stop].detach().clone()))
            self.events.append(dict(kind='build',block=b,input_tokens=x.shape[1]))
            return
        b=self.builds
        if not b:raise RuntimeError('KV reuse before build')
        expected_kv=self.p+b*self.block if self.mode=='prefix' else self.total
        if any(len(layer)!=2 or any(t.ndim!=4 or t.shape[2]!=expected_kv for t in layer) for layer in kv):
            raise RuntimeError('KV shape mismatch')
        width=self.gen-b*self.block if self.mode=='prefix' else self.block
        if x.shape!=(1,width):raise RuntimeError('Cached input window mismatch')
        if self.mode=='dual':
            expected=torch.zeros((1,self.total),device=x.device,dtype=torch.bool)
            expected[:,self.p+b*self.block:self.p+(b+1)*self.block]=True
            replace=kwargs.get('replace_position')
            if replace is None or replace.dtype!=torch.bool or not torch.equal(replace,expected):
                raise RuntimeError('Wrong Dual replacement positions')
        elif kwargs.get('replace_position') is not None:raise RuntimeError('Prefix unexpectedly replaced positions')
        self.reuses+=1;self.events.append(dict(kind='reuse',block=b,input_tokens=width,kv_tokens=expected_kv))

    def finish(self,tokens,stats,artifacts):
        expected=dict(baseline=self.counts['baseline'],generation=stats.nfe_gen,audit=1,repair=8 if stats.repaired else 0)
        if self.counts!=expected:raise RuntimeError('Actual phase forwards differ from NFE')
        if self.reuses!=stats.nfe_cached or self.reuses!=self.trace.cached_commit_calls:
            raise RuntimeError('Cache reuse NFE differs from observed token commits')
        if self.builds!=(self.gen//self.block-1 if self.mode else 0):raise RuntimeError('Cache builds missing')
        if self.builds+self.reuses>stats.nfe_gen:raise RuntimeError('Cache double-counted')
        if self.audit_input is None or not torch.equal(self.audit_input,artifacts.before_tokens):
            raise RuntimeError('Audit input differs from completed generation')
        hashes=[]
        for stop,prefix in self.prefixes:
            if not torch.equal(prefix,artifacts.before_tokens[:,:stop]):raise RuntimeError('Generation KV prefix stale')
            hashes.append(hashlib.sha256(prefix.cpu().numpy().tobytes()).hexdigest())
        counts=[int(m.sum()) for m in self.repair_masks]
        if stats.repaired:
            allowed=torch.zeros_like(tokens,dtype=torch.bool);allowed[0,artifacts.repair_candidates]=True
            if counts[0]!=stats.remasked_count or any(bool((m & ~allowed).any()) for m in self.repair_masks):
                raise RuntimeError('Repair mask escaped allowed scope/count')
            if any(a<b for a,b in zip(counts,counts[1:])):raise RuntimeError('Repair masks increased')
            observed=self.repair_masks[0][0].nonzero().flatten().sort().values
            if not torch.equal(observed,artifacts.remasked_positions.sort().values):raise RuntimeError('Remask positions differ')
        if bool((tokens==MASK_ID).any()):raise RuntimeError('Residual mask')
        return dict(phase_forward_calls=dict(self.counts),actual_forward_calls=sum(self.counts.values()),
            build_nfe=self.builds,reuse_nfe=self.reuses,build_prefix_sha256=hashes,
            cache_build_cost_already_in_generation=True,generation_prefix_verified=True,
            full_completed_audit_verified=True,repair_mask_counts=counts,
            audit_repair_uncached_verified=True,no_rebuild_after_repair=True,events=self.events)
