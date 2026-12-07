"""Track final token writers without extra forwards or random draws.

Only small GPU masks are updated during decode. JSON conversion happens after
the synchronized wall timer. Cache-build forwards count as full, not KV reuse.
"""
import torch


class TokenTrace:
    def __init__(self,prompt,gen_length=128,mask_id=126336):
        self.p=prompt.shape[1];self.total=self.p+gen_length;self.in_repair=False
        self.writer=torch.full((1,self.total),-1,dtype=torch.int8,device=prompt.device)
        self.writer[:,:self.p]=torch.where(prompt==mask_id,-1,0).to(torch.int8)
        self.ever_cached=torch.zeros_like(self.writer,dtype=torch.bool)
        self.block=torch.full_like(self.writer,-1)
        self.cached_commit_calls=0;self.repair_sessions=0;self.remasked=None

    def commit(self,selected,*,offset,phase,cached,block):
        if selected.dtype!=torch.bool or selected.shape[0]!=1:
            raise ValueError('Token commit selection must be [1,W] boolean')
        end=offset+selected.shape[1]
        if offset<0 or end>self.total:raise ValueError('Token commit outside sequence')
        if phase not in ('generation','repair') or (phase=='repair' and cached):
            raise ValueError('Invalid token writer phase')
        code=3 if phase=='repair' else (2 if cached else 1)
        self.writer[:,offset:end].masked_fill_(selected,code)
        self.block[:,offset:end].masked_fill_(selected,block)
        if cached:
            self.ever_cached[:,offset:end].logical_or_(selected)
            self.cached_commit_calls+=1

    def start_repair(self,positions):
        if self.in_repair:raise RuntimeError('Nested repair trace')
        self.in_repair=True;self.repair_sessions+=1;self.remasked=positions.detach().clone()
        self.writer[:,positions]=-1

    def end_repair(self):
        if not self.in_repair:raise RuntimeError('Repair trace was not started')
        self.in_repair=False

    def finish(self):
        if self.in_repair or bool((self.writer<0).any()):
            raise RuntimeError('Token provenance incomplete')
        writer=self.writer[0].cpu();blocks=self.block[0].cpu()
        positions=lambda mask:mask.nonzero().flatten().tolist()
        cached=positions(writer==2)
        return dict(final_cached_positions=cached,final_cached_count=len(cached),
            ever_cached_positions=positions(self.ever_cached[0].cpu()),
            full_forward_positions=positions(writer==1),repair_positions=positions(writer==3),
            remasked_positions=[] if self.remasked is None else self.remasked.cpu().tolist(),
            cached_commit_forward_calls=self.cached_commit_calls,repair_sessions=self.repair_sessions,
            cached_commits_by_block={str(b):int(((writer==2)&(blocks==b)).sum()) for b in range(4)})
