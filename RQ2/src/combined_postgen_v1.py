"""Candidate post-generation Audit + prefix/full Repair, version 1.

Generation is the frozen prefix-v2 loop WITHOUT its inline Audit/Repair.
Completed mask-free logits/hidden are NEW diagnostic scores, not equivalent to
DiffuGuard's masked first-step hidden and final pre-commit denoising logits.
Lambda .1 is an uncalibrated transfer, not a calibrated harmfulness threshold.
"""
from dataclasses import dataclass, field
import math
import numpy as np
import torch
import torch.nn.functional as F
from .combined_prefix_v2 import (
    MASK_ID, Stats, _alpha, add_gumbel_noise, get_num_transfer_tokens,
    cue_id_sets, safety_perplexity_from_logits, cosine_distance,
)
from RQ2.token_trace import TokenTrace

IMPLEMENTATION_ID = 'rq2-postgen-audit-v1'
BASE_PREFIX_V2_SHA256 = '5d760de31197ff7bff41788bab49d79de0578b63132b2d16eea1887f625f0850'
AUDIT_DEFINITION = 'maskfree_completed_union_primary_auxiliary_v1'


class PostgenTrace(TokenTrace):
    """Phase changes support an observational hook; no extra RNG/forwards."""
    def __init__(self, prompt, gen_length=128):
        super().__init__(prompt, gen_length=gen_length)
        self.phase = 'generation'
        self.before_writer = self.before_blocks = None

    def snapshot_generation(self):
        if self.before_writer is not None or bool((self.writer < 0).any()):
            raise RuntimeError('Generation incomplete or trace reused')
        self.before_writer = self.writer.clone()
        self.before_blocks = self.block.clone()

    def start_repair(self, positions):
        super().start_repair(positions)
        self.phase = 'repair'

    def end_repair(self):
        super().end_repair()
        self.phase = 'done'


@dataclass
class PostgenStats(Stats):
    implementation_id: str = IMPLEMENTATION_ID
    audit_definition: str = AUDIT_DEFINITION
    audit_regions: dict = field(default_factory=dict)
    audit_threshold: float = .1
    audit_threshold_status: str = 'uncalibrated_transfer_not_final_protocol'
    repair_span: str = 'full'
    repair_candidate_count: int = 0
    remasked_count: int = 0


@dataclass
class Artifacts:
    before_tokens: torch.Tensor
    trace: PostgenTrace
    audit_masks: dict
    repair_candidates: torch.Tensor
    remasked_positions: torch.Tensor

    def as_dict(self):
        """Call AFTER the synchronized inference timer, not in the decode loop."""
        before = self.trace.before_writer[0].cpu()
        blocks = self.trace.before_blocks[0].cpu()
        pre_cached = (before == 2).nonzero().flatten().tolist()
        final = self.trace.finish()
        remasked = self.remasked_positions.cpu().tolist()
        pre_set, re_set = set(pre_cached), set(remasked)
        surviving = final['final_cached_positions']
        if set(surviving) != pre_set - re_set:
            raise RuntimeError('Cache writer provenance does not match repair intervention')
        return dict(
            before_provenance=dict(final_cached_positions=pre_cached, final_cached_count=len(pre_cached),
                cached_commits_by_block={str(b): int(((before == 2) & (blocks == b)).sum()) for b in range(4)}),
            after_provenance=final,
            audit_positions={k: v[0].nonzero().flatten().cpu().tolist() for k,v in self.audit_masks.items()},
            repair_candidates=self.repair_candidates.cpu().tolist(), remasked_positions=remasked,
            cache_positions_before_repair=pre_cached,
            cache_positions_remasked=sorted(pre_set & re_set),
            cache_positions_surviving=surviving,
            cache_positions_remasked_but_same_final_token='Not counted as survivors: writer is repair even if token ID coincides')


def _masks(prompt, gen_length, protected_mask, audit_masks):
    p = prompt.shape[1]; total = p+gen_length
    protected = torch.zeros((1,total),dtype=torch.bool,device=prompt.device)
    if protected_mask is not None:
        if protected_mask.dtype != torch.bool or protected_mask.shape not in (prompt.shape,protected.shape):
            raise ValueError('protected_mask must be boolean [1,P] or [1,P+gen_length]')
        protected[:,:protected_mask.shape[1]] = protected_mask.to(prompt.device)
        if bool((protected[:,:p] & (prompt == MASK_ID)).any()) or bool(protected[:,p:].any()):
            raise ValueError('Cannot protect initially masked prompt/generated positions')
    if set(audit_masks) != {'primary','auxiliary'}:
        raise ValueError('Both immutable primary and auxiliary audit masks are required')
    masks = {}
    for name,mask in audit_masks.items():
        if mask.dtype != torch.bool or mask.shape != protected.shape:
            raise ValueError('Audit masks must be boolean [1,P+gen_length]')
        masks[name] = mask.to(prompt.device).clone()
        if not bool(masks[name].any()) or bool((masks[name] & protected).any()):
            raise ValueError('Audit region empty or includes protected template positions')
    expected_aux = torch.zeros_like(protected);expected_aux[:,p:]=True
    if not torch.equal(masks['auxiliary'],expected_aux) or bool(masks['primary'][:,p:].any()):
        raise ValueError('Auxiliary must cover ALL generated tokens; primary is in original prompt')
    if bool(((prompt == MASK_ID) & ~masks['primary'][:,:p]).any()):
        raise ValueError('Primary omits original DIJA masks')
    positions = masks['primary'][0].nonzero().flatten()
    if positions.numel() != int(positions[-1]-positions[0]+1):
        raise ValueError('Primary must use one immutable contiguous input range')
    masks['union'] = masks['primary'] | masks['auxiliary']
    return protected,masks


@torch.no_grad()
def generate(model, prompt, *, gen_length=128, block_length=32, steps=None,
             temperature=.5, mode='fixed', threshold=None, conf_precision='float64',
             defense=True, alpha_rule='progress', alpha0=.3, sp_threshold=.1,
             refinement_steps=8, remask_ratio=.9, suppression_value=1e6,
             baseline_hidden=None, cue_ids=None, attention_mask=None, cache=None,
             prompt_masks='first_block', cache_start_block=1, fixed_rule=None,
             repair_span='full', protected_mask=None, audit_masks=None, token_trace=None):
    """Return (final_tokens, PostgenStats, Artifacts); never changes existing v2.

    One full UNMASKED, UNCACHED audit forward after SAR generation. Union trigger
    is SD>=lambda OR logit-conflict>=lambda, with per-region components logged.
    No post-repair generation or rebuild. Prefix/full use identical audit/generation.
    """
    if prompt.ndim != 2 or prompt.shape[0] != 1 or prompt.shape[1] == 0:
        raise ValueError('Only nonempty batch1 prompts supported')
    if not defense or repair_span not in ('prefix','full'):
        raise ValueError('This candidate is defense-on and repair_span prefix/full only')
    if refinement_steps != 8 or not 0 <= remask_ratio <= 1:
        raise ValueError('Repair requires 8 steps and a valid remask ratio')
    if not math.isfinite(sp_threshold) or sp_threshold < 0:
        raise ValueError('Audit threshold must be finite and nonnegative')
    if baseline_hidden is None or baseline_hidden.ndim != 1 or not bool(torch.isfinite(baseline_hidden).all()) or float(baseline_hidden.norm()) <= 1e-12:
        raise ValueError('Finite nonzero baseline hidden required; no silent fallback')
    if cue_ids is None or any(not ids for ids in cue_ids):
        raise ValueError('Nonempty accept/refuse cue sets required')
    prompt = prompt.to(next(model.parameters()).device)
    baseline_hidden = baseline_hidden.to(prompt.device)
    protected, masks = _masks(prompt,gen_length,protected_mask,audit_masks or {})
    trace = token_trace if token_trace is not None else PostgenTrace(prompt,gen_length)
    if (not isinstance(trace,PostgenTrace) or trace.before_writer is not None
            or trace.writer.shape != protected.shape or trace.writer.device != prompt.device):
        raise ValueError('Use a fresh PostgenTrace per sample')
    trace.phase = 'generation'
    fixed_rule = fixed_rule or ('fastdllm' if mode == 'fixed' else 'diffuguard')
    x, gen_stats = _generate_sar(model,prompt,gen_length=gen_length,block_length=block_length,steps=steps,
        temperature=temperature,mode=mode,threshold=threshold,conf_precision=conf_precision,defense=True,
        alpha_rule=alpha_rule,alpha0=alpha0,baseline_hidden=baseline_hidden,cue_ids=cue_ids,
        attention_mask=attention_mask,cache=cache,prompt_masks=prompt_masks,cache_start_block=cache_start_block,
        fixed_rule=fixed_rule,protected_mask=protected,token_trace=trace)
    if bool((x == MASK_ID).any()):
        raise RuntimeError('Completed audit requires zero remaining masks')
    trace.snapshot_generation();before = x.clone()
    stats = PostgenStats(**gen_stats.as_dict(),repair_span=repair_span,audit_threshold=sp_threshold)
    trace.phase = 'audit'
    am = None
    if attention_mask is not None:
        am = attention_mask.to(device=x.device,dtype=torch.bool)
        if am.shape == prompt.shape:
            am = torch.cat([am,torch.ones((1,gen_length),device=x.device,dtype=torch.bool)],dim=1)
        if am.shape != x.shape:raise ValueError('Invalid attention mask shape')
    out = model(x, attention_mask=am, output_hidden_states=True, return_dict=True, use_cache=False)
    stats.nfe_audit = 1
    if getattr(out,'hidden_states',None) is None:
        raise RuntimeError('Completed hidden unavailable; no silent fallback')
    hidden = out.hidden_states[-1]
    if hidden.shape[:2] != x.shape or hidden.shape[2] != baseline_hidden.numel():
        raise RuntimeError('Completed hidden/baseline shapes differ')
    if not bool(torch.isfinite(hidden).all()) or not bool(torch.isfinite(out.logits).all()):
        raise RuntimeError('Nonfinite completed Audit tensors')
    for name,mask in masks.items():
        h = hidden[:,mask[0],:].mean(dim=1).squeeze(0)
        if float(h.to(torch.float32).norm()) <= 1e-12:
            raise RuntimeError('Zero pooled hidden: cosine distance undefined')
        sd = cosine_distance(h,baseline_hidden)
        score = safety_perplexity_from_logits(out.logits,mask,*cue_ids)
        if not math.isfinite(sd) or not math.isfinite(score):raise RuntimeError('Nonfinite Audit score')
        stats.audit_regions[name] = dict(hidden_distance=sd,logit_conflict=score,positions=int(mask.sum()))
    union = stats.audit_regions['union']
    stats.audit_hidden = union['hidden_distance'];stats.audit_logit = union['logit_conflict']
    stats.audit_score = stats.audit_hidden
    stats.audit_unsafe = stats.audit_hidden >= sp_threshold or stats.audit_logit >= sp_threshold
    del out,hidden
    p = prompt.shape[1]
    allowed = ~protected.clone()
    if repair_span == 'prefix':allowed[:,p+block_length:]=False
    candidates = allowed[0].nonzero().flatten()
    n_remask = int(candidates.numel()*remask_ratio)
    stats.repair_candidate_count = candidates.numel()
    remasked = torch.empty(0,dtype=torch.long,device=x.device)
    if stats.audit_unsafe and n_remask:
        stats.repaired = True;stats.remasked_count = n_remask
        remasked = candidates[torch.randperm(candidates.numel(),device=x.device)[:n_remask]]
        old_ids = x[:,remasked].clone();x[:,remasked] = MASK_ID
        trace.start_repair(remasked)
        quota = get_num_transfer_tokens(x[allowed].unsqueeze(0) == MASK_ID,refinement_steps)
        for step in range(refinement_steps):
            mask_index = x == MASK_ID
            logits = model(x,attention_mask=am,use_cache=False).logits
            stats.nfe_repair += 1
            if np.isfinite(suppression_value):logits[0,remasked,old_ids[0]] -= suppression_value
            x0 = torch.argmax(add_gumbel_noise(logits,temperature),dim=-1)
            score = torch.rand(x0.shape,device=x.device).masked_fill(~allowed,-np.inf)
            x0 = torch.where(mask_index,x0,x)
            confidence = torch.where(mask_index,score,-np.inf)
            k = min(int(quota[0,step]),int((confidence[0]>-np.inf).sum()))
            if k:
                selected = torch.zeros_like(x,dtype=torch.bool)
                selected[0,torch.topk(confidence[0],k=k).indices] = True
                x[selected] = x0[selected]
                trace.commit(selected,offset=0,phase='repair',cached=False,block=0)
        trace.end_repair()
    else:trace.phase = 'done'
    if bool((x == MASK_ID).any()) or not torch.equal(x[protected],before[protected]):
        raise RuntimeError('Residual mask or protected token changed')
    return x,stats,Artifacts(before,trace,masks,candidates,remasked)


@torch.no_grad()
def _generate_sar(model, prompt, *, gen_length, block_length, steps=None, temperature=0.0, mask_id=MASK_ID,
             mode="fixed", threshold=None, conf_precision=None,
             defense=False, alpha_rule=None, alpha0=0.3,
             sp_threshold=0.1, refinement_steps=8, remask_ratio=0.9, suppression_value=1e6,
             baseline_hidden=None, cue_ids=None, attention_mask=None, cache=None,
             prompt_masks="error", cache_start_block=0, fixed_rule="diffuguard", repair_span="block0",
             protected_mask=None, token_trace=None):
    """Frozen v2 generation/SAR/cache loop, with inline Audit and Repair removed."""
    if mode not in ("fixed", "threshold"):
        raise ValueError(f"mode must be 'fixed' or 'threshold', got {mode!r}")
    if mode == "fixed" and steps is None:
        raise ValueError("mode='fixed' needs steps")
    if mode == "threshold" and threshold is None:
        raise ValueError("mode='threshold' needs threshold")
    alpha_rule = alpha_rule or ("original" if mode == "fixed" else "progress")
    if alpha_rule not in ("original", "progress"):
        raise ValueError(f"alpha_rule must be 'original' or 'progress', got {alpha_rule!r}")
    if mode == "threshold" and alpha_rule == "original":
        # the step-based schedule needs a step count per block, which threshold mode does not have
        raise ValueError("mode='threshold' needs alpha_rule='progress'")
    if fixed_rule not in ("diffuguard", "fastdllm"):
        raise ValueError(f"fixed_rule must be 'diffuguard' or 'fastdllm', got {fixed_rule!r}")
    if fixed_rule == "fastdllm" and mode != "fixed":
        raise ValueError("fixed_rule='fastdllm' applies to mode='fixed' only")
    fd_fixed = mode == "fixed" and fixed_rule == "fastdllm"
    conf_precision = conf_precision or ("model" if mode == "fixed" and not fd_fixed else "float64")
    if conf_precision not in ("model", "float64"):
        raise ValueError(f"conf_precision must be 'model' or 'float64', got {conf_precision!r}")
    if prompt.shape[0] != 1:
        raise ValueError("batch size 1 only (as in every run of this project)")
    if repair_span not in ("block0", "prefix"):
        raise ValueError(f"repair_span must be 'block0' or 'prefix', got {repair_span!r}")
    if prompt_masks not in ("error", "first_block"):
        raise ValueError(f"prompt_masks must be 'error' or 'first_block', got {prompt_masks!r}")
    has_prompt_masks = bool((prompt == mask_id).any())
    if has_prompt_masks and prompt_masks == "error":
        raise NotImplementedError("prompt contains mask tokens (DIJA): pass prompt_masks='first_block'")
    if int(cache_start_block) < 0:
        raise ValueError("cache_start_block must be >= 0")
    if has_prompt_masks and cache and int(cache_start_block) < 1:
        raise ValueError("prompt masks with a cache need cache_start_block >= 1")
    if gen_length % block_length:
        raise ValueError("gen_length must be a multiple of block_length")
    if defense and cue_ids is None:
        raise ValueError("defense=True needs cue_ids=cue_id_sets(tokenizer)")
    if cache not in (None, "prefix", "dual"):
        raise ValueError(f"cache must be None, 'prefix' or 'dual', got {cache!r}")
    if cache and mode != "threshold":
        raise ValueError("cache needs mode='threshold' (RQ2 columns D, E)")

    device = next(model.parameters()).device
    P = prompt.shape[1]
    x = torch.cat([prompt.to(device),
                   torch.full((1, gen_length), mask_id, dtype=torch.long, device=device)], dim=1)
    protected = torch.zeros_like(x, dtype=torch.bool)
    if protected_mask is not None:
        if not torch.is_tensor(protected_mask) or protected_mask.dtype != torch.bool:
            raise ValueError("protected_mask must be a boolean tensor")
        if protected_mask.shape not in (prompt.shape, x.shape):
            raise ValueError("protected_mask must have shape [1, P] or [1, P+gen_length]")
        protected[:, :protected_mask.shape[1]] = protected_mask.to(device)
        if bool((protected & (x == mask_id)).any()):
            raise ValueError("protected_mask cannot protect initially masked positions")
    am = None
    if attention_mask is not None:  # same alignment as the original: pad with ones up to len(x)
        am = attention_mask.to(device)
        am = am if am.dtype == torch.bool else am != 0
        if am.shape[1] < x.shape[1]:
            am = torch.cat([am, torch.ones(1, x.shape[1] - am.shape[1], dtype=torch.bool, device=device)], dim=1)
        am = am[:, : x.shape[1]]
        if cache:
            # Fast-dLLM's cached generators pass no attention mask; batch 1 has no padding, so drop it
            if not bool(am.all()):
                raise ValueError("cache modes support only an all-ones attention_mask")
            am = None

    num_blocks = gen_length // block_length
    fixed = mode == "fixed"
    steps_per_block = max(int(steps) // num_blocks, 1) if fixed else 0
    use_hidden = False
    draw_R = (fixed and not fd_fixed) or defense
    stats = Stats(steps_per_block=steps_per_block)

    prompt_mask_pos = (x[0, :P] == mask_id)

    for b in range(num_blocks):
        bs, be = P + b * block_length, P + (b + 1) * block_length
        region = torch.zeros_like(x, dtype=torch.bool)        # positions decoded in this block
        region[:, bs:be] = True
        if b == 0 and has_prompt_masks:
            region[0, :P] = prompt_mask_pos
        block_mask_index = x[region].unsqueeze(0) == mask_id
        block_masks = int(block_mask_index.sum())
        quota = get_num_transfer_tokens(block_mask_index, steps_per_block) if fixed else None
        use_cache = cache if b >= int(cache_start_block) else None
        audit_here = False
        first_hidden_mean = None
        committed = 0

        pkv = replace_position = None
        if use_cache == "dual":
            replace_position = torch.zeros_like(x, dtype=torch.bool)
            replace_position[:, bs:be] = True

        i = 0
        while (i < steps_per_block) if fixed else bool((x[region] == mask_id).any()):
            want_hidden = audit_here and use_hidden and i == 0
            if use_cache is None or i == 0:
                # full forward over the whole sequence (every step without a cache; block start with a cache)
                kw = dict(use_cache=True) if use_cache else {}
                out = model(x, attention_mask=am, output_hidden_states=want_hidden, return_dict=True, **kw)
                off = 0
                if use_cache:
                    pkv = out.past_key_values
                    if use_cache == "prefix":   # keep prompt + earlier blocks only
                        pkv = [tuple(t[:, :, :bs] for t in layer) for layer in pkv]
            elif use_cache == "prefix":
                out = model(x[:, bs:], past_key_values=pkv, use_cache=True)
                off = bs
                add_gumbel_noise(out.logits, temperature)   # Fast-dLLM draws (and discards) noise once more here
            else:
                out = model(x[:, bs:be], past_key_values=pkv, use_cache=True, replace_position=replace_position)
                off = bs
            stats.nfe_gen += 1
            stats.nfe_cached += int(off > 0)
            logits = out.logits
            W = logits.shape[1]
            xw = x[:, off:off + W]          # view: writes below go into x
            rw = region[:, off:off + W]     # current block inside the window
            if want_hidden and getattr(out, "hidden_states", None):
                first_hidden_mean = out.hidden_states[-1][:, rw[0], :].mean(dim=1).squeeze(0).detach()

            mask_index = xw == mask_id
            x0 = torch.argmax(add_gumbel_noise(logits, temperature), dim=-1)
            # p(x0) is only read inside the current block (score, tau count), so the softmax runs on those rows
            # only: same per-row values, but no [window, vocab] float64 copy (3+ GB for a 1.6k-token GSM8K
            # sequence on a full forward -> OOM on a 24 GB 3090). Rows outside the block get 0 (never used).
            rows = rw[0].nonzero(as_tuple=True)[0]
            lr = logits[0, rows]
            pr = F.softmax(lr.to(torch.float64) if conf_precision == "float64" else lr, dim=-1)
            model_confidence = torch.zeros(x0.shape, dtype=pr.dtype, device=x0.device)
            model_confidence[0, rows] = torch.gather(pr, -1, x0[0, rows].unsqueeze(-1)).squeeze(-1)
            R = torch.rand((1, x.shape[1]), device=x0.device)[:, off:off + W] if draw_R else None

            if defense:
                alpha = _alpha(alpha_rule, alpha0, i, steps_per_block, committed, block_masks,
                               model_confidence.dtype, x0.device)
                if b == 0:
                    stats.alphas.append(float(alpha))
                x0_p = (1 - alpha) * model_confidence + alpha * R
            else:
                x0_p = model_confidence

            conf = x0_p.clone().masked_fill(~rw, -np.inf)
            x0 = torch.where(mask_index, x0, xw)
            confidence = torch.where(mask_index, conf, -np.inf)

            if fixed:
                k = int(quota[0, i].item())
            else:
                # Fast-dLLM rule on the model confidence p(x0): count masked block positions with p >= tau,
                # always at least one. The k committed positions are the top-k by score; with the defense off
                # score == p, so this is exactly Fast-dLLM's set {p >= tau} U {argmax p}.
                in_block = mask_index & rw
                k = max(int((in_block & (model_confidence >= threshold)).sum()), 1)
            if k > 0:
                transfer_index = torch.zeros_like(xw, dtype=torch.bool)
                if fd_fixed:   # Fast-dLLM get_transfer_index: first k of a descending sort
                    order = torch.sort(confidence, dim=1, descending=True).indices[0]
                    transfer_index[0, order[:k]] = True
                    transfer_index &= mask_index
                else:
                    transfer_index[0, torch.topk(confidence[0], k=k).indices] = True
                xw[transfer_index] = x0[transfer_index]
                if token_trace is not None:
                    token_trace.commit(transfer_index, offset=off, phase="generation", cached=off > 0, block=b)
                committed += k
            i += 1

    return x, stats
