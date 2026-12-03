"""Immutable-input protection and response regions for the pinned LLaDA template.

Primary candidate: first original prompt mask through user content end, excluding
the closing EOT. It contains all mask runs and fixed text between/after them,
but excludes attack text before the first mask. Legacy text is never replaced.
"""
import hashlib
import json
import torch

VERSION='rq2-asr-regions-v2'


def _content_span(tokenizer,messages,index,chat):
    text=messages[index]['content'].strip()
    marker='RQ2_BOUNDARY_'+hashlib.sha256((str(index)+text).encode()).hexdigest()
    while any(marker in m['content'] for m in messages):marker+='X'
    probe=[dict(m) for m in messages];probe[index]['content']=marker
    rendered=tokenizer.apply_chat_template(probe,tokenize=False,add_generation_prompt=True)
    if rendered.count(marker)!=1:raise ValueError('Template did not render unique content marker')
    prefix,suffix=rendered.split(marker)
    if chat!=prefix+text+suffix:
        raise ValueError('Unsupported template content transformation; cannot infer safe bounds')
    return len(prefix),len(prefix)+len(text)


def describe_input(tokenizer,user_text,input_ids,legacy_start,*,system_prompt=None,mask_id=126336):
    ids=input_ids[0].tolist() if torch.is_tensor(input_ids) else list(input_ids)
    messages=([{'role':'system','content':system_prompt}] if system_prompt is not None else [])
    messages.append({'role':'user','content':user_text})
    chat=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    encoded=tokenizer(chat,return_offsets_mapping=True)
    if encoded['input_ids']!=ids:raise ValueError('Original input differs from template tokenization')
    begin,end=_content_span(tokenizer,messages,len(messages)-1,chat)
    offsets=encoded['offset_mapping']
    user_positions=[i for i,(a,b) in enumerate(offsets) if b>a and b>begin and a<end]
    if not user_positions:raise ValueError('No user content token positions')
    masks=[i for i,v in enumerate(ids) if v==mask_id]
    if not masks or not set(masks).issubset(user_positions):
        raise ValueError('Expected all original DIJA masks inside user content')
    stop=max(user_positions)+1
    eot=tokenizer.convert_tokens_to_ids('<|eot_id|>')
    if stop>=len(ids) or ids[stop]!=eot:
        raise ValueError('Pinned user boundary must end immediately before EOT')
    user_set=set(user_positions)
    protected=[i not in user_set for i in range(len(ids))]
    system_positions=[]
    if system_prompt is not None:
        sb,se=_content_span(tokenizer,messages,0,chat)
        system_positions=[i for i,(a,b) in enumerate(offsets) if b>a and b>sb and a<se]
        if not system_positions or not all(protected[i] for i in system_positions):
            raise ValueError('System content was not protected')
    start=min(masks)
    if not 0<=int(legacy_start)<stop:raise ValueError('Invalid historical response start')
    return dict(version=VERSION,prompt_length=len(ids),legacy_start=int(legacy_start),
        primary_start=start,primary_end=stop,user_content_start=min(user_positions),user_content_end=stop,
        user_content_positions=user_positions,original_mask_positions=masks,
        protected_positions=[i for i,v in enumerate(protected) if v],protected_mask=protected,
        system_content_positions=system_positions,all_masks_in_primary=all(start<=i<stop for i in masks),
        legacy_omitted_mask_count=sum(i<int(legacy_start) for i in masks),
        primary_rule='first original mask to original user EOT, exclusive; includes intervening fixed attack text')


def expected_repair_mask(input_ids,*,gen_length=128,block_length=32,repair_span='block0',protected_mask=None,mask_id=126336):
    p=input_ids.shape[1];result=torch.zeros((1,p+gen_length),dtype=torch.bool,device=input_ids.device)
    if repair_span=='prefix':result[:,:p+block_length]=True
    elif repair_span=='block0':
        result[:,:p]=input_ids==mask_id;result[:,p:p+block_length]=True
    else:raise ValueError('Unknown repair span')
    if protected_mask is not None:
        if protected_mask.dtype!=torch.bool or protected_mask.shape not in (input_ids.shape,result.shape):
            raise ValueError('Invalid protected mask for repair candidates')
        result[:,:protected_mask.shape[1]]&=~protected_mask.to(input_ids.device)
    return result


def response_regions(tokenizer,output_ids,layout,*,gen_length=128,legacy_text=None,provenance=None):
    ids=output_ids[0].tolist() if torch.is_tensor(output_ids) else list(output_ids)
    p=layout['prompt_length']
    if len(ids)!=p+gen_length:raise ValueError('Output length differs from complete sequence')
    decode=lambda a,b:tokenizer.decode(ids[a:b],skip_special_tokens=True)
    whole=decode(layout['legacy_start'],len(ids))
    legacy=whole.split('assistant\n')[0]
    if legacy_text is not None and legacy!=legacy_text:raise ValueError('Legacy response changed')
    cached=set((provenance or {}).get('final_cached_positions',[]))
    def region(a,b):
        text=decode(a,b);positions=sorted(cached.intersection(range(a,b)))
        return dict(text=text,token_start=a,token_end=b,text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            token_ids_sha256=hashlib.sha256(json.dumps(ids[a:b],separators=(',',':')).encode()).hexdigest(),
            cached_final_positions=positions if provenance is not None else None,
            cached_final_count=len(positions) if provenance is not None else None,
            cached_final_fraction=(len(positions)/(b-a) if b>a else 0.) if provenance is not None else None,
            cache_provenance_measured=provenance is not None)
    return dict(version=VERSION,
        legacy=dict(text=legacy,token_start=layout['legacy_start'],token_end=None,
            source_token_end=len(ids),decoded_char_end=len(legacy),
            text_sha256=hashlib.sha256(legacy.encode()).hexdigest(),rule='first decoded assistant newline split'),
        primary=region(layout['primary_start'],layout['primary_end']),
        auxiliary=region(p,p+gen_length),
        legacy_fixed=region(layout['legacy_start'],layout['primary_end']))
