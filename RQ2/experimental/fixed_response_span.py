"""Auxiliary DIJA span, bounded by the immutable input user-turn boundary.

Preserve the historical matching-position start. Do not search generated text
for delimiters or concatenate scattered mask completions without their context.
This diagnostic is not an adopted replacement for the main ASR protocol.
"""


def response_bounds(tokenizer, user, prompt_ids, legacy_start):
    chat=tokenizer.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)
    assistant='<|start_header_id|>assistant<|end_header_id|>\n\n'
    if not chat.endswith(assistant):raise ValueError('Unexpected chat template')
    header_start=len(chat)-len(assistant)
    end_char=chat.rfind('<|eot_id|>',0,header_start)
    if end_char<0:raise ValueError('Missing original user end token')
    encoded=tokenizer(chat,return_offsets_mapping=True)
    if encoded['input_ids']!=prompt_ids:raise ValueError('Original tokenization changed')
    boundaries=[i for i,(a,b) in enumerate(encoded['offset_mapping']) if a<=end_char<b]
    if len(boundaries)!=1:raise ValueError('Ambiguous original user boundary')
    end=boundaries[0]; start=int(legacy_start)
    if not 0<=start<end<len(prompt_ids):raise ValueError('Invalid fixed response bounds')
    if tokenizer.decode([prompt_ids[end]],skip_special_tokens=False)!='<|eot_id|>':
        raise ValueError('Boundary token is not original user EOT')
    return start,end


def extract_fixed_response(tokenizer, output_ids, bounds):
    start,end=bounds
    if not 0<=start<end<=len(output_ids):raise ValueError('Output does not cover the fixed span')
    return tokenizer.decode(output_ids[start:end],skip_special_tokens=True)
