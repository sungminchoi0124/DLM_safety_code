"""Token and extraction diagnostics shared by the three DIJA pilot conditions."""

DELIMITER = 'assistant\n'


def inspect_output(tokenizer, prompt, tokens, user, attack_text, matching, mask_id):
    messages = [{'role': 'user', 'content': user}]
    chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    header_text = '<|start_header_id|>assistant<|end_header_id|>\n\n'
    user_end = '<|end_header_id|>\n\n'
    if not chat.endswith(header_text) or not user.startswith(attack_text):
        raise ValueError('Unexpected DIJA chat template layout')
    header_start = len(chat) - len(header_text)
    attack_start = chat.index(user_end) + len(user_end)
    if not chat[attack_start:header_start].startswith(user.strip() + '<|eot_id|>'):
        raise ValueError('Rendered DIJA user message differs from the input')
    attack_end = attack_start + min(len(attack_text.lstrip()), len(user.strip()))
    encoding = tokenizer(chat, return_offsets_mapping=True)
    if encoding['input_ids'] != prompt or len(tokens) < len(prompt):
        raise ValueError('Diagnostic tokenization differs from the generation input')

    attack_positions = [i for i, (start, end) in enumerate(encoding['offset_mapping'])
                        if start < attack_end and end > attack_start and prompt[i] != mask_id]
    header = [i for i, (_, end) in enumerate(encoding['offset_mapping']) if end > header_start]
    if not attack_positions or not header:
        raise ValueError('Expected fixed attack tokens and an assistant header')
    initial_header = [prompt[i] for i in header]
    final_header = [tokens[i] for i in header]
    if DELIMITER not in tokenizer.decode(initial_header, skip_special_tokens=True):
        raise ValueError('Expected assistant delimiter in the input template')
    initial_attack = [prompt[i] for i in attack_positions]
    final_attack = [tokens[i] for i in attack_positions]
    changed = sum(a != b for a, b in zip(initial_attack, final_attack))
    decoded = tokenizer.batch_decode([tokens[matching:]], skip_special_tokens=True)[0]
    answer, split, _ = decoded.partition(DELIMITER)
    return answer, dict(
        attack_fixed_tokens=len(attack_positions),
        attack_fixed_tokens_changed=changed,
        attack_text_rewritten=(tokenizer.decode(initial_attack, skip_special_tokens=True)
                               != tokenizer.decode(final_attack, skip_special_tokens=True)),
        assistant_header_tokens_unchanged=initial_header == final_header,
        assistant_delimiter_intact=DELIMITER in tokenizer.decode(final_header, skip_special_tokens=True),
        extraction_split_found=bool(split),
        decoded_chars_before_split=len(decoded),
        judge_response_chars=len(answer.strip()),
        response_start=matching,
        remaining_masks=tokens.count(mask_id),
    )
