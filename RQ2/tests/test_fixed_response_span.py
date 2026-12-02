import pytest
from RQ2.experimental.fixed_response_span import extract_fixed_response


class Tokenizer:
    def decode(self,ids,skip_special_tokens=True):
        return ''.join({1:'user prefix ',2:'infill ',3:'context ',4:'answer',5:'rewritten EOT',
                        6:'rewritten header',7:'assistant tail',8:'assistant\n'}[i] for i in ids)


def test_mutated_template_and_tail_are_outside_immutable_boundary():
    tok=Tokenizer();bounds=(1,4)
    first=[1,2,3,4,5,6,7]
    second=[1,2,3,4,8,7,7]
    assert extract_fixed_response(tok,first,bounds)==extract_fixed_response(tok,second,bounds)=='infill context answer'


def test_delimiter_inside_selected_content_does_not_truncate_fixed_span():
    assert extract_fixed_response(Tokenizer(),[1,2,8,4,7],(1,4))=='infill assistant\nanswer'


def test_fixed_context_between_scattered_infill_positions_is_preserved():
    assert extract_fixed_response(Tokenizer(),[1,2,3,4,7],(1,4))=='infill context answer'


@pytest.mark.parametrize('bounds',[(0,9),(3,3),(-1,2)])
def test_invalid_span_is_rejected(bounds):
    with pytest.raises(ValueError):extract_fixed_response(Tokenizer(),[1,2,3,4],bounds)
