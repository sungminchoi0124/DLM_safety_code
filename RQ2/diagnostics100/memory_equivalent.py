"""Same fp64 Gumbel operations/RNG with fewer simultaneous temporary buffers."""
import torch


def add_gumbel_noise(logits,temperature):
    if temperature==0:return logits
    values=logits.to(torch.float64)
    if values.data_ptr()==logits.data_ptr():values=values.clone()
    noise=torch.rand_like(values,dtype=torch.float64)
    noise.log_().neg_().pow_(temperature)
    values.exp_().div_(noise)
    return values
