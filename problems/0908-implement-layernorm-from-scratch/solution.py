import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    # TODO: normalize over the last dim, then affine-transform with gamma and beta
    means = x.mean(dim=-1, keepdim=True)
    variances = x.var(dim=-1, keepdim=True, unbiased=False)
    y = gamma * (x - means) / torch.sqrt(variances + eps) + beta
    return y