import torch

def clip_grad_norm(parameters, max_norm: float) -> float:
    params_with_grad = [p for p in parameters if p.grad is not None]

    squared_norms_sum = 0.0
    for p in params_with_grad:
        squared_norms_sum += p.grad.detach().norm().item() ** 2
    
    total_norm = squared_norms_sum ** 0.5

    if total_norm > max_norm:
        scale = max_norm / total_norm
        for p in params_with_grad:
            p.grad.detach().mul_(scale)
    
    return total_norm
