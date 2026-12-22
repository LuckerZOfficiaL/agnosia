import torch


def compute_jvp(module, primal_params, frozen_params, buffers, dparams, x):
    """
    Computes J(x) * v, where J is Jacobian wrt primal_params only.
    """
    with torch.inference_mode(False), torch.set_grad_enabled(True):
        def functional_fwd(p_params):
            state_dict = {**p_params, **frozen_params, **buffers}
            return torch.func.functional_call(module, state_dict, (x,))

        _, jvp_val = torch.func.jvp(functional_fwd, (primal_params,), (dparams,))
    return jvp_val

def compute_vjp(module, primal_params, frozen_params, buffers, v, x):
    """
    Computes J(x)^T * v, where J is Jacobian wrt primal_params only.
    """
    with torch.inference_mode(False), torch.set_grad_enabled(True):
        def functional_fwd(p_params):
            state_dict = {**p_params, **frozen_params, **buffers}
            return torch.func.functional_call(module, state_dict, (x,))
        _, vjp_fn = torch.func.vjp(functional_fwd, primal_params)

        vjp_val = vjp_fn(v)[0]
        
    return vjp_val

def JTJ_operator(v, module, primal_params, frozen_params, buffers, dataloader, device="cuda"):
    """
    Computes E[J^T J] v over the dataloader.
    """
    w_total = None
    for x, _ in dataloader:
        x = x.to(device)
        u = compute_jvp(module, primal_params, frozen_params, buffers, v, x)
        w = compute_vjp(module, primal_params, frozen_params, buffers, u, x)
        
        if w_total is None:
            w_total = w
        else:
            w_total = {k: w_total[k] + w[k] for k in w}
            
    w_mean = {k: w_total[k] / len(dataloader) for k in w_total}
    return w_mean