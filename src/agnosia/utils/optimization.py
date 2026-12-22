from time import perf_counter

import torch
import tqdm
import wandb

from agnosia.utils.dict_ops import dict_add, dict_dot


def cg(JTJ, b, max_iter=20, tol=1e-6):
    x = {k: torch.zeros_like(b[k]) for k in b} # zero initial guess
    r = {k: b[k].clone() for k in b}
    p = {k: r[k].clone() for k in r}
    rsold = dict_dot(r, r)

    base_step = wandb.run.step
    print(f"CG Init | Residual Norm: {rsold.item():.4f}")

    for i in tqdm.tqdm(range(max_iter)):
        t_start = perf_counter()
        
        Ap = JTJ(p)
        pAp = dict_dot(p, Ap)
        
        if pAp.abs() < 1e-8:
            print("Curvature is zero! Exiting.")
            break
            
        alpha = rsold / pAp
        alpha = torch.clamp(alpha, -1e3, 1e3)
        x = dict_add(x, p, alpha)
        
        if (i + 1) % 10 == 0:
            Ax = JTJ(x)
            r = {k: b[k] - Ax[k] for k in b}
        else:
            r = dict_add(r, Ap, -alpha)
        
        rsnew = dict_dot(r, r)
        
        t_end = perf_counter()
        dt = t_end - t_start
        
        wandb.log({"cg/alpha": alpha.item(), "cg/curvature": pAp.item(), "cg/rsold": rsnew.item(), "cg/iter_time": dt}, step=base_step + i + 1)

        if rsnew < tol:
            break
            
        beta = rsnew / rsold
        p = dict_add(r, p, beta)
        rsold = rsnew
        
    return x