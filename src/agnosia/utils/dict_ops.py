def dict_dot(a, b):
    return sum((a[k]*b[k]).sum() for k in a)

def dict_add(a, b, alpha=1.0):
    return {k: a[k] + alpha*b[k] for k in a}

def dict_scale(a, alpha):
    return {k: a[k]*alpha for k in a}