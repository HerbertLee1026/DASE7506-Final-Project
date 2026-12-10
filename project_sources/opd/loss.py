import torch
from torch.nn import functional as F


def pack(prompts, responses, pad, device):
    if len(prompts) != len(responses) or not prompts or not all(prompts) or not all(responses):
        raise ValueError("Expected a nonempty prompt and completion for every row")
    width = max(len(p) + len(r) for p, r in zip(prompts, responses))
    tokens, attention, valid = [], [], []
    for p, r in zip(prompts, responses):
        padding = width - len(p) - len(r)
        tokens.append(p + r + [pad] * padding)
        attention.append([1] * (len(p) + len(r)) + [0] * padding)
        valid.append([False] * len(p) + [True] * len(r) + [False] * padding)
    return tuple(torch.tensor(x, device=device) for x in (tokens, attention, valid))


def aligned(logits, valid):
    return logits[:, :-1][valid[:, 1:]]


def objective(student, teacher, labels, kind):
    # Rows already correspond to the next valid completion token.
    if student.shape != teacher.shape or student.shape[0] != labels.numel() or not labels.numel():
        raise ValueError("Invalid aligned distributions")
    s = F.log_softmax(student.float(), dim=-1)
    t = F.log_softmax(teacher.detach().float(), dim=-1)
    p = s.exp()
    reverse = (p * (s - t)).sum(-1).mean()
    entropy = -(p * s).sum(-1).mean()
    if kind == "reverse_kl":
        loss = reverse
    elif kind == "forward_kl":
        loss = (t.exp() * (t - s)).sum(-1).mean()
    elif kind == "ce":
        loss = F.nll_loss(s, labels)
    else:
        raise ValueError(kind)
    return loss, reverse.detach(), entropy.detach()
