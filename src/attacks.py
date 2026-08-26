"""PGD (L2) attacks for adversarial robustness evaluation and training.

Used to complete the rob-con-gen comparison: adversarial accuracy of
standard / adversarially-trained / contrastively-trained models.
"""

import torch


def pgd(loss_fn, x, eps, steps=7, step_size=None, clamp=(0.0, 1.0)):
    """L2 PGD on a black-box scalar loss_fn(x_perturbed) -> loss.

    Returns adversarial examples maximizing the loss within an L2 ball.
    clamp=None leaves outputs unbounded (vector data); (lo, hi) clamps to
    a valid range (images).
    """
    is_image = x.ndim >= 3

    def flat_norm(t):
        return t.flatten(1).norm(dim=1).clamp(min=1e-12)

    def view(t):
        return t.view(-1, 1, 1, 1) if is_image else t.view(-1, 1)

    step_size = step_size or (2.5 * eps / steps)
    delta = torch.randn_like(x)
    radius = eps * torch.rand(len(x), device=x.device)
    delta = delta * view(radius / flat_norm(delta)).detach()

    for _ in range(steps):
        delta.requires_grad_(True)
        loss = loss_fn(x + delta)
        grad = torch.autograd.grad(loss, delta)[0]
        with torch.no_grad():
            delta = delta + step_size * grad / view(flat_norm(grad))
            delta = delta * view((eps / flat_norm(delta)).clamp(max=1.0))
            if clamp is not None:
                delta.clamp_(clamp[0] - x, clamp[1] - x)

    return (x + delta).detach()


def pgd_attack(model, x, y, loss_fn, eps, steps=7, clamp=(0.0, 1.0)):
    return pgd(lambda xp: loss_fn(model(xp), y), x, eps, steps=steps,
               clamp=clamp)


@torch.enable_grad()
def adv_accuracy(model, x, y, loss_fn, eps, steps=7, clamp=(0.0, 1.0),
                 batch_size=512):
    """Accuracy under strongest-of-steps PGD at radius eps."""
    correct = 0
    for i in range(0, len(x), batch_size):
        xb, yb = x[i:i + batch_size], y[i:i + batch_size]
        xadv = pgd_attack(model, xb, yb, loss_fn, eps, steps=steps, clamp=clamp)
        with torch.no_grad():
            correct += (model(xadv).argmax(1) == yb).sum().item()
    return correct / len(x)
