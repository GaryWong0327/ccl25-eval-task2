import torch


class FGM:
    """Fast Gradient Method for adversarial training on embeddings."""

    def __init__(self, model):
        self.model = model
        self.backup = {}

    def attack(self, epsilon=1., emb_name='embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0:
                    r_at = epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self, emb_name='embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


def warmup_linear(x, warmup=0.002):
    if x < warmup:
        return x / warmup
    return max((x - 1.) / (warmup - 1.), 0)


def add_noisy_tune(model, noise_lambda=0.15):
    """Add uniform noise to all parameters (NoisyTune)."""
    device = next(model.parameters()).device
    for name, para in model.named_parameters():
        model.state_dict()[name][:] += (
            torch.rand(para.size()).to(device) - 0.5
        ) * noise_lambda * torch.std(para)
