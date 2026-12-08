"""Discrete skill-choice GRPO with path-credit advantage weighting."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def build_pa_grpo_rollout(
    old_scores,
    cf_scores,
    golden_mask,
    group_size=16,
    temperature=1.5,
    credit_margin=0.5,
    credit_weight=0.2,
    max_deficit=2.0,
    generator=None,
    actions=None,
):
    if old_scores.ndim != 2 or old_scores.shape != cf_scores.shape or old_scores.shape != golden_mask.shape:
        raise ValueError("Expected equal [B, K] score and label shapes")
    if group_size < 2 or temperature <= 0 or credit_weight < 0 or max_deficit < 0:
        raise ValueError("Invalid rollout hyperparameters")
    if not torch.isfinite(old_scores).all() or not torch.isfinite(cf_scores).all():
        raise ValueError("Non-finite policy scores")

    mask = golden_mask.bool()
    if not ((mask.sum(-1) > 0) & (mask.sum(-1) < mask.shape[-1])).all():
        raise ValueError("Every state requires both positive and negative candidates")

    lp = F.log_softmax(old_scores.float() / temperature, -1)
    cf = F.log_softmax(cf_scores.float() / temperature, -1)
    if actions is None:
        actions = torch.multinomial(lp.exp(), group_size, replacement=True, generator=generator)
    elif actions.shape != (old_scores.shape[0], group_size):
        raise ValueError("Explicit actions have incompatible shape")
    actions = actions.to(device=lp.device, dtype=torch.long)

    rewards = mask.gather(1, actions).float()
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    base = (rewards - rewards.mean(1, keepdim=True)) / (std + 1e-6)
    selected = lp.gather(1, actions)
    credit = (2 * rewards - 1) * (selected - cf.gather(1, actions))
    deficit = (credit_margin - credit).clamp(0, max_deficit)
    weights = 1 + credit_weight * deficit
    valid = (rewards.min(1).values == 0) & (rewards.max(1).values == 1)
    return {
        "actions": actions.detach(),
        "old_selected_logp": selected.detach(),
        "advantages": (base * weights).detach(),
        "base_advantages": base.detach(),
        "path_credit": credit.detach(),
        "weights": weights.detach(),
        "rewards": rewards.detach(),
        "valid": valid.detach(),
        "temperature": temperature,
    }


def pa_grpo_loss(new_scores, rollout, temperature=1.5, clip_eps=0.2, return_stats=False):
    if temperature != rollout["temperature"]:
        raise ValueError("Old and new policy temperatures differ")
    if not 0 < clip_eps < 1 or not torch.isfinite(new_scores).all():
        raise ValueError("Invalid clipping range or non-finite new scores")

    lp = F.log_softmax(new_scores.float() / temperature, -1)
    selected = lp.gather(1, rollout["actions"])
    ratio = torch.exp(selected - rollout["old_selected_logp"])
    if not torch.isfinite(ratio).all():
        raise FloatingPointError("Non-finite policy ratio")

    adv = rollout["advantages"]
    valid = rollout["valid"]
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)
    loss = -surrogate.mean(1)[valid].mean() if valid.any() else new_scores.sum() * 0
    if not return_stats:
        return loss

    with torch.no_grad():
        stats = {
            "loss": loss.item(),
            "valid_group_ratio": valid.float().mean().item(),
            "mean_reward": rollout["rewards"].mean().item(),
            "path_credit_mean": rollout["path_credit"].mean().item(),
            "path_credit_negative_ratio": (rollout["path_credit"] < 0).float().mean().item(),
            "credit_weight_mean": rollout["weights"].mean().item(),
            "clip_fraction": ((ratio - 1).abs() > clip_eps)[valid].float().mean().item() if valid.any() else 0.0,
            "ratio_max_deviation": (ratio - 1).abs().max().item(),
        }
    return loss, stats
