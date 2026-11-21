"""Descriptive diagnostics and exports for a paired causal probe."""

import csv
import json

import numpy as np
from scipy.stats import t as student_t
import torch


def q_value_diagnostics(keep, replace, actions, is_malicious):
    mask = keep.mask
    vectors = {
        "Q_raw": keep.raw[mask],
        "Q_center": keep.center[mask],
        "Q_adv": keep.submitted[:, :, keep.target, :][mask],
        "Q_median": replace.replacement[mask],
    }
    # On a benign target the attack leaves the submitted Q unchanged.
    if not is_malicious:
        torch.testing.assert_close(vectors["Q_raw"], vectors["Q_adv"], atol=0, rtol=0)
    chosen_actions = actions[mask]
    chosen = {key: values.gather(1, chosen_actions).squeeze(1) for key, values in vectors.items()}
    metrics = {}
    for key, left, right in (
        ("q_raw_adv_difference", "Q_adv", "Q_raw"),
        ("q_adv_center_difference", "Q_adv", "Q_center"),
        ("q_adv_median_difference", "Q_adv", "Q_median"),
    ):
        delta = vectors[left] - vectors[right]
        chosen_delta = chosen[left] - chosen[right]
        metrics[key] = delta.norm(dim=-1).mean().item()
        metrics[key + "_frobenius"] = delta.norm().item()
        metrics[key + "_chosen_mean_signed"] = chosen_delta.mean().item()
        metrics[key + "_chosen_mean_abs"] = chosen_delta.abs().mean().item()
    return {
        **metrics,
        "q_difference": metrics["q_adv_median_difference_chosen_mean_abs"],
        "directional_displacement_applies_to_target": is_malicious,
        "Q_adv_semantics": "forged_submission" if is_malicious else "unchanged_benign_submission",
        "valid_batch_time_indices": mask.nonzero().tolist(),
        "chosen_action_ids": chosen_actions.squeeze(1).tolist(),
        "vectors": {key: values.tolist() for key, values in vectors.items()},
        "attack_lambdas_by_valid_transition": keep.lambdas[mask].squeeze(-1).tolist(),
    }


def decision_metrics(keep_q, replace_q, available, valid, target):
    available = available.bool()
    valid = valid.bool() & available.any(dim=-1)
    keep_action = keep_q.masked_fill(~available, -torch.inf).argmax(dim=-1)
    replace_action = replace_q.masked_fill(~available, -torch.inf).argmax(dim=-1)
    disagreement = keep_action != replace_action
    # Compare value estimates for the same action selected by Keep.
    keep_choice = keep_action.unsqueeze(-1)
    gap = (keep_q.gather(-1, keep_choice) - replace_q.gather(-1, keep_choice)).abs().squeeze(-1)
    target_valid = valid[..., target]
    valid_choices = available & valid.unsqueeze(-1)
    return {
        "action_disagreement_rate": disagreement[valid].double().mean().item(),
        "disagreement_count": int(disagreement[valid].sum()),
        "valid_action_count": int(valid.sum()),
        "target_action_disagreement_rate": disagreement[..., target][target_valid].double().mean().item(),
        "target_valid_action_count": int(target_valid.sum()),
        "chosen_action_q_gap": gap[valid].mean().item(),
        "max_available_q_difference": (keep_q - replace_q).abs()[valid_choices].max().item(),
    }


def paired_returns(keep, replace, seeds):
    if len(keep) != len(seeds) or len(replace) != len(seeds) or not seeds:
        raise ValueError("Each evaluation seed must have one return from each branch")
    differences = np.asarray(keep, dtype=float) - np.asarray(replace, dtype=float)
    count = len(seeds)
    mean = float(differences.mean())
    std = float(differences.std(ddof=1)) if count > 1 else None
    se = std / count ** 0.5 if std is not None else None
    half_width = float(student_t.ppf(0.975, count - 1) * se) if se is not None else None
    return {
        "keep_episode_returns": keep, "replace_episode_returns": replace,
        "evaluation_seeds": seeds, "paired_episode_return_differences": differences.tolist(),
        "mean_delta_return": mean, "std_delta_return": std, "paired_standard_error": se,
        "paired_t_interval_95": [mean - half_width, mean + half_width] if half_width is not None else None,
        "interval_scope": "descriptive_conditional_on_training_snapshot_and_target",
    }


CSV_FIELDS = (
    "seed", "warmup", "target_agent_id", "ground_truth", "hdbscan_decision",
    "probe_hdbscan_decision", "lambda_positive_rate", "q_raw_adv_difference",
    "q_adv_center_difference", "q_adv_median_difference", "q_difference", "K",
    "q_tot_difference", "td_loss_difference", "gradient_l2_difference",
    "parameter_l2_difference", "action_disagreement_rate", "valid_action_count",
    "chosen_action_q_gap", "R_keep", "R_replace", "delta_return", "mean_delta_return",
    "std_delta_return", "paired_standard_error", "paired_t_interval_95", "evaluation_seeds",
    "evaluation_episode_returns", "intervention_seconds", "training_seconds", "evaluation_seconds",
)


def write_csv(path, runs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for run in runs:
            for record in run["records"]:
                row = {**record, "evaluation_episode_returns": {
                    "keep": record["keep_episode_returns"], "replace": record["replace_episode_returns"],
                    "paired_differences": record["paired_episode_return_differences"],
                }}
                writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value
                                 for key, value in row.items()})


def write_plots(directory, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    series = {}
    for run in runs:
        for row in run["records"]:
            key = (row["seed"], row["warmup"], row["target_agent_id"], row["ground_truth"])
            series.setdefault(key, []).append(row)
    fig, ax = plt.subplots(layout="constrained")
    labels = []
    for index, (key, rows) in enumerate(series.items()):
        labels.append(f"Agent {key[2]}\n{key[3]} (seed {key[0]}, warmup {key[1]})")
        for offset, row in zip(np.linspace(-0.17, 0.17, len(rows)), rows):
            ax.scatter(index + offset, row["delta_return"])
            ax.annotate(f"K={row['K']}", (index + offset, row["delta_return"]),
                        xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.axhline(0, color="0.75", linewidth=1)
    ax.set(xticks=range(len(labels)), xticklabels=labels, ylabel="Keep − Replace mean return",
           title="Paired return differences by target")
    fig.savefig(directory / "return_by_target.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(layout="constrained")
    for key, rows in series.items():
        ax.plot([r["K"] for r in rows], [r["delta_return"] for r in rows], marker="o",
                label=f"Agent {key[2]} ({key[3]}), seed {key[0]}")
    ax.axhline(0, color="0.75", linewidth=1)
    ax.set(xlabel="Additional updates K", ylabel="Keep − Replace mean return",
           title="Return difference at measured K")
    ax.legend()
    fig.savefig(directory / "return_by_k.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    pairs = (("parameter_l2_difference", "action_disagreement_rate", "Parameter L2", "Action disagreement"),
             ("parameter_l2_difference", "delta_return", "Parameter L2", "Mean return difference"),
             ("action_disagreement_rate", "delta_return", "Action disagreement", "Mean return difference"))
    for ax, (x, y, xlabel, ylabel) in zip(axes, pairs):
        for key, rows in series.items():
            ax.scatter([r[x] for r in rows], [r[y] for r in rows], label=f"Agent {key[2]}")
        ax.set(xlabel=xlabel, ylabel=ylabel)
    axes[0].legend()
    fig.suptitle("Observed pairs by target and K")
    fig.savefig(directory / "parameters_actions_returns.png", dpi=160)
    plt.close(fig)
