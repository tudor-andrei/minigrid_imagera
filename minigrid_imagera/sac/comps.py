import numpy as np
from minigrid_imagera.sac.utils import load_logs, plot_learning_curves_comparison
from minigrid_imagera.sac.logs import setup_logging

logger = setup_logging()

if __name__ == "__main__":
    EVALUATE_EVERY = 2_000
    CELL_TYPES = ("gru", "s4", "mamba")
    SEEDS = [26, 27, 28, 29, 30]
    TAG = "last"

    logs_by_cell = {}
    for cell_type in CELL_TYPES:
        all_actor, all_critic, all_temp, all_eval = [], [], [], []
        for seed in SEEDS:
            log_history, _, _, eval_avg = load_logs(
                cell_type=cell_type, seed=seed, tag=TAG
            )
            all_actor.append([log["actor"] for log in log_history])
            all_critic.append(
                [0.5 * (log["critic_1"] + log["critic_2"]) for log in log_history]
            )
            all_temp.append([log["lambda"] for log in log_history])
            all_eval.append(eval_avg)

        min_updates = min(len(a) for a in all_actor)
        min_evals = min(len(e) for e in all_eval)

        logs_by_cell[cell_type] = (
            np.mean([a[:min_updates] for a in all_actor], axis=0),  # actor_avg
            np.mean([c[:min_updates] for c in all_critic], axis=0),  # critic_avg
            np.mean([t[:min_updates] for t in all_temp], axis=0),  # temp_avg
            np.mean([e[:min_evals] for e in all_eval], axis=0),  # eval_avg
        )

    plot_learning_curves_comparison(
        logs_by_cell=logs_by_cell,
        evaluate_every=EVALUATE_EVERY,
        path="minigrid_imagera/logs/figures/learning_curves_comparison.png",
    )
    logger.info("Saved SAC GRU vs S4 vs Mamba comparison")
