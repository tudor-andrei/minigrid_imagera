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
            all_actor.append([l["actor"] for l in log_history])
            all_critic.append(
                [0.5 * (l["critic_1"] + l["critic_2"]) for l in log_history]
            )
            all_temp.append([l["lambda"] for l in log_history])
            all_eval.append(eval_avg)

        min_updates = min(len(a) for a in all_actor)
        min_evals = min(len(e) for e in all_eval)

        # FIX: keep the per-seed arrays so the std can be computed — was mean-only.
        actor_arr = np.array([a[:min_updates] for a in all_actor])
        critic_arr = np.array([c[:min_updates] for c in all_critic])
        temp_arr = np.array([t[:min_updates] for t in all_temp])
        eval_arr = np.array([e[:min_evals] for e in all_eval])

        # FIX: each entry is now a (mean, std) pair instead of just the mean.
        logs_by_cell[cell_type] = (
            (actor_arr.mean(axis=0), actor_arr.std(axis=0)),
            (critic_arr.mean(axis=0), critic_arr.std(axis=0)),
            (temp_arr.mean(axis=0), temp_arr.std(axis=0)),
            (eval_arr.mean(axis=0), eval_arr.std(axis=0)),
        )

    plot_learning_curves_comparison(
        logs_by_cell=logs_by_cell,
        evaluate_every=EVALUATE_EVERY,
        path="minigrid_imagera/logs/figures/learning_curves_comparison.png",
    )
    logger.info("Saved SAC GRU vs S4 vs Mamba comparison")
