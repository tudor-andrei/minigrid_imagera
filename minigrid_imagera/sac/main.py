import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from minigrid.wrappers import RGBImgObsWrapper

from minigrid_imagera.wm.nets import WorldModel, RSSMState
from minigrid_imagera.wm.utils import load_config, load_model

from minigrid_imagera.sac.agent import SACAgent
from minigrid_imagera.sac.utils import (
    save_model,
    plot_learning_curves,
    save_logs,
    plot_multi_seed_curves,
)
from minigrid_imagera.sac.logs import setup_logging

logger = setup_logging()


def run_evaluation_rollout(world_model, agent, eval_env, action_size, seed):
    """
    FIX: new function — real-environment evaluation rollout, posterior-grounded
    (encoder + GRU at every step, mirroring sac/test.py's run_episode), greedy
    policy. Mirrors run_evaluation_rollout from the pendulum script, adapted
    for RSSM latent states instead of raw observations.
    """
    observation, _ = eval_env.reset(seed=seed)
    state = world_model.rssm.init_state(batch_size=1)
    rng = jax.random.PRNGKey(seed)
    a0 = int(jax.random.randint(rng, (), 0, action_size))
    action_t = jax.nn.one_hot(jnp.array([a0]), action_size)

    score = 0.0
    steps = 0
    done = False

    while not done:
        image_t = jnp.array(observation["image"])[None, ...]
        embed = world_model.encode(image_t)

        h, _ = world_model.rssm.gru(
            state.deter,
            jnp.concatenate([state.stoch, action_t], axis=-1),
        )
        z, _ = world_model.posterior(h, embed)
        state = RSSMState(deter=h, stoch=z)

        s_vec = jnp.concatenate([state.deter, state.stoch], axis=-1).squeeze(0)
        action_idx = agent.choose_action(
            s_vec
        )  # greedy, matching pendulum's eval policy
        action_t = jax.nn.one_hot(jnp.array([action_idx]), action_size)

        observation, reward, terminated, truncated, _ = eval_env.step(action_idx)
        done = terminated or truncated

        score += reward
        steps += 1

    return score, steps


if __name__ == "__main__":
    CELL_TYPE = (
        "mamba"  # FIX: "gru", "s4", or "mamba" — must match the trained WM's cell_type.
    )
    SEEDS = [26, 27, 28, 29, 30]  # FIX: multi-seed training — was a single SEED=26 run.
    HORIZON = 10  # imagination rollout length — matches wm/test.py
    NUM_IMAGINE = 200_000  # total imagined transitions
    BATCH_SIZE = 256
    HIDDEN_SIZE = 256
    LR = 3e-4
    GAMMA = 0.99
    TAU = 0.005
    LOG_EVERY = 1_000
    EVALUATE_EVERY = 2_000  # FIX: periodic real-environment evaluation, matching the
    # conventional practices — was missing entirely;
    # "best" was previously judged only on imagined training
    # episodes, never a held-out real-environment rollout.
    EVAL_WINDOW = 10  # FIX: moving-window size for eval score averaging,
    # analogous to other conventional practices.

    # -----------------------------------------------------------
    # Environment — used only to seed the RSSM with real frames
    # -----------------------------------------------------------

    for SEED in SEEDS:
        logger.info(f"\n=== Training SAC — seed {SEED} ===")

        env = gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array")
        env = RGBImgObsWrapper(env)
        eval_env = gym.make(
            "MiniGrid-Empty-5x5-v0", render_mode="rgb_array"
        )  # FIX: separate eval env matching
        eval_env = RGBImgObsWrapper(
            eval_env
        )  # conventional practices train_env/eval_env split.
        np.random.seed(SEED)

        key = jax.random.PRNGKey(SEED)
        rngs = nnx.Rngs(SEED)

        observation, _ = env.reset(seed=SEED)

        # -----------------------------------------------------------
        # Load trained world model
        # -----------------------------------------------------------

        wm_config = load_config(cell_type=CELL_TYPE, tag="best")
        logger.info(f"Loaded world model config: {wm_config}")

        world_model = WorldModel(
            embed_size=wm_config["embed_size"],
            latent_dim=wm_config["latent_dim"],
            categ_num=wm_config["categ_num"],
            deter_size=wm_config["deter_size"],
            action_size=wm_config["action_size"],
            cell_type=wm_config["cell_type"],
            rngs=rngs,
        )
        world_model = load_model(world_model, cell_type=CELL_TYPE, tag="best")
        logger.info("World model restored.")

        # -----------------------------------------------------------
        # SAC agent — state = concatenated RSSM latent [h; z]
        # -----------------------------------------------------------

        STATE_SIZE = (
            wm_config["deter_size"] + wm_config["latent_dim"] * wm_config["categ_num"]
        )
        ACTION_SIZE = wm_config["action_size"]

        sac_config = {
            "state_size": STATE_SIZE,
            "action_size": ACTION_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "lr": LR,
            "gamma": GAMMA,
            "tau": TAU,
        }

        agent = SACAgent(
            state_size=STATE_SIZE,
            action_size=ACTION_SIZE,
            hidden_size=HIDDEN_SIZE,
            lr=LR,
            gamma=GAMMA,
            tau=TAU,
            rngs=rngs,
        )
        logger.info(
            f"SAC agent initialised. State size: {STATE_SIZE}, Actions: {ACTION_SIZE}"
        )

        # -----------------------------------------------------------
        # Seed RSSM with one real observation → initial latent state
        # -----------------------------------------------------------

        seed_image = observation["image"]
        image_t = jnp.array(seed_image)[None, ...]
        embed = world_model.encode(image_t)

        state_init = world_model.rssm.init_state(batch_size=1)
        key, subkey = jax.random.split(key)
        seed_action = int(jax.random.randint(subkey, (), 0, ACTION_SIZE))
        action_t = jax.nn.one_hot(jnp.array([seed_action]), ACTION_SIZE)
        h, _ = world_model.rssm.gru(
            state_init.deter,
            jnp.concatenate([state_init.stoch, action_t], axis=-1),
        )
        z, _ = world_model.posterior(h, embed)
        rssm_state = RSSMState(deter=h, stoch=z)

        logger.info("RSSM seeded. Beginning imagination-based SAC training.")

        # -----------------------------------------------------------
        # Training loop — pure imagination rollouts, no env interaction
        # -----------------------------------------------------------

        score_history = []
        log_history = []
        eval_score_history = []  # FIX: real-env eval scores, one per evaluation
        eval_average_score_history = []  # FIX: moving-window average, mirrors pendulum's average_scores
        best_eval_score = -np.inf  # FIX: separate from imagined-based tracking
        best_step = 0
        episode_score = 0.0
        episode_steps = 0
        episode = 0

        for step in range(NUM_IMAGINE):
            # --- Latent state vector for SAC: [h; z] ---
            s_vec = jnp.concatenate(
                [rssm_state.deter, rssm_state.stoch], axis=-1
            ).squeeze(0)  # (state_size,)

            # --- SAC stochastic action selection ---
            key, subkey = jax.random.split(key)
            action_idx = agent.sample_action(s_vec, subkey)
            action_oh = jax.nn.one_hot(jnp.array([action_idx]), ACTION_SIZE)

            # --- Imagine next state via world model prior (no encoder) ---
            next_rssm = world_model.sequence_step(rssm_state, action_oh, embed=None)
            r_hat = float(world_model.predict_reward(next_rssm).squeeze())
            c_hat = float(
                jax.nn.sigmoid(world_model.predict_continue(next_rssm)).squeeze()
            )

            # --- Next latent state vector ---
            ns_vec = jnp.concatenate(
                [next_rssm.deter, next_rssm.stoch], axis=-1
            ).squeeze(0)  # (state_size,)

            agent.store_transition(
                np.array(s_vec), action_idx, r_hat, np.array(ns_vec), c_hat
            )

            episode_score += r_hat
            episode_steps += 1

            # --- Episode boundary: reset RSSM from a new real observation ---
            if c_hat < 0.5 or episode_steps >= HORIZON:
                episode += 1
                observation, _ = env.reset(seed=SEED + episode)
                image_t = jnp.array(observation["image"])[None, ...]
                embed = world_model.encode(image_t)

                state_init = world_model.rssm.init_state(batch_size=1)
                key, subkey = jax.random.split(key)
                seed_action = int(jax.random.randint(subkey, (), 0, ACTION_SIZE))
                action_t = jax.nn.one_hot(jnp.array([seed_action]), ACTION_SIZE)
                h, _ = world_model.rssm.gru(
                    state_init.deter,
                    jnp.concatenate([state_init.stoch, action_t], axis=-1),
                )
                z, _ = world_model.posterior(h, embed)
                rssm_state = RSSMState(deter=h, stoch=z)

                score_history.append(episode_score)
                episode_score = 0.0
                episode_steps = 0
            else:
                rssm_state = next_rssm

            # --- SAC gradient update ---
            key, subkey = jax.random.split(key)
            log = agent.learn(BATCH_SIZE, subkey)

            if log is not None:
                log_history.append(log)

            # FIX: periodic real-environment evaluation replaces imagined-score
            # based checkpoint selection with a held-out ground-truth rollout.
            if step % EVALUATE_EVERY == 0:
                eval_score, eval_steps = run_evaluation_rollout(
                    world_model,
                    agent,
                    eval_env,
                    ACTION_SIZE,
                    seed=SEED + step,
                )
                eval_score_history.append(eval_score)

                window = min(EVAL_WINDOW, len(eval_score_history))
                eval_avg = np.mean(eval_score_history[-window:])
                eval_average_score_history.append(eval_avg)

                logger.info(
                    f"  [eval] step {step:06d}  score={eval_score:.4f}  "
                    f"steps={eval_steps}  avg={eval_avg:.4f}  best={best_eval_score:.4f}"
                )

                if eval_avg > best_eval_score:
                    best_step = step
                    best_eval_score = eval_avg
                    save_model(
                        agent, sac_config, cell_type=CELL_TYPE, seed=SEED, tag="best"
                    )

            if step % LOG_EVERY == 0 and log is not None:
                avg_score = np.mean(score_history[-50:]) if score_history else 0.0
                logger.info(
                    f"Step {step:06d}  "
                    f"actor={log['actor']:.4f}  "
                    f"critic_1={log['critic_1']:.4f}  "
                    f"critic_2={log['critic_2']:.4f}  "
                    f"lambda={log['lambda']:.4f}  "
                    f"entropy={log['entropy']:.3f}  "
                    f"avg_score={eval_avg:.4f}  "
                    f"best={best_eval_score:.4f}@{best_step}"
                )

        # -----------------------------------------------------------
        # Save last checkpoint and diagnostics — namespaced by seed
        # -----------------------------------------------------------

        plot_learning_curves(
            log_history,
            score_history,
            eval_score_history,
            eval_average_score_history,
            EVALUATE_EVERY,
            path=f"minigrid_imagera/logs/figures/learning_curves_seed_{SEED}.png",  # FIX: per-seed path — was
            # overwritten by each seed
        )

        save_model(agent, sac_config, cell_type=CELL_TYPE, seed=SEED, tag="last")
        save_logs(
            log_history,
            score_history,
            eval_score_history,
            eval_average_score_history,  # FIX: was missing — save_logs now requires these
            cell_type=CELL_TYPE,
            seed=SEED,
            tag="last",
        )  # FIX: new call, see utils.py addition below

        logger.info(f"Seed {SEED} done. Best eval avg score: {best_eval_score:.4f}")

    plot_multi_seed_curves(
        seeds=SEEDS, evaluate_every=EVALUATE_EVERY, cell_type=CELL_TYPE
    )
