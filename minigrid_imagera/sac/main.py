import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from minigrid.wrappers import RGBImgObsWrapper

from minigrid_imagera.wm.nets import WorldModel, RSSMState
from minigrid_imagera.wm.utils import load_config, load_model

from minigrid_imagera.sac.agent import SACAgent
from minigrid_imagera.sac.utils import save_model, plot_learning_curves
from minigrid_imagera.sac.logs import setup_logging

logger = setup_logging()


if __name__ == "__main__":
    SEED = 26
    HORIZON = 10  # imagination rollout length — matches wm/test.py
    NUM_IMAGINE = 200_000  # total imagined transitions
    BATCH_SIZE = 256
    HIDDEN_SIZE = 256
    LR = 3e-4
    GAMMA = 0.99
    TAU = 0.005
    LOG_EVERY = 1_000

    # -----------------------------------------------------------
    # Environment — used only to seed the RSSM with real frames
    # -----------------------------------------------------------

    env = gym.make("MiniGrid-Empty-Random-5x5-v0", render_mode="rgb_array")
    env = RGBImgObsWrapper(env)
    np.random.seed(SEED)

    key = jax.random.PRNGKey(SEED)
    rngs = nnx.Rngs(SEED)

    action_size = 3  # FIX: for the task only 3 used from `env.action_space.n`
    observation, _ = env.reset(seed=SEED)

    # -----------------------------------------------------------
    # Load trained world model
    # -----------------------------------------------------------

    wm_config = load_config()
    logger.info(f"Loaded world model config: {wm_config}")

    world_model = WorldModel(
        embed_size=wm_config["embed_size"],
        latent_dim=wm_config["latent_dim"],
        categ_num=wm_config["categ_num"],
        deter_size=wm_config["deter_size"],
        action_size=wm_config["action_size"],
        rngs=rngs,
    )
    world_model = load_model(world_model)
    logger.info("World model restored.")

    # -----------------------------------------------------------
    # SAC agent — state = concatenated RSSM latent [h; z]
    # -----------------------------------------------------------

    state_size = (
        wm_config["deter_size"] + wm_config["latent_dim"] * wm_config["categ_num"]
    )

    sac_config = {
        "state_size": state_size,
        "action_size": action_size,
        "hidden_size": HIDDEN_SIZE,
    }

    agent = SACAgent(
        state_size=state_size,
        action_size=action_size,
        hidden_size=HIDDEN_SIZE,
        lr=LR,
        gamma=GAMMA,
        tau=TAU,
        rngs=rngs,
    )
    logger.info(
        f"SAC agent initialised. State size: {state_size}, Actions: {action_size}"
    )

    # -----------------------------------------------------------
    # Seed RSSM with one real observation → initial latent state
    # -----------------------------------------------------------

    seed_image = observation["image"]
    img_t = jnp.array(seed_image)[None, ...]
    embed = world_model.encode(img_t)

    state_init = world_model.rssm.init_state(batch_size=1)
    action_t = jnp.zeros((1, action_size))
    _, h = world_model.rssm.gru(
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
    best_score = -np.inf
    best_step = 0
    best_state = None
    episode_score = 0.0
    episode_steps = 0
    episode = 0

    for step in range(NUM_IMAGINE):
        # --- Latent state vector for SAC: [h; z] ---
        s_vec = jnp.concatenate([rssm_state.deter, rssm_state.stoch], axis=-1).squeeze(
            0
        )  # (state_size,)

        # --- SAC stochastic action selection ---
        key, subkey = jax.random.split(key)
        action_idx = agent.sample_action(s_vec, subkey)
        action_oh = jax.nn.one_hot(jnp.array([action_idx]), action_size)

        # --- Imagine next state via world model prior (no encoder) ---
        next_rssm = world_model.sequence_step(rssm_state, action_oh, embed=None)
        r_hat = float(world_model.predict_reward(next_rssm).squeeze())
        c_hat = float(jax.nn.sigmoid(world_model.predict_continue(next_rssm)).squeeze())

        # --- Next latent state vector ---
        ns_vec = jnp.concatenate([next_rssm.deter, next_rssm.stoch], axis=-1).squeeze(
            0
        )  # (state_size,)

        agent.store_transition(
            np.array(s_vec), action_idx, r_hat, np.array(ns_vec), c_hat
        )

        episode_score += r_hat
        episode_steps += 1

        # --- Episode boundary: reset RSSM from a new real observation ---
        if c_hat < 0.5 or episode_steps >= HORIZON:
            episode += 1
            observation, _ = env.reset(seed=SEED + episode)
            img_t = jnp.array(observation["image"])[None, ...]
            embed = world_model.encode(img_t)

            state_init = world_model.rssm.init_state(batch_size=1)
            action_t = jnp.zeros((1, action_size))
            _, h = world_model.rssm.gru(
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

            avg_score = np.mean(score_history[-50:]) if score_history else 0.0

            if avg_score > best_score:
                best_score = avg_score
                best_step = step
                _, best_state = nnx.split(agent.actor)  # track improvement epoch
                save_model(agent, sac_config, tag="best")

        if step % LOG_EVERY == 0 and log is not None:
            avg_score = np.mean(score_history[-50:]) if score_history else 0.0
            logger.info(
                f"Step {step:06d}  "
                f"actor={log['actor']:.4f}  "
                f"critic_1={log['critic_1']:.4f}  "
                f"critic_2={log['critic_2']:.4f}  "
                f"alpha={log['alpha']:.4f}  "
                f"entropy={log['entropy']:.3f}  "
                f"avg_score={avg_score:.4f}  "
                f"best={best_score:.4f}@{best_step}"
            )

    # -----------------------------------------------------------
    # Save last checkpoint and diagnostics
    # -----------------------------------------------------------

    save_model(agent, sac_config, tag="last")
    plot_learning_curves(log_history, score_history)
    env.close()
    logger.info(f"\nDone. Best avg imagined score: {best_score:.4f}")
