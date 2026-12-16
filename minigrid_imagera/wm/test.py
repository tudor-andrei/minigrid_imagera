"""
test.py — Load a trained WorldModel and run a pure imagination rollout.

Imagination rollout: starting from a real observed frame, the model
transitions entirely in latent space for H steps using only the prior
p(z_t | h_t), without any encoder call after the seed step.
This is the core inference loop used by the actor in DreamerV3.
"""

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from minigrid.wrappers import RGBImgObsWrapper

from minigrid_imagera.wm.nets import WorldModel, RSSMState
from minigrid_imagera.wm.utils import load_config, load_model, plot_imagined_sequence
from minigrid_imagera.wm.logs import setup_logging

logger = setup_logging()


def main():
    # -----------------------------------------------------------
    # Hyperparameters
    # -----------------------------------------------------------

    CELL_TYPE = "mamba"
    SEED = 26
    CHECKPOINT = "best"  # 'best' or 'last'
    HORIZON = 10  # imagination rollout length

    # Architecture hyperparameters are restored from the checkpoint's
    # config.pkl (saved by save_wm in main.py) rather than hardcoded
    # here — guarantees the WorldModel shell exactly matches the trained
    # weights regardless of what hyperparameters were used at train time.
    config = load_config(cell_type=CELL_TYPE, tag=CHECKPOINT)
    logger.info(f"Loaded config: {config}")

    # -----------------------------------------------------------
    # Environment (needed only to get a seed frame)
    # -----------------------------------------------------------

    env = gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array")
    env = RGBImgObsWrapper(env)

    np.random.seed(SEED)
    rngs = nnx.Rngs(SEED)
    key = jax.random.PRNGKey(SEED)

    observation, _ = env.reset(seed=SEED)
    seed_image = observation["image"]  # (H, W, C) uint8 — context frame

    # -----------------------------------------------------------
    # Build model shell and restore weights
    # -----------------------------------------------------------

    world_model = WorldModel(
        embed_size=config["embed_size"],
        latent_dim=config["latent_dim"],
        categ_num=config["categ_num"],
        deter_size=config["deter_size"],
        action_size=config["action_size"],
        cell_type=config["cell_type"],
        rngs=rngs,
    )
    world_model = load_model(world_model, cell_type=CELL_TYPE, tag=CHECKPOINT)

    ACTION_SIZE = config["action_size"]

    # -----------------------------------------------------------
    # Seed the RSSM with one real observation (posterior step)
    # -----------------------------------------------------------

    state = world_model.rssm.init_state(batch_size=1)
    image_t = jnp.array(seed_image)[None, ...]  # (1, H, W, C)
    embed = world_model.encode(image_t)

    # FIX: mirror training episode start — zero state, but a real one-hot action (never a zero vector).
    key, subkey = jax.random.split(key)
    seed_action = int(jax.random.randint(subkey, (), 0, ACTION_SIZE))
    action_t = jax.nn.one_hot(jnp.array([seed_action]), ACTION_SIZE)
    h, _ = world_model.rssm.gru(
        state.deter,
        jnp.concatenate([state.stoch, action_t], axis=-1),
    )
    z, _ = world_model.posterior(h, embed)
    state = RSSMState(deter=h, stoch=z)

    logger.info(f"Seed frame encoded. Beginning {HORIZON}-step imagination rollout.")

    # -----------------------------------------------------------
    # Pure imagination rollout — prior only, no encoder
    # -----------------------------------------------------------

    imagined_frames = []
    imagined_rewards = []
    imagined_conts = []

    for step in range(HORIZON):
        # Random action — replace with a learned actor when available
        key, subkey = jax.random.split(key)
        action_idx = int(jax.random.randint(subkey, (), 0, ACTION_SIZE))
        action_t = jax.nn.one_hot(
            jnp.array([action_idx]), ACTION_SIZE
        )  # (1, action_size)

        # Transition purely in latent space (prior, no observation)
        state = world_model.sequence_step(state, action_t, embed=None)

        # Decode imagined observation
        x_hat = world_model.decode(state)  # (1, H, W, 3) in [0,1]
        r_hat = float(world_model.predict_reward(state).squeeze())
        c_hat = float(jax.nn.sigmoid(world_model.predict_continue(state)).squeeze())
        # FIX: mirror training — zero the carried state after an imagined terminal step.
        state = RSSMState(
            deter=state.deter * (c_hat > 0.5),
            stoch=state.stoch * (c_hat > 0.5),
        )

        # FIX: decoder output is in [0,1] again instead of symexp; scale to pixel space.
        # imagined_frames.append(np.array(jnp.clip(symexp(x_hat[0]), 0, 255).astype(jnp.uint8)))
        imagined_frames.append(
            np.array(jnp.clip(x_hat[0] * 255, 0, 255).astype(jnp.uint8))
        )
        imagined_rewards.append(r_hat)
        imagined_conts.append(c_hat)

        logger.info(
            f"  step {step + 1:02d}  action={action_idx}  "
            f"reward={r_hat:+.4f}  continue={c_hat:.3f}"
        )

    # -----------------------------------------------------------
    # Plot: seed frame + imagined trajectory
    # -----------------------------------------------------------

    plot_imagined_sequence(
        seed_image, imagined_frames, imagined_rewards, imagined_conts
    )

    env.close()
    logger.info("Done.")


if __name__ == "__main__":
    main()
