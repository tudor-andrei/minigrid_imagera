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

# FIX: must match the training observation wrapper.
# from minigrid.wrappers import RGBImgObsWrapper
from minigrid.wrappers import RGBImgPartialObsWrapper

from minigrid_imagera.wm.nets import WorldModel, RSSMState
from minigrid_imagera.wm.utils import (
    load_config,
    load_model,
    warm_start,
    plot_imagined_sequence,
)
from minigrid_imagera.wm.logs import setup_logging

logger = setup_logging()


def main():
    # -----------------------------------------------------------
    # Hyperparameters
    # -----------------------------------------------------------

    CELL_TYPE = "gru"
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

    # FIX: same environment/wrapper as main.py.
    # env = gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array")
    # env = RGBImgObsWrapper(env)
    env = gym.make("MiniGrid-SimpleCrossingS9N1-v0", render_mode="rgb_array")
    env = RGBImgPartialObsWrapper(env)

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

    # state = world_model.rssm.init_state(batch_size=1)
    # image_t = jnp.array(seed_image)[None, ...]  # (1, H, W, C)
    # embed = world_model.encode(image_t)
    # FIX: mirror training episode start — zero state, but a real one-hot action (never a zero vector).
    # key, subkey = jax.random.split(key)
    # seed_action = int(jax.random.randint(subkey, (), 0, ACTION_SIZE))
    # action_t = jax.nn.one_hot(jnp.array([seed_action]), ACTION_SIZE)
    # h, _ = world_model.rssm.gru(
    #     state.deter,
    #     jnp.concatenate([state.stoch, action_t], axis=-1),
    # )
    # z, _ = world_model.posterior(h, embed)
    # state = RSSMState(deter=h, stoch=z)
    # FIX: seed_image stays the real reset frame x_0 (shown as the first plot column).
    # The warm-up runs 4 turn-only steps in the env and ends in the same start pose.

    # -----------------------------------------------------------
    # Ground-truth episode — forward-biased policy, reaches the goal
    # -----------------------------------------------------------
    # FIX: replay a real goal-reaching episode so imagined frames can be compared against ground truth.
    # Same forward-biased policy as the WM data collection; layouts are disjoint from the training seeds.
    EXPLORE_PROBS = jnp.array([0.2, 0.2, 0.6])

    for attempt in range(100):
        observation, _ = env.reset(seed=SEED + 2_000_000 + attempt)
        state, _, key = warm_start(world_model, env, key, ACTION_SIZE)

        episode_actions = []
        episode_frames = []
        episode_rewards = []
        done = False

        while not done:
            key, subkey = jax.random.split(key)
            action_idx = int(jax.random.choice(subkey, ACTION_SIZE, p=EXPLORE_PROBS))
            observation, reward, terminated, truncated, _ = env.step(action_idx)
            done = terminated or truncated
            episode_actions.append(action_idx)
            episode_frames.append(
                observation["image"]
            )  # x_{t+1}, paired with a_t as in training
            episode_rewards.append(float(reward))

        if episode_rewards[-1] > 0 and len(episode_actions) > HORIZON + 10:
            break

    assert episode_rewards[-1] > 0, "No goal-reaching episode found in 100 attempts."

    # -----------------------------------------------------------
    # Context — posterior steps on the real episode up to the last HORIZON steps
    # -----------------------------------------------------------

    # FIX: identical start as the collection loop (same seed, same warm-up), then posterior steps.
    observation, _ = env.reset(seed=SEED + 2_000_000 + attempt)
    state, _, key = warm_start(world_model, env, key, ACTION_SIZE)

    context_length = (
        len(episode_actions) - HORIZON
    )  # the goal is the final step of the episode

    for step in range(context_length):
        image_t = jnp.array(episode_frames[step])[None, ...]  # (1, H, W, C)
        action_t = jax.nn.one_hot(jnp.array([episode_actions[step]]), ACTION_SIZE)
        embed = world_model.encode(image_t)
        state = world_model.sequence_step(state, action_t, embed)

    # FIX: last real context frame is shown as the seed column (t=0).
    seed_image = episode_frames[context_length - 1]

    logger.info(f"Seed frame encoded. Beginning {HORIZON}-step imagination rollout.")

    # -----------------------------------------------------------
    # Pure imagination rollout — prior only, no encoder
    # -----------------------------------------------------------

    imagined_frames = []
    imagined_rewards = []
    imagined_conts = []

    for step in range(HORIZON):
        # FIX: real recorded action instead of a random one, so imagination is comparable to ground truth.
        action_idx = episode_actions[context_length + step]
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

        imagined_frames.append(
            np.array(jnp.clip(x_hat[0] * 255, 0, 255).astype(jnp.uint8))
        )
        imagined_rewards.append(r_hat)
        imagined_conts.append(c_hat)

        logger.info(
            f"  step {step + 1:02d}  action={action_idx}  "
            f"reward={r_hat:+.4f}  true_reward={episode_rewards[context_length + step]:+.4f}  "
            f"continue={c_hat:.3f}"
        )

    # -----------------------------------------------------------
    # Plot: seed frame + imagined trajectory vs ground truth
    # -----------------------------------------------------------

    # FIX: second row shows the real frames and rewards for the same HORIZON steps.
    plot_imagined_sequence(
        seed_image,
        imagined_frames,
        imagined_rewards,
        imagined_conts,
        real_frames=episode_frames[context_length:],
        real_rewards=episode_rewards[context_length:],
    )

    env.close()
    logger.info("Done.")


if __name__ == "__main__":
    main()
