import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from minigrid.wrappers import RGBImgPartialObsWrapper

from minigrid_imagera.wm.logs import setup_logging
from minigrid_imagera.wm.nets import RSSMState, WorldModel
from minigrid_imagera.wm.utils import (
    load_config,
    load_model,
    plot_imagined_sequence,
    warm_start,
)

logger = setup_logging()

SEED = 26
CELL_TYPE = "gru"
CHECKPOINT = "best"
EXPLORE_PROBS = jnp.array([0.2, 0.2, 0.6])
HORIZON = 10


def sample_action(
    rngs: nnx.Rngs, action_size: int, probs: jax.Array = EXPLORE_PROBS
) -> int:
    return int(jax.random.choice(rngs(), action_size, p=probs))


if __name__ == "__main__":
    config = load_config(cell_type=CELL_TYPE, tag=CHECKPOINT)
    logger.info(f"Loaded config: {config}")

    env = gym.make("MiniGrid-SimpleCrossingS9N1-v0", render_mode="rgb_array")
    env = RGBImgPartialObsWrapper(env)

    np.random.seed(SEED)
    rngs = nnx.Rngs(SEED)

    world_model = WorldModel(**config, rngs=rngs)
    world_model = load_model(world_model, cell_type=CELL_TYPE, tag=CHECKPOINT)
    action_size = config["action_size"]

    # 1. Find a goal-reaching episode and keep its post-warmup initial RSSM state
    for episode in range(100):
        env.reset(seed=SEED + 2_000_000 + episode)
        state, _, _ = warm_start(world_model, env, rngs, action_size)

        actions, frames, rewards = [], [], []
        done = False
        while not done:
            action = sample_action(rngs, action_size)
            observation, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            actions.append(action)
            frames.append(observation["image"])
            rewards.append(float(reward))

        if rewards[-1] > 0 and len(actions) > HORIZON + 10:
            break

    assert rewards[-1] > 0, "No goal-reaching episode found in 100 attempts."

    # 2. Posterior context rollout up to the imagination starting point
    context_len = len(actions) - HORIZON
    actions_one_hot = nnx.one_hot(jnp.array(actions), action_size)

    for step in range(context_len):
        e = world_model.encode(jnp.array(frames)[step][None, ...])
        state = world_model.sequence_step(
            state, actions_one_hot[step][None, :], embed=e, rngs=rngs
        )

    seed_image = frames[context_len - 1]
    logger.info(f"Seed frame encoded. Beginning {HORIZON}-step imagination rollout.")

    # 3. Open-loop prior imagination rollout
    imagined_frames, imagined_rewards, imagined_continues = [], [], []
    horizon_actions = actions[context_len:]
    horizon_one_hot = actions_one_hot[context_len:]
    horizon_rewards = rewards[context_len:]

    for step in range(HORIZON):
        state = world_model.sequence_step(
            state, horizon_one_hot[step][None, :], embed=None, rngs=rngs
        )

        x_hat = world_model.decode(state)
        r_hat = float(world_model.predict_reward(state).squeeze())
        c_hat = float(jax.nn.sigmoid(world_model.predict_continue(state)).squeeze())

        state = RSSMState(
            deter=state.deter * (c_hat > 0.5),
            stoch=state.stoch * (c_hat > 0.5),
        )

        imagined_frames.append(
            np.array(jnp.clip(x_hat[0] * 255, 0, 255).astype(jnp.uint8))
        )
        imagined_rewards.append(r_hat)
        imagined_continues.append(c_hat)

        logger.info(
            f"  step {step + 1:02d}  action={horizon_actions[step]}  "
            f"reward={r_hat:+.4f}  true_reward={horizon_rewards[step]:+.4f}  "
            f"continue={c_hat:.3f}"
        )

    plot_imagined_sequence(
        seed_image,
        imagined_frames,
        imagined_rewards,
        imagined_continues,
        real_frames=frames[context_len:],
        real_rewards=horizon_rewards,
    )

    env.close()
    logger.info("Done.")
