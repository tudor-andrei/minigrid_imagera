import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from minigrid.wrappers import RGBImgPartialObsWrapper

from minigrid_imagera.wm.nets import RSSMState, WorldModel
from minigrid_imagera.wm.utils import (
    plot_conv_features,
    plot_original_vs_reconstruction,
    plot_reconstruction_sequence,
    plot_reconstruction_gif,
    plot_learning_losses,
    save_model,
    save_logs,
)
from minigrid_imagera.wm.losses import train_step
from minigrid_imagera.wm.logs import setup_logging

logger = setup_logging()

SEED = 26
CELL_TYPE = "gru"
EMBED_SIZE = 256
LATENT_DIM = 8
CATEG_NUM = 8
DETER_SIZE = 512
NUM_COLLECT = 200_000
NUM_TRAIN = 1_000_000
BATCH_SIZE = 10
BATCH_LEN = 50
ACTION_SIZE = 3
EXPLORE_PROBS = jnp.array([0.2, 0.2, 0.6])
INIT_LR = 1e-4
MIN_LR_RATIO = 0.1
MAX_NORM = 100.0
LOG_EVERY = 1_000


def sample_action(
    rngs: nnx.Rngs, action_size: int, probs: jax.Array = EXPLORE_PROBS
) -> int:
    action = jax.random.choice(rngs(), action_size, p=probs)
    return int(action)


if __name__ == "__main__":
    env = gym.make("MiniGrid-SimpleCrossingS9N1-v0", render_mode="rgb_array")
    env = RGBImgPartialObsWrapper(env)

    np.random.seed(SEED)
    rngs = nnx.Rngs(SEED)
    observation, _ = env.reset(seed=SEED)

    IMAGE_SHAPE = env.observation_space["image"].shape
    ACTION_SIZE = 3

    logger.info(f"Observation shape: {IMAGE_SHAPE}")
    logger.info(f"Action size:       {ACTION_SIZE}")

    config = {
        "embed_size": EMBED_SIZE,
        "latent_dim": LATENT_DIM,
        "categ_num": CATEG_NUM,
        "deter_size": DETER_SIZE,
        "action_size": ACTION_SIZE,
        "cell_type": CELL_TYPE,
    }

    world_model = WorldModel(
        embed_size=EMBED_SIZE,
        latent_dim=LATENT_DIM,
        categ_num=CATEG_NUM,
        deter_size=DETER_SIZE,
        action_size=ACTION_SIZE,
        cell_type=CELL_TYPE,
        rngs=rngs,
    )

    schedule = optax.cosine_decay_schedule(
        init_value=INIT_LR, decay_steps=NUM_TRAIN, alpha=MIN_LR_RATIO
    )
    optimizer = nnx.Optimizer(
        world_model,
        optax.chain(optax.clip_by_global_norm(MAX_NORM), optax.adam(schedule)),
        wrt=nnx.Param,
    )

    episode = 0
    observation, _ = env.reset(seed=SEED + episode)

    initial_frame = observation["image"]

    observations = []
    actions = []
    rewards = []
    continues = []

    for _ in range(NUM_COLLECT):
        action = sample_action(rngs, ACTION_SIZE)

        observation, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        actions.append(action)
        observations.append(observation["image"])
        rewards.append(float(reward))
        continues.append(0.0 if done else 1.0)

        if done:
            episode += 1
            observation, _ = env.reset(seed=SEED + episode)

    buffer = {
        "images": jnp.array(observations),
        "actions": nnx.one_hot(jnp.array(actions), ACTION_SIZE),
        "rewards": jnp.array(rewards, dtype=jnp.float32),
        "continues": jnp.array(continues, dtype=jnp.float32),
    }

    logger.info(f"Goal events: {int(sum(r > 0 for r in rewards))} / {episode} episodes")

    buffer_len = buffer["images"].shape[0]

    best_loss = float("inf")
    best_step = 0
    best_state = None
    log_history = []

    for step in range(NUM_TRAIN):
        batch_indices = jax.random.randint(
            rngs(), shape=(BATCH_SIZE,), minval=0, maxval=buffer_len - BATCH_LEN
        )
        batch = {
            field: jnp.stack(
                [
                    data[batch_index : batch_index + BATCH_LEN]
                    for batch_index in batch_indices
                ],
                axis=0,
            )
            for field, data in buffer.items()
        }

        loss, log = train_step(world_model, optimizer, buffer, rngs)
        loss = float(loss)

        if loss < best_loss:
            best_loss, best_step = loss, step
            best_state = nnx.state(world_model)

        if step % LOG_EVERY == 0:
            metrics = {k: float(v) for k, v in log.items()}
            log_history.append(metrics)
            logger.info(
                f"Step {step:04d}  total={loss:.4f}  "
                f"recon={metrics['reconstruction']:.4f}  "
                f"reward={metrics['reward']:.4f}  "
                f"cont={metrics['continue']:.4f}  "
                f"kl_dyn={metrics['dynamics']:.4f}  "
                f"kl_repr={metrics['representation']:.4f}  "
                f"best={best_loss:.4f}@{best_step}"
            )

    save_model(world_model, config, cell_type=CELL_TYPE, tag="last")
    save_logs(log_history, cell_type=CELL_TYPE, tag="last")

    goal_indices = jnp.nonzero(buffer["rewards"] > 0)[0]

    if len(goal_indices) > 0:
        eval_start = int(
            np.clip(goal_indices[0] - BATCH_LEN // 2, 0, buffer_len - BATCH_LEN - 1)
        )
        state = world_model.rssm.init_state(batch_size=1)
        for batch_step in range(eval_start, eval_start + BATCH_LEN):
            embed = world_model.encode(buffer["images"][batch_step][None, ...])
            state = world_model.sequence_step(
                state, buffer["actions"][batch_step][None, :], embed, rngs=rngs
            )
            if buffer["rewards"][batch_step] > 0:
                logger.info(
                    f"Goal step: true={float(buffer['rewards'][batch_step]):.3f}  "
                    f"pred={float(world_model.predict_reward(state).squeeze()):.3f}"
                )
            state = RSSMState(
                deter=state.deter * buffer["continues"][batch_step],
                stoch=state.stoch * buffer["continues"][batch_step],
            )

    logger.info(
        f"\nRestoring best model from step {best_step} with loss {best_loss:.4f}"
    )
    nnx.update(world_model, best_state)

    recon_images = []
    eval_images = buffer["images"][:BATCH_LEN]
    eval_continues = buffer["continues"][:BATCH_LEN]
    state = world_model.rssm.init_state(batch_size=1)

    for batch_step in range(BATCH_LEN):
        embed = world_model.encode(buffer["images"][batch_step][None, ...])
        state = world_model.sequence_step(
            state, buffer["actions"][batch_step][None, :], embed, rngs=rngs
        )
        recon_images.append(world_model.decode(state))
        state = RSSMState(
            deter=state.deter * eval_continues[batch_step],
            stoch=state.stoch * eval_continues[batch_step],
        )

    recon_images = jnp.concatenate(recon_images, axis=0)
    pixel_mse = jnp.mean((recon_images * 255.0 - eval_images.astype(jnp.float32)) ** 2)
    logger.info(f"Pixel MSE after training: {float(pixel_mse):.6f}")

    plot_learning_losses(LOG_EVERY, log_history)
    plot_conv_features(buffer["images"], world_model)
    plot_original_vs_reconstruction(eval_images, recon_images)
    plot_reconstruction_sequence(eval_images, recon_images, initial_frame=initial_frame)
    plot_reconstruction_gif(eval_images, recon_images, initial_frame=initial_frame)

    save_model(world_model, config, cell_type=CELL_TYPE, tag="best")
    save_logs(log_history, cell_type=CELL_TYPE, tag="best")

    env.close()
    logger.info("\nDone.")
