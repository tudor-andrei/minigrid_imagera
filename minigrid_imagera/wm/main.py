import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from minigrid.wrappers import RGBImgObsWrapper

from minigrid_imagera.wm.nets import RSSMState, WorldModel
from minigrid_imagera.wm.utils import (
    plot_conv_features,
    plot_original_vs_reconstruction,
    plot_reconstruction_sequence,
    plot_reconstruction_gif,
    plot_learning_losses,
    save_model,
)
from minigrid_imagera.wm.losses import train_step  # , world_model_loss
from minigrid_imagera.wm.logs import setup_logging

logger = setup_logging()

if __name__ == "__main__":
    SEED = 26

    # -----------------------------------------------------------
    # Environment
    # -----------------------------------------------------------

    env = gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array")
    env = RGBImgObsWrapper(env)

    # FIX: seed immediately after creation, before anything else:
    np.random.seed(SEED)

    key = jax.random.PRNGKey(SEED)
    rngs = nnx.Rngs(SEED)

    env.reset(seed=SEED)
    env.action_space.seed(SEED)

    episode = 0
    observation, _ = env.reset(seed=SEED + episode)

    image_shape = env.observation_space["image"].shape
    action_size = 3  # FIX: for the task only 3 used from `env.action_space.n`

    logger.info(f"Observation shape: {image_shape}")
    logger.info(f"Action size:       {action_size}")

    # DreamerV2/V3 categorical latent: latent_dim variables × categ_num classes.
    # Smaller than DreamerV3's 32*32=1024 but sufficient for a 3x3 grid environment.
    # Model hyperparameters — scaled for a fixed 40x40 single-layout environment.
    # DreamerV3 uses much larger models (embed=1024, deter=4096) for general envs.
    # stoch_size = latent_dim * categ_num = 8 * 8 = 64
    embed_size = 256  # spatial flatten gives 3200 input → 256 output is reasonable
    latent_dim = 8  # number of categorical variables — DreamerV3 uses 32
    categ_num = 8  # number of classes per variable — DreamerV3 uses 32
    deter_size = 512  # DreamerV3 uses 4096; 512 is a practical middle ground

    # Architecture hyperparameters — saved alongside the checkpoint so test.py
    # can rebuild an identical WorldModel shell without hardcoding these values.
    config = {
        "embed_size": embed_size,
        "latent_dim": latent_dim,
        "categ_num": categ_num,
        "deter_size": deter_size,
        "action_size": action_size,
    }

    world_model = WorldModel(
        embed_size=embed_size,
        latent_dim=latent_dim,
        categ_num=categ_num,
        deter_size=deter_size,
        action_size=action_size,
        rngs=rngs,
    )

    # -----------------------------------------------------------
    # Policy (random for now — placeholder for a real policy)
    # -----------------------------------------------------------

    # def policy(observation: Dict) -> int:
    #     # FIX: removed the dead `observation["image"]` statement.
    #     # When you implement a real policy, replace this body.
    #     return env.action_space.sample()

    def policy(key, action_size):
        key, subkey = jax.random.split(key)
        action = jax.random.randint(subkey, (), 0, action_size)
        return int(action), key

    # -----------------------------------------------------------
    # Data collection
    # -----------------------------------------------------------

    num_collect = 200_000  # steps in the replay buffer - enough episodes to cover all agent positions many times
    chunk_len = 50  # train on 50-step chunks — matches DreamerV2/V3 practice that uses T=64; 50 is equivalent for short episodes
    observations = []
    actions = []
    rewards = []
    continues = []

    for _ in range(num_collect):
        action, key = policy(key, action_size)
        observations.append(observation["image"])  # (H, W, C) uint8
        actions.append(action)

        observation, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        rewards.append(float(reward))
        continues.append(0.0 if done else 1.0)  # FIX: explicit float, not bool

        if done:
            episode += 1
            observation, _ = env.reset(
                seed=SEED + episode
            )  # FIX: unpack correctly (info was unused)

    images = jnp.array(observations)  # (T, H, W, C)
    actions = jnp.array(actions)
    actions = jax.nn.one_hot(actions, action_size)  # (T, action_size)

    batch = {
        "images": images,
        "actions": actions,
        "rewards": jnp.array(rewards, dtype=jnp.float32),
        "continues": jnp.array(continues, dtype=jnp.float32),
    }

    # -----------------------------------------------------------
    # Manual forward pass (sanity check shapes)
    # -----------------------------------------------------------

    # state          = world_model.rssm.init_state(batch_size=1)
    # embeds         = []
    # latents        = []
    # recons         = []
    # reward_preds   = []
    # continue_preds = []
    #
    # for step in range(chunk_len):
    #     image_t  = images[step][None, ...]    # (1, H, W, C)
    #     action_t = actions[step][None, :]     # (1, action_size)
    #     embed    = world_model.encode(image_t)
    #     state    = world_model.sequence_step(state, action_t, embed)
    #     x_hat    = world_model.decode(state)
    #     r_hat    = world_model.predict_reward(state)
    #     c_hat    = world_model.predict_continue(state)
    #     embeds.append(embed)
    #     latents.append(state.stoch)
    #     recons.append(x_hat)
    #     reward_preds.append(r_hat)
    #     continue_preds.append(c_hat)
    #
    # embeds         = jnp.concatenate(embeds,         axis=0)  # (chunk_len, embed_size)
    # latents        = jnp.concatenate(latents,        axis=0)  # (chunk_len, latent_size)
    # recons         = jnp.concatenate(recons,         axis=0)  # (chunk_len, H, W, C)
    # reward_preds   = jnp.concatenate(reward_preds,   axis=0)  # (chunk_len, 1)
    # continue_preds = jnp.concatenate(continue_preds, axis=0)  # (chunk_len, 1)
    #
    # print("Embeddings shape:   ", embeds.shape)
    # print("Latents shape:      ", latents.shape)
    # print("Reconstructions:    ", recons.shape)
    # print("Predicted rewards:  ", reward_preds.shape)
    # print("Continue preds:     ", continue_preds.shape)

    # -----------------------------------------------------------
    # Initial loss check — uncomment to verify loss values before training.
    # -----------------------------------------------------------

    # first_chunk    = {k: v[:chunk_len] for k, v in batch.items()}
    # total_loss, log = world_model_loss(world_model, first_chunk)
    # print(f"\nInitial losses (first chunk):")
    # for name, val in log.items():
    #     print(f"  {name:>16}: {float(val):.4f}")

    # -----------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------

    num_train_steps = 1_000_000  # 5 passes through the buffer on average
    log_every = 1_000  # was 10 — FIX: was `% 1` which printed every step

    # FIX: chain adam with gradient clipping at 1000 (V2) / 100 (V3)
    # Clipping prevent KL spikes from corrupting encoder/decoder weights during unstable chunks.
    # optimizer = nnx.Optimizer(world_model, optax.chain(optax.clip_by_global_norm(100.0), optax.adam(1e-4)), wrt=nnx.Param)

    # FIX: cosine decay schedule — lr starts at 1e-4 and decays to 1e-5 over
    # num_train_steps. Prevents divergence in late training on a fixed buffer.
    schedule = optax.cosine_decay_schedule(
        init_value=1e-4,
        decay_steps=num_train_steps,
        alpha=0.1,  # final lr = init_value * alpha = 1e-5
    )
    optimizer = nnx.Optimizer(
        world_model,
        optax.chain(
            optax.clip_by_global_norm(100.0),
            optax.adam(schedule),
        ),
        wrt=nnx.Param,
    )

    # Random chunk sampling (aligned with DreamerV3)
    # DreamerV3: sample B=16 chunks of T=64 per step from replay buffer.
    # Here: B=1, T=50 — same structure, smaller scale.
    T = batch["images"].shape[0]

    best_loss = float("inf")
    best_step = 0
    best_state = None
    log_history = []

    for i in range(num_train_steps):
        # Sample a random contiguous chunk from the replay buffer
        key, subkey = jax.random.split(key)
        t0 = int(jax.random.randint(subkey, (), 0, T - chunk_len))
        chunk = {k: v[t0 : t0 + chunk_len] for k, v in batch.items()}

        loss, log = train_step(world_model, optimizer, chunk)

        # Track best model state by saving graphstate when loss improves
        if float(loss) < best_loss:
            best_loss = float(loss)
            best_step = i
            _, best_state = nnx.split(world_model)

        if i % log_every == 0:
            log_history.append({k: float(v) for k, v in log.items()})
            logger.info(
                f"Step {i:04d}  total={float(loss):.4f}  "
                f"recon={float(log['reconstruction']):.4f}  "
                f"reward={float(log['reward']):.4f}  "
                f"cont={float(log['continue']):.4f}  "
                f"kl_dyn={float(log['dynamics']):.4f}  "
                f"repr={float(log['representation']):.4f}  "
                f"best={best_loss:.4f}@{best_step}"
            )

    # -----------------------------------------------------------
    # Save last checkpoint before restoring best weights
    # -----------------------------------------------------------

    save_model(world_model, config, tag="last")

    # Restore best weights before evaluation and plotting
    logger.info(
        f"\nRestoring best model from step {best_step} with loss {best_loss:.4f}"
    )
    graphdef, _ = nnx.split(world_model)
    world_model = nnx.merge(graphdef, best_state)

    # -----------------------------------------------------------
    # Save diagnostic plots (headless, no display needed)
    # -----------------------------------------------------------

    recons_chunk = []
    images_chunk = images[:chunk_len]
    continues_chunk = batch["continues"][
        :chunk_len
    ]  # FIX: needed to reset state at episode ends
    state = world_model.rssm.init_state(batch_size=1)

    for step in range(chunk_len):
        image_t = images[step][None, ...]
        action_t = actions[step][None, :]
        embed = world_model.encode(image_t)
        state = world_model.sequence_step(state, action_t, embed)
        recons_chunk.append(world_model.decode(state))
        # FIX: reset carried state at episode boundaries, matching world_model_loss.
        state = RSSMState(
            deter=state.deter * continues_chunk[step],
            stoch=state.stoch * continues_chunk[step],
        )

    recons_chunk = jnp.concatenate(recons_chunk, axis=0)
    pixel_mse = jnp.mean((recons_chunk - images_chunk.astype(jnp.float32) / 255.0) ** 2)
    logger.info(f"Pixel MSE after training: {float(pixel_mse):.6f}")

    plot_learning_losses(log_every, log_history)
    plot_conv_features(images, world_model)
    plot_original_vs_reconstruction(images_chunk, recons_chunk)
    plot_reconstruction_sequence(images_chunk, recons_chunk)
    plot_reconstruction_gif(images[:chunk_len], recons_chunk)

    # -----------------------------------------------------------
    # Save best checkpoint
    # -----------------------------------------------------------

    save_model(world_model, config, tag="best")

    env.close()
    logger.info("\nDone.")
