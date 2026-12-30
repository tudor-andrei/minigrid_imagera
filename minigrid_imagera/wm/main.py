import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

# FIX: partial egocentric RGB view (7x7 tiles * 8px = 56x56x3) instead of the full-grid view.
# from minigrid.wrappers import RGBImgObsWrapper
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
from wm.losses import world_model_loss, train_step
from wm.logs import setup_logging

logger = setup_logging()

if __name__ == "__main__":
    CELL_TYPE = "gru"
    SEED = 26
    # DreamerV2/V3 categorical latent: latent_dim variables × categ_num classes.
    # Smaller than DreamerV3's 32*32=1024 but sufficient for a 3x3 grid environment.
    # Model hyperparameters — scaled for a fixed 40x40 single-layout environment.
    # DreamerV3 uses much larger models (embed=1024, deter=4096) for general envs.
    # stoch_size = latent_dim * categ_num = 8 * 8 = 64
    EMBED_SIZE = 256  # spatial flatten gives 3200 input → 256 output is reasonable
    LATENT_DIM = 8  # number of categorical variables — DreamerV3 uses 32
    CATEG_NUM = 8  # number of classes per variable — DreamerV3 uses 32
    DETER_SIZE = 512  # DreamerV3 uses 4096; 512 is a practical middle ground
    NUM_COLLECT = 200_000  # steps in the replay buffer - enough episodes to cover all agent positions many times
    BATCH_SIZE = 10  # FIX: DreamerV3-aligned batch size that uses B=16 — was implicit B=1 (single chunk per step)
    CHUNK_LEN = 50  # train on 50-step chunks — matches DreamerV2/V3 practice that uses T=64; 50 is equivalent for short episodes.
    NUM_TRAIN = 1_000_000  # 5 passes through the buffer on average
    LOG_EVERY = 1_000

    # -----------------------------------------------------------
    # Environment
    # -----------------------------------------------------------

    # FIX: SimpleCrossingS9N1 with the agent's partial view. The layout is regenerated
    # at every reset (seeded by SEED + episode), so the model must infer it from what it sees.
    # env = gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array")
    # env = RGBImgObsWrapper(env)
    env = gym.make("MiniGrid-SimpleCrossingS9N1-v0", render_mode="rgb_array")
    env = RGBImgPartialObsWrapper(env)

    np.random.seed(SEED)
    key = jax.random.PRNGKey(SEED)
    rngs = nnx.Rngs(SEED)

    env.reset(seed=SEED)
    env.action_space.seed(SEED)

    IMAGE_SHAPE = env.observation_space["image"].shape
    ACTION_SIZE = 3  # FIX: for the task only 3 used from `env.action_space.n`

    logger.info(f"Observation shape: {IMAGE_SHAPE}")
    logger.info(f"Action size:       {ACTION_SIZE}")

    # Architecture hyperparameters — saved alongside the checkpoint so test.py
    # can rebuild an identical WorldModel shell without hardcoding these values.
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

    # -----------------------------------------------------------
    # Policy (random for now — placeholder for a real policy)
    # -----------------------------------------------------------

    # FIX: uniform-random almost never reaches the goal in a 9x9 crossing → reward head learns ~0.
    # Forward-biased exploration yields many more goal events.
    def policy(key, action_size):
        key, subkey = jax.random.split(key)
        action = jax.random.choice(subkey, action_size, p=jnp.array([0.2, 0.2, 0.6]))
        return int(action), key

    # -----------------------------------------------------------
    # Data collection
    # -----------------------------------------------------------

    episode = 0
    observation, _ = env.reset(seed=SEED + episode)
    # FIX: keep x_0 for plotting only — it must NOT enter `observations`, since the
    # training pairs start at (a_0, x_1, r_1, c_1).
    initial_frame = observation["image"]

    observations = []
    actions = []
    rewards = []
    continues = []

    for _ in range(NUM_COLLECT):
        action, key = policy(key, ACTION_SIZE)
        # FIX: append action BEFORE the step and observation.
        # observations.append(observation["image"])   # OLD: (x_t, a_t, r_t, c_t)
        actions.append(action)

        observation, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        observations.append(
            observation["image"]
        )  # NEW: (H, W, C) uint8 — (a_t, x_{t+1}, r_{t+1}, c_{t+1})
        rewards.append(float(reward))
        continues.append(0.0 if done else 1.0)

        if done:
            episode += 1
            observation, _ = env.reset(seed=SEED + episode)

    images = jnp.array(observations)  # (T, H, W, C)
    actions = jnp.array(actions)
    actions = jax.nn.one_hot(actions, ACTION_SIZE)  # (T, action_size)

    batch = {
        "images": images,
        "actions": actions,
        "rewards": jnp.array(rewards, dtype=jnp.float32),
        "continues": jnp.array(continues, dtype=jnp.float32),
    }

    # FIX: gate — fraction of episodes reaching the goal under the exploration policy.
    logger.info(f"Goal events: {int(sum(r > 0 for r in rewards))} / {episode} episodes")
    pos_idx = jnp.nonzero(jnp.array(batch["rewards"]) > 0)[0]  # FIX: goal-event indices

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
    # for step in range(CHUNK_LEN):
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

    # first_chunk    = {k: v[:CHUNK_LEN] for k, v in batch.items()}
    # total_loss, log = world_model_loss(world_model, first_chunk)
    # print(f"\nInitial losses (first chunk):")
    # for name, val in log.items():
    #     print(f"  {name:>16}: {float(val):.4f}")

    # -----------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------

    # FIX: chain adam with gradient clipping at 1000 (V2) / 100 (V3)
    # Clipping prevent KL spikes from corrupting encoder/decoder weights during unstable chunks.
    # optimizer = nnx.Optimizer(world_model, optax.chain(optax.clip_by_global_norm(100.0), optax.adam(1e-4)), wrt=nnx.Param)

    # FIX: cosine decay schedule — lr starts at 1e-4 and decays to 1e-5 over
    # NUM_TRAIN. Prevents divergence in late training on a fixed buffer.
    schedule = optax.cosine_decay_schedule(
        init_value=1e-4,
        decay_steps=NUM_TRAIN,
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

    for i in range(NUM_TRAIN):
        # FIX: sample batch_size independent chunks instead of a single chunk,
        # so each gradient step averages over B trajectories (was B=1).
        key, subkey = jax.random.split(key)
        t0_keys = jax.random.split(subkey, BATCH_SIZE)
        t0s = [int(jax.random.randint(k, (), 0, T - CHUNK_LEN)) for k in t0_keys]
        chunk = {
            k: jnp.stack(
                [v[t0 : t0 + CHUNK_LEN] for t0 in t0s], axis=0
            )  # FIX: (B, chunk_len, ...)
            for k, v in batch.items()
        }

        loss, log = train_step(world_model, optimizer, chunk)

        # Track best model state by saving graphstate when loss improves
        if float(loss) < best_loss:
            best_loss = float(loss)
            best_step = i
            _, best_state = nnx.split(world_model)

        if i % LOG_EVERY == 0:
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

    save_model(world_model, config, cell_type=CELL_TYPE, tag="last")
    save_logs(log_history, cell_type=CELL_TYPE, tag="last")

    # FIX: gate — reward head must recover goal rewards (true range 0.1–1.0) on a posterior pass.
    t0 = int(np.clip(pos_idx[0] - CHUNK_LEN // 2, 0, T - CHUNK_LEN - 1))
    state = world_model.rssm.init_state(batch_size=1)
    for step in range(t0, t0 + CHUNK_LEN):
        embed = world_model.encode(images[step][None, ...])
        state = world_model.sequence_step(state, actions[step][None, :], embed)
        if batch["rewards"][step] > 0:
            logger.info(
                f"Goal step: true={float(batch['rewards'][step]):.3f}  "
                f"pred={float(world_model.predict_reward(state).squeeze()):.3f}"
            )
        state = RSSMState(
            deter=state.deter * batch["continues"][step],
            stoch=state.stoch * batch["continues"][step],
        )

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
    images_chunk = images[:CHUNK_LEN]
    continues_chunk = batch["continues"][
        :CHUNK_LEN
    ]  # FIX: needed to reset state at episode ends
    state = world_model.rssm.init_state(batch_size=1)

    for step in range(CHUNK_LEN):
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
    # FIX: decoder output is back in [0,1]; scale to pixels instead of symexp.
    # pixel_mse    = jnp.mean((symexp(recons_chunk) - images_chunk.astype(jnp.float32)) ** 2)
    pixel_mse = jnp.mean((recons_chunk * 255.0 - images_chunk.astype(jnp.float32)) ** 2)
    logger.info(f"Pixel MSE after training: {float(pixel_mse):.6f}")

    plot_learning_losses(LOG_EVERY, log_history)
    plot_conv_features(images, world_model)
    plot_original_vs_reconstruction(images_chunk, recons_chunk)
    # plot_reconstruction_sequence(images_chunk, recons_chunk)
    # plot_reconstruction_gif(images[:CHUNK_LEN], recons_chunk)
    # FIX: show x_0 as the first column / frame.
    plot_reconstruction_sequence(
        images_chunk, recons_chunk, initial_frame=initial_frame
    )
    plot_reconstruction_gif(
        images[:CHUNK_LEN], recons_chunk, initial_frame=initial_frame
    )

    # -----------------------------------------------------------
    # Save best checkpoint
    # -----------------------------------------------------------

    save_model(world_model, config, cell_type=CELL_TYPE, tag="best")
    save_logs(log_history, cell_type=CELL_TYPE, tag="best")

    env.close()
    logger.info("\nDone.")
