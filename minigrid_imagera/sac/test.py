import gymnasium as gym
import jax.numpy as jnp
import numpy as np
from flax import nnx
from minigrid.wrappers import RGBImgPartialObsWrapper

from sac.agent import SACAgent
from sac.logs import setup_logging
from sac.utils import (
    load_config,
    load_model,
    plot_evaluation_curves,
    plot_policy_sequence,
)
from wm.nets import WorldModel
from wm.utils import (
    load_config as load_wm_config,
    load_model as load_wm_model,
    warm_start as warm_wm_start,
)

logger = setup_logging()

CELL_TYPE = "gru"
SEED = 26
CHECKPOINT = "best"
NUM_EPISODES = 200
IMAGINATION_HORIZON = 10
GREEDY = True


def _min_q_values(agent: SACAgent, latent_state: jnp.ndarray) -> np.ndarray:
    state_batch = latent_state[None, ...]
    q_min = jnp.minimum(agent.critic_1(state_batch), agent.critic_2(state_batch))
    return np.array(q_min[0])


def run_episode(
    env,
    world_model: WorldModel,
    agent: SACAgent,
    action_size: int,
    seed: int,
    rngs: nnx.Rngs,
    greedy: bool = True,
    record_first: bool = False,
) -> tuple[float, int, list, list, list, list]:
    """Closed-loop evaluation grounded on real observations via the posterior."""
    env.reset(seed=seed)
    state, frame = warm_wm_start(world_model, env, rngs, action_size)
    observation = {"image": frame}

    ep_return, steps, done = 0.0, 0, False
    frame_log, action_log, reward_log, q_log = [], [], [], []

    while not done:
        latent_state = jnp.concatenate([state.deter, state.stoch], axis=-1).squeeze(0)

        action = (
            agent.choose_action(latent_state)
            if greedy
            else agent.sample_action(latent_state, rngs())
        )
        action_one_hot = nnx.one_hot(jnp.array([action]), action_size)

        if record_first:
            frame_log.append(np.array(observation["image"]))
            q_log.append(_min_q_values(agent, latent_state))

        observation, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        e = world_model.encode(jnp.array(observation["image"])[None, ...])
        state = world_model.sequence_step(state, action_one_hot, embed=e, rngs=rngs)

        ep_return += float(reward)
        steps += 1
        action_log.append(action)
        reward_log.append(float(reward))

    if record_first:
        frame_log.append(np.array(observation["image"]))

    return ep_return, steps, frame_log, action_log, reward_log, q_log


def run_imagination_episode(
    env,
    world_model: WorldModel,
    agent: SACAgent,
    seed_image: np.ndarray,
    action_size: int,
    horizon: int,
    rngs: nnx.Rngs,
    greedy: bool = True,
) -> tuple[float, list, list, list, list]:
    """Open-loop imagination evaluation using only the world model prior."""
    state, _ = warm_wm_start(world_model, env, rngs, action_size)

    imagined_frames = [np.array(seed_image)]
    imag_return = 0.0
    action_log, reward_log, q_log = [], [], []

    for _ in range(horizon):
        latent_state = jnp.concatenate([state.deter, state.stoch], axis=-1).squeeze(0)

        action = (
            agent.choose_action(latent_state)
            if greedy
            else agent.sample_action(latent_state, rngs())
        )
        action_one_hot = nnx.one_hot(jnp.array([action]), action_size)
        q_log.append(_min_q_values(agent, latent_state))

        state = world_model.sequence_step(state, action_one_hot, embed=None, rngs=rngs)

        x_hat = world_model.decode(state)
        r_hat = float(world_model.predict_reward(state).squeeze())
        c_hat = float(jnp.sigmoid(world_model.predict_continue(state)).squeeze())

        imagined_frames.append(
            np.array(jnp.clip(x_hat[0] * 255, 0, 255).astype(jnp.uint8))
        )
        action_log.append(action)
        reward_log.append(r_hat)
        imag_return += r_hat

        if c_hat < 0.5:
            break

    return imag_return, imagined_frames, action_log, reward_log, q_log


if __name__ == "__main__":
    env = gym.make("MiniGrid-SimpleCrossingS9N1-v0", render_mode="rgb_array")
    env = RGBImgPartialObsWrapper(env)

    np.random.seed(SEED)
    rngs = nnx.Rngs(SEED)

    wm_config = load_wm_config(cell_type=CELL_TYPE, tag=CHECKPOINT)
    logger.info(f"Loaded world model config: {wm_config}")

    world_model = WorldModel(**wm_config, rngs=rngs)
    world_model = load_wm_model(world_model, cell_type=CELL_TYPE, tag=CHECKPOINT)
    logger.info("World model restored.")

    state_size = (
        wm_config["deter_size"] + wm_config["latent_dim"] * wm_config["categ_num"]
    )
    action_size = wm_config["action_size"]

    sac_config = load_config(cell_type=CELL_TYPE, seed=SEED, tag=CHECKPOINT)
    agent = SACAgent(
        state_size=state_size,
        action_size=action_size,
        hidden_size=sac_config["hidden_size"],
        lr=sac_config["lr"],
        gamma=sac_config["gamma"],
        tau=sac_config["tau"],
        rngs=rngs,
    )
    agent = load_model(agent, cell_type=CELL_TYPE, seed=SEED, tag=CHECKPOINT)
    logger.info(f"SAC agent restored [{CHECKPOINT}]. Beginning evaluation.")

    eval_returns, eval_lengths = [], []
    first_frame_log, first_action_log, first_reward_log, first_q_log = [], [], [], []

    for episode in range(NUM_EPISODES):
        ep_seed = SEED + 2_000_000 + episode
        ep_return, steps, frame_log, action_log, reward_log, q_log = run_episode(
            env,
            world_model,
            agent,
            action_size,
            seed=ep_seed,
            rngs=rngs,
            greedy=GREEDY,
            record_first=(episode == 0),
        )
        eval_returns.append(ep_return)
        eval_lengths.append(steps)

        if episode == 0:
            first_frame_log = frame_log
            first_action_log = action_log
            first_reward_log = reward_log
            first_q_log = q_log

        logger.info(
            f"Episode {episode + 1:03d}  return={ep_return:.4f}  "
            f"steps={steps:03d}  actions={action_log}"
        )

    returns_arr = np.asarray(eval_returns)
    lengths_arr = np.asarray(eval_lengths)
    logger.info(
        f"\nPosterior evaluation over {NUM_EPISODES} episodes:\n"
        f"  Return — mean={returns_arr.mean():.4f}  std={returns_arr.std():.4f}  "
        f"min={returns_arr.min():.4f}  max={returns_arr.max():.4f}\n"
        f"  Length — mean={lengths_arr.mean():.1f}  std={lengths_arr.std():.1f}  "
        f"min={lengths_arr.min()}  max={lengths_arr.max()}"
    )

    imag_returns, imag_lengths = [], []
    first_imag_frames, first_imag_actions, first_imag_rewards, first_imag_q_log = (
        [],
        [],
        [],
        [],
    )

    for episode in range(NUM_EPISODES):
        ep_seed = SEED + 2_000_000 + episode
        observation, _ = env.reset(seed=ep_seed)

        imag_return, imag_frames, imag_actions, imag_rewards, imag_q_log = (
            run_imagination_episode(
                env,
                world_model,
                agent,
                seed_image=observation["image"],
                action_size=action_size,
                horizon=IMAGINATION_HORIZON,
                rngs=rngs,
                greedy=GREEDY,
            )
        )
        imag_returns.append(imag_return)
        imag_lengths.append(len(imag_actions))

        if episode == 0:
            first_imag_frames = imag_frames
            first_imag_actions = imag_actions
            first_imag_rewards = imag_rewards
            first_imag_q_log = imag_q_log

        logger.info(
            f"Imagination episode {episode + 1:03d}  return={imag_return:.4f}  "
            f"steps={len(imag_actions):03d}  actions={imag_actions}"
        )

    imag_returns_arr = np.asarray(imag_returns)
    imag_lengths_arr = np.asarray(imag_lengths)
    logger.info(
        f"\nImagination evaluation over {NUM_EPISODES} episodes:\n"
        f"  Return — mean={imag_returns_arr.mean():.4f}  std={imag_returns_arr.std():.4f}  "
        f"min={imag_returns_arr.min():.4f}  max={imag_returns_arr.max():.4f}\n"
        f"  Length — mean={imag_lengths_arr.mean():.1f}  std={imag_lengths_arr.std():.1f}  "
        f"min={imag_lengths_arr.min()}  max={imag_lengths_arr.max()}"
    )

    plot_policy_sequence(
        first_frame_log, first_action_log, first_reward_log, first_q_log
    )
    plot_policy_sequence(
        first_imag_frames,
        first_imag_actions,
        first_imag_rewards,
        first_imag_q_log,
        path="minigrid_imagera/logs/figures/imagined_policy_sequence.png",
    )

    plot_evaluation_curves(returns_arr, lengths_arr)
    plot_evaluation_curves(
        imag_returns_arr,
        imag_lengths_arr,
        path="minigrid_imagera/logs/figures/imagined_evaluation_curves.png",
    )

    env.close()
    logger.info("Done.")
