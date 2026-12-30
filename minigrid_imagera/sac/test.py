"""
sac/test.py — Load a trained SAC actor and evaluate it in the real environment.

Evaluation protocol: the RSSM is updated at every step via the posterior
(encoder + GRU) so the latent state tracks real observations. This is the
closed-loop counterpart to sac/main.py's open-loop imagination rollout and
gives an honest measure of policy quality independent of world model error.
Real environment frames (not decoded imaginations) are used in the policy
rollout plot so world model reconstruction quality does not confound the
visual diagnosis of policy behavior.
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
    warm_start as warm_wm_start,
    load_config as load_wm_config,
    load_model as load_wm_model,
)

from minigrid_imagera.sac.agent import SACAgent
from minigrid_imagera.sac.utils import (
    load_model,
    load_config,
    plot_evaluation_curves,
    plot_policy_sequence,
)
from minigrid_imagera.sac.logs import setup_logging

logger = setup_logging()


def run_episode(
    env,
    world_model: WorldModel,
    agent: SACAgent,
    action_size: int,
    seed: int,
    greedy: bool = True,
    record_first: bool = False,
) -> tuple[float, int, list, list, list, list]:
    """
    Run one episode with posterior-grounded latent states.

    At every step:
      1. Encode real observation → embed via CNN encoder.
      2. GRU transition on (h_{t-1}, z_{t-1}, a_{t-1}) → h_t.
      3. Posterior q(z_t | h_t, e_t) → z_t.
      4. SAC actor selects action from [h_t; z_t].

    Args:
        env          : gymnasium environment
        world_model  : trained WorldModel
        agent        : trained SACAgent
        action_size  : number of discrete actions
        seed         : episode seed
        greedy       : if True, argmax policy; if False, stochastic
        record_first : if True, record frames / q_values for plot_policy_sequence

    Returns:
        score      : undiscounted cumulative reward
        steps      : episode length
        frame_log  : list of (H, W, C) uint8 real frames  (empty if not record_first)
        action_log : list of int action indices
        reward_log : list of float rewards
        q_log      : list of (action_size,) Q-value arrays (empty if not record_first)
    """
    #     observation, _ = env.reset(seed=seed)

    #     state    = world_model.rssm.init_state(batch_size=1)
    #     rng      = jax.random.PRNGKey(seed)
    #     a0       = int(jax.random.randint(rng, (), 0, action_size))
    #     action_t = jax.nn.one_hot(jnp.array([a0]), action_size)
    # FIX: same warm-up start as training.
    env.reset(seed=seed)
    state, frame, _ = warm_wm_start(
        world_model, env, jax.random.PRNGKey(seed), action_size
    )
    observation = {"image": frame}

    score = 0.0
    steps = 0
    done = False
    frame_log = []
    action_log = []
    reward_log = []
    q_log = []

    while not done:
        #         # --- Encode real observation ---
        #         image_t = jnp.array(observation["image"])[None, ...]   # (1, H, W, C)
        #         embed = world_model.encode(image_t)

        #         # --- GRU transition: (h_{t-1}, z_{t-1}, a_{t-1}) → h_t ---
        #         h, _ = world_model.rssm.gru(
        #             state.deter,
        #             jnp.concatenate([state.stoch, action_t], axis=-1),
        #         )

        #         # --- Posterior: q(z_t | h_t, e_t) → z_t ---
        #         z, _  = world_model.posterior(h, embed)
        #         state = RSSMState(deter=h, stoch=z)

        # --- SAC action selection ---
        s_vec = jnp.concatenate([state.deter, state.stoch], axis=-1).squeeze(0)
        action_idx = (
            agent.choose_action(s_vec)
            if greedy
            else agent.sample_action(s_vec, jax.random.PRNGKey(steps + seed))
        )
        action_t = jax.nn.one_hot(jnp.array([action_idx]), action_size)

        if record_first:
            frame_log.append(np.array(observation["image"]))
            q_all = np.array(
                jnp.minimum(
                    agent.critic_1(s_vec[None, ...]),
                    agent.critic_2(s_vec[None, ...]),
                )[0]
            )
            q_log.append(q_all)

        # --- Step real environment ---
        observation, reward, terminated, truncated, _ = env.step(action_idx)
        done = terminated or truncated

        embed = world_model.encode(jnp.array(observation["image"])[None, ...])
        state = world_model.sequence_step(
            state, action_t, embed
        )  # FIX: same update as training

        score += reward
        steps += 1
        action_log.append(action_idx)
        reward_log.append(float(reward))

    # FIX: record the terminal observation reached by the last action so
    # plot_policy_sequence shows s_T (e.g. agent at the goal), not just
    # s_0 ... s_{T-1}. Without this the final transition's destination state
    # is never visualised even though its reward and action are plotted.
    if record_first:
        frame_log.append(np.array(observation["image"]))

    return score, steps, frame_log, action_log, reward_log, q_log


def run_imagination_episode(
    env,
    world_model: WorldModel,
    agent: SACAgent,
    seed_image: np.ndarray,
    action_size: int,
    horizon: int,
    greedy: bool = True,
    seed: int = 0,
) -> tuple[float, list, list, list, list]:
    """
    Run one imagination rollout — train/test-consistent evaluation.

    sac/main.py trains the SAC actor entirely on imagined transitions produced
    by world_model.sequence_step(..., embed=None), i.e. the prior p(z_t | h_t)
    with no encoder calls after the seed step. Evaluating on posterior-grounded
    states (run_episode above) introduces a train/test distribution mismatch:
    the actor has never seen posterior latents during training. This function
    evaluates the policy on imagined latents — the same regime it was trained
    on — exactly mirroring wm/test.py's imagination rollout.

    Args:
        world_model : trained WorldModel
        agent       : trained SACAgent
        seed_image  : (H, W, C) uint8 — real frame used only to seed the RSSM
        action_size : number of discrete actions
        horizon     : imagination rollout length
        greedy      : if True, argmax policy; if False, stochastic
        seed        : PRNG seed for stochastic action sampling

    Returns:
        score             : undiscounted cumulative imagined reward
        imagined_frames   : list of (H, W, C) uint8 — decoded imagined observations
        action_log        : list of int action indices
        reward_log        : list of float imagined rewards
        q_log             : list of (action_size,) Q-value arrays
    """
    # --- Seed the RSSM with one real observation (posterior step) ---
    # state    = world_model.rssm.init_state(batch_size=1)
    # image_t    = jnp.array(seed_image)[None, ...]
    # embed    = world_model.encode(image_t)
    # rng      = jax.random.PRNGKey(seed)
    # a0       = int(jax.random.randint(rng, (), 0, action_size))
    # action_t = jax.nn.one_hot(jnp.array([a0]), action_size)

    # h, _  = world_model.rssm.gru(
    #     state.deter,
    #     jnp.concatenate([state.stoch, action_t], axis=-1),
    # )
    # z, _  = world_model.posterior(h, embed)
    # state = RSSMState(deter=h, stoch=z)
    # FIX: warm-up seeding; env was reset by the caller and returns to the start pose.
    state, _, _ = warm_wm_start(world_model, env, jax.random.PRNGKey(seed), action_size)

    # seed_x_hat      = world_model.decode(state)
    # FIX: decoder output is in [0,1] (sigmoid), not symlog-space — scale
    # directly to pixel range instead of inverting symlog.
    # imagined_frames = [np.array(jnp.clip(symexp(seed_x_hat[0]), 0, 255).astype(jnp.uint8))]
    # imagined_frames = [np.array(jnp.clip(seed_x_hat[0] * 255, 0, 255).astype(jnp.uint8))]
    # FIX: first column is the real initial observation x_0, not a decoded one.
    imagined_frames = [np.array(seed_image)]

    score = 0.0
    action_log = []
    reward_log = []
    q_log = []

    for step in range(horizon):
        # --- SAC action selection from imagined latent state ---
        s_vec = jnp.concatenate([state.deter, state.stoch], axis=-1).squeeze(0)
        action_idx = (
            agent.choose_action(s_vec)
            if greedy
            else agent.sample_action(s_vec, jax.random.PRNGKey(seed + step))
        )
        action_oh = jax.nn.one_hot(jnp.array([action_idx]), action_size)

        q_all = np.array(
            jnp.minimum(
                agent.critic_1(s_vec[None, ...]),
                agent.critic_2(s_vec[None, ...]),
            )[0]
        )
        q_log.append(q_all)

        # --- Transition purely in latent space — prior, no observation ---
        state = world_model.sequence_step(state, action_oh, embed=None)

        # --- Decode imagined observation + predicted reward/continue ---
        x_hat = world_model.decode(state)
        r_hat = float(world_model.predict_reward(state).squeeze())
        c_hat = float(jax.nn.sigmoid(world_model.predict_continue(state)).squeeze())

        # FIX: decoder output is in [0,1] — scale directly to pixels.
        # imagined_frames.append(np.array(jnp.clip(symexp(x_hat[0]), 0, 255).astype(jnp.uint8)))
        imagined_frames.append(
            np.array(jnp.clip(x_hat[0] * 255, 0, 255).astype(jnp.uint8))
        )
        action_log.append(action_idx)
        reward_log.append(r_hat)
        score += r_hat

        if c_hat < 0.5:
            break

    return score, imagined_frames, action_log, reward_log, q_log


def main():
    # -----------------------------------------------------------
    # Hyperparameters
    # -----------------------------------------------------------

    CELL_TYPE = "gru"  # FIX: must match the trained checkpoint being evaluated
    SEED = 26
    CHECKPOINT = "best"  # 'best' or 'last'
    NUM_EPISODES = 200
    IMAGINATION_HORIZON = 10  # matches wm/test.py HORIZON
    GREEDY = True  # argmax policy; set False for stochastic evaluation

    # -----------------------------------------------------------
    # Environment
    # -----------------------------------------------------------

    # FIX: same environment/wrapper as sac/main.py.
    # env = gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array")
    # env = RGBImgObsWrapper(env)
    env = gym.make("MiniGrid-SimpleCrossingS9N1-v0", render_mode="rgb_array")
    env = RGBImgPartialObsWrapper(env)
    np.random.seed(SEED)
    rngs = nnx.Rngs(SEED)

    # -----------------------------------------------------------
    # Load world model
    # -----------------------------------------------------------

    wm_config = load_wm_config(cell_type=CELL_TYPE, tag=CHECKPOINT)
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
    world_model = load_wm_model(world_model, cell_type=CELL_TYPE, tag=CHECKPOINT)
    logger.info("World model restored.")

    # -----------------------------------------------------------
    # Load SAC agent
    # -----------------------------------------------------------

    STATE_SIZE = (
        wm_config["deter_size"] + wm_config["latent_dim"] * wm_config["categ_num"]
    )
    ACTION_SIZE = wm_config["action_size"]

    sac_config = load_config(
        cell_type=CELL_TYPE,
        seed=SEED,
        tag=CHECKPOINT,
    )

    # Initialize SAC agent with loaded config
    agent = SACAgent(
        state_size=STATE_SIZE,
        action_size=ACTION_SIZE,
        hidden_size=sac_config["hidden_size"],
        lr=sac_config["lr"],
        gamma=sac_config["gamma"],
        tau=sac_config["tau"],
        rngs=rngs,
    )
    agent = load_model(agent, cell_type=CELL_TYPE, seed=SEED, tag=CHECKPOINT)
    logger.info(f"SAC agent restored [{CHECKPOINT}]. Beginning evaluation.")

    # -----------------------------------------------------------
    # Posterior-grounded evaluation loop — real environment
    # -----------------------------------------------------------

    scores = []
    lengths = []

    # Logs for the first episode only — used for plot_policy_sequence
    first_frame_log = []
    first_action_log = []
    first_reward_log = []
    first_q_log = []

    for episode in range(NUM_EPISODES):
        # ep_seed = SEED + episode
        ep_seed = SEED + 2_000_000 + episode  # FIX
        record = episode == 0  # record frames and Q-values for the first episode only

        score, steps, frame_log, action_log, reward_log, q_log = run_episode(
            env,
            world_model,
            agent,
            ACTION_SIZE,
            seed=ep_seed,
            greedy=GREEDY,
            record_first=record,
        )
        scores.append(score)
        lengths.append(steps)

        # Preserve first-episode diagnostic logs before they are overwritten
        if episode == 0:
            first_frame_log = frame_log
            first_action_log = action_log
            first_reward_log = reward_log
            first_q_log = q_log

        logger.info(
            f"Episode {episode + 1:03d}  score={score:.4f}  "
            f"steps={steps:03d}  actions={action_log}"
        )

    scores = np.array(scores)
    lengths = np.array(lengths)

    logger.info(
        f"\nPosterior evaluation over {NUM_EPISODES} episodes:\n"
        f"  Score  — mean={scores.mean():.4f}  std={scores.std():.4f}  "
        f"min={scores.min():.4f}  max={scores.max():.4f}\n"
        f"  Length — mean={lengths.mean():.1f}  std={lengths.std():.1f}  "
        f"min={lengths.min()}  max={lengths.max()}"
    )

    # -----------------------------------------------------------
    # Imagination-rollout evaluation loop — train/test-consistent
    # -----------------------------------------------------------

    imag_scores = []
    imag_lengths = []

    # Logs for the first imagination episode only
    first_imag_frames = []
    first_imag_actions = []
    first_imag_rewards = []
    first_imag_q_log = []

    for episode in range(NUM_EPISODES):
        # observation, _ = env.reset(seed=SEED + episode)
        observation, _ = env.reset(seed=SEED + 2_000_000 + episode)  # FIX
        # ...and its call argument: seed=SEED + 2_000_000 + episode

        imag_score, imag_frames, imag_actions, imag_rewards, imag_q_log = (
            run_imagination_episode(
                env,
                world_model,
                agent,
                seed_image=observation["image"],
                action_size=ACTION_SIZE,
                horizon=IMAGINATION_HORIZON,
                greedy=GREEDY,
                seed=SEED + 2_000_000 + episode,
            )
        )
        imag_scores.append(imag_score)
        imag_lengths.append(len(imag_actions))

        # Preserve first-episode diagnostic logs before they are overwritten
        if episode == 0:
            first_imag_frames = imag_frames
            first_imag_actions = imag_actions
            first_imag_rewards = imag_rewards
            first_imag_q_log = imag_q_log

        logger.info(
            f"Imagination episode {episode + 1:03d}  score={imag_score:.4f}  "
            f"steps={len(imag_actions):03d}  actions={imag_actions}"
        )

    imag_scores = np.array(imag_scores)
    imag_lengths = np.array(imag_lengths)

    logger.info(
        f"\nImagination evaluation over {NUM_EPISODES} episodes:\n"
        f"  Score  — mean={imag_scores.mean():.4f}  std={imag_scores.std():.4f}  "
        f"min={imag_scores.min():.4f}  max={imag_scores.max():.4f}\n"
        f"  Length — mean={imag_lengths.mean():.1f}  std={imag_lengths.std():.1f}  "
        f"min={imag_lengths.min()}  max={imag_lengths.max()}"
    )

    # -----------------------------------------------------------
    # Policy rollout plots — first episode of each protocol
    # -----------------------------------------------------------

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

    # -----------------------------------------------------------
    # Evaluation curves — both protocols
    # -----------------------------------------------------------

    plot_evaluation_curves(scores, lengths)
    plot_evaluation_curves(
        imag_scores,
        imag_lengths,
        path="minigrid_imagera/logs/figures/imagined_evaluation_curves.png",
    )

    env.close()
    logger.info("Done.")


if __name__ == "__main__":
    main()
