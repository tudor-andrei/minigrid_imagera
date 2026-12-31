import gymnasium as gym
import jax.numpy as jnp
import numpy as np
from flax import nnx
from minigrid.wrappers import RGBImgPartialObsWrapper

from sac.agent import SACAgent
from sac.logs import setup_logging
from sac.utils import (
    plot_learning_curves,
    plot_multi_seed_curves,
    save_logs,
    save_model,
)
from wm.nets import RSSMState, WorldModel
from wm.utils import load_config, load_model, warm_start

logger = setup_logging()

CELL_TYPE = "gru"
SEEDS = (26, 27, 28, 29, 30)
HORIZON = 10
NUM_IMAGINE = 200_000
BATCH_SIZE = 256
HIDDEN_SIZE = 256
LR = 3e-4
GAMMA = 0.99
TAU = 0.005
LOG_EVERY = 1_000
EVALUATE_EVERY = 2_000
EVAL_WINDOW = 10
EVAL_EPISODES = 10
EXPLORE_PROBS = np.array([0.2, 0.2, 0.6])
EXPLORE_MIX = 0.5
REWARD_SCALE = 10.0


def _sample_start_state(
    start_states: list[np.ndarray],
    goal_states: list[np.ndarray],
    deter_size: int,
) -> RSSMState:
    source = (
        goal_states
        if (len(goal_states) > 0 and np.random.rand() < 0.5)
        else start_states
    )
    init_vec = source[np.random.randint(len(source))]
    return RSSMState(
        deter=jnp.array(init_vec[None, :deter_size]),
        stoch=jnp.array(init_vec[None, deter_size:]),
    )


def run_evaluation_rollout(
    world_model: WorldModel,
    agent: SACAgent,
    env,
    action_size: int,
    seed: int,
    rngs: nnx.Rngs,
    greedy: bool = True,
    state_buffer: list[np.ndarray] | None = None,
    explore_probs: np.ndarray | None = None,
) -> tuple[float, int]:
    env.reset(seed=seed)
    state, _ = warm_start(world_model, env, rngs, action_size)
    ep_return, steps, done = 0.0, 0, False

    while not done:
        latent_state = jnp.concatenate([state.deter, state.stoch], axis=-1).squeeze(0)
        if state_buffer is not None:
            state_buffer.append(np.array(latent_state))

        if explore_probs is not None:
            action = int(np.random.choice(action_size, p=explore_probs))
        else:
            action = (
                agent.choose_action(latent_state)
                if greedy
                else agent.sample_action(latent_state, rngs())
            )

        observation, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        ep_return += float(reward)
        steps += 1

        e = world_model.encode(jnp.array(observation["image"])[None, ...])
        action_one_hot = nnx.one_hot(jnp.array([action]), action_size)
        state = world_model.sequence_step(state, action_one_hot, embed=e, rngs=rngs)

    return ep_return, steps


if __name__ == "__main__":
    for seed in SEEDS:
        logger.info(f"\n=== Training SAC — seed {seed} ===")

        env = gym.make("MiniGrid-SimpleCrossingS9N1-v0", render_mode="rgb_array")
        env = RGBImgPartialObsWrapper(env)
        eval_env = gym.make("MiniGrid-SimpleCrossingS9N1-v0", render_mode="rgb_array")
        eval_env = RGBImgPartialObsWrapper(eval_env)

        np.random.seed(seed)
        rngs = nnx.Rngs(seed)
        env.reset(seed=seed)

        wm_config = load_config(cell_type=CELL_TYPE, tag="best")
        logger.info(f"Loaded world model config: {wm_config}")

        world_model = WorldModel(**wm_config, rngs=rngs)
        world_model = load_model(world_model, cell_type=CELL_TYPE, tag="best")
        logger.info("World model restored.")

        deter_size = wm_config["deter_size"]
        state_size = deter_size + wm_config["latent_dim"] * wm_config["categ_num"]
        action_size = wm_config["action_size"]

        sac_config = {
            "state_size": state_size,
            "action_size": action_size,
            "hidden_size": HIDDEN_SIZE,
            "lr": LR,
            "gamma": GAMMA,
            "tau": TAU,
        }

        agent = SACAgent(**sac_config, rngs=rngs)
        logger.info(
            f"SAC agent initialised. State size: {state_size}, Actions: {action_size}"
        )

        start_states, goal_states = [], []
        for episode in range(60):
            ep_return, _ = run_evaluation_rollout(
                world_model,
                agent,
                env,
                action_size,
                seed + 10_000 + episode,
                rngs,
                greedy=False,
                state_buffer=start_states,
                explore_probs=EXPLORE_PROBS,
            )
            if ep_return > 0:
                goal_states.extend(start_states[-HORIZON:])

        logger.info(
            f"Start states: {len(start_states)}  Goal states: {len(goal_states)}"
        )
        state = _sample_start_state(start_states, goal_states, deter_size)
        logger.info("RSSM seeded. Beginning imagination-based SAC training.")

        imag_returns = []
        log_history = []
        eval_returns = []
        eval_avg_returns = []
        best_eval_return = -np.inf
        best_step = 0
        eval_avg_return = 0.0
        imag_return = 0.0
        imag_steps = 0

        for step in range(NUM_IMAGINE):
            latent_state = jnp.concatenate([state.deter, state.stoch], axis=-1).squeeze(
                0
            )

            action = (
                int(np.random.choice(action_size, p=EXPLORE_PROBS))
                if np.random.rand() < EXPLORE_MIX
                else agent.sample_action(latent_state, rngs())
            )
            action_one_hot = nnx.one_hot(jnp.array([action]), action_size)

            next_state = world_model.sequence_step(
                state, action_one_hot, embed=None, rngs=rngs
            )

            r_hat = float(world_model.predict_reward(next_state).squeeze())
            c_hat = float(
                jnp.sigmoid(world_model.predict_continue(next_state)).squeeze()
            )

            next_latent_state = jnp.concatenate(
                [next_state.deter, next_state.stoch], axis=-1
            ).squeeze(0)

            agent.store_transition(
                np.array(latent_state),
                action,
                r_hat * REWARD_SCALE,
                np.array(next_latent_state),
                c_hat,
            )

            if step == 5_000:
                goal_share = float(
                    np.mean(agent.buffer.rewards[: agent.buffer.size] > 0.1)
                )
                logger.info(f"Imagined goal-reward share: {goal_share:.4f}")

            imag_return += r_hat
            imag_steps += 1

            if c_hat < 0.5 or imag_steps >= HORIZON:
                state = _sample_start_state(start_states, goal_states, deter_size)
                imag_returns.append(imag_return)
                imag_return = 0.0
                imag_steps = 0
            else:
                state = next_state

            log = agent.learn(BATCH_SIZE, rngs)
            if log is not None:
                log_history.append(log)

            if step % EVALUATE_EVERY == 0:
                eval_results = [
                    run_evaluation_rollout(
                        world_model,
                        agent,
                        eval_env,
                        action_size,
                        seed + 1_000_000 + episode,
                        rngs,
                    )
                    for episode in range(EVAL_EPISODES)
                ]
                eval_return = float(np.mean([res[0] for res in eval_results]))
                eval_steps = int(np.mean([res[1] for res in eval_results]))
                eval_returns.append(eval_return)

                window = min(EVAL_WINDOW, len(eval_returns))
                eval_avg_return = float(np.mean(eval_returns[-window:]))
                eval_avg_returns.append(eval_avg_return)

                logger.info(
                    f"  [eval] step {step:06d}  eval_return={eval_return:.4f}  "
                    f"steps={eval_steps}  eval_avg={eval_avg_return:.4f}  "
                    f"best={best_eval_return:.4f}"
                )

                if eval_avg_return > best_eval_return:
                    best_step = step
                    best_eval_return = eval_avg_return
                    save_model(
                        agent, sac_config, cell_type=CELL_TYPE, seed=seed, tag="best"
                    )

            if step % LOG_EVERY == 0 and log is not None:
                forward_prob = float(
                    jnp.softmax(
                        agent.actor(jnp.array(np.stack(start_states[::50]))), axis=-1
                    )[:, 2].mean()
                )
                logger.info(
                    f"Step {step:06d}  "
                    f"actor={log['actor']:.4f}  "
                    f"critic_1={log['critic_1']:.4f}  "
                    f"critic_2={log['critic_2']:.4f}  "
                    f"temp={log['temp']:.4f}  "
                    f"entropy={log['entropy']:.3f}  "
                    f"eval_avg={eval_avg_return:.4f}  "
                    f"imag_return={np.mean(imag_returns[-100:]):.4f}  "
                    f"forward_prob={forward_prob:.3f}  "
                    f"best={best_eval_return:.4f}@{best_step}"
                )

        plot_learning_curves(
            log_history,
            imag_returns,
            eval_returns,
            eval_avg_returns,
            EVALUATE_EVERY,
            path=f"minigrid_imagera/logs/figures/learning_curves_seed_{seed}.png",
        )

        save_model(agent, sac_config, cell_type=CELL_TYPE, seed=seed, tag="last")
        save_logs(
            log_history,
            imag_returns,
            eval_returns,
            eval_avg_returns,
            cell_type=CELL_TYPE,
            seed=seed,
            tag="last",
        )

        env.close()
        eval_env.close()
        logger.info(f"Seed {seed} done. Best eval avg return: {best_eval_return:.4f}")

    plot_multi_seed_curves(
        seeds=SEEDS, evaluate_every=EVALUATE_EVERY, cell_type=CELL_TYPE
    )
