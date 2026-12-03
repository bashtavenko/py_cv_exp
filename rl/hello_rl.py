"""
Learning to optimize rewards
Based on
https://github.com/ageron/handson-mlp/blob/main/19_reinforcement_learning.ipynb
https://gymnasium.farama.org/introduction/basic_usage/

Agent, observation, action, environment, rewards.

Objective is to maximize the expected rewards over time.
Trial and error to maximize "pleasure" and minimize "pain".

Agent: program controlling PacMan
Environment: Simulation of PacMan game
Observation: screenshots
Reward: game points

Policy search
Policy - any algorithm (nn, stochastic, genetic or others)
Search, parameters, policy space, policy gradients (PG)

https://gymnasium.farama.org/
https://pybullet.org/
https://mujoco.org/


"""

from absl import app, logging

import gymnasium as gym


def main(_):
    # 2D simulation in which cart moves lef and right to balance the pole of it
    env = gym.make("CartPole-v1", render_mode="human")

    # Environments
    envs = gym.envs.registry
    logging.info(sorted(envs.keys())[:5] + ["..."])
    logging.info(envs["CartPole-v1"])
    # gym.pprint_registry()

    # reset() returns the first observation or episode
    obs, info = env.reset(seed=42)

    # observation: what the agent can "see" - cart position, velocity,
    # pole angle, etc.
    # info: extra debugging information (usually not needed for basic learning)
    # array([ 0.02727336,  0.18847767,  0.03625453, -0.26141977], dtype=float32)

    def basic_policy(obs):
        angle = obs[2]
        return 0 if angle < 0 else 1

    totals = []
    for episode in range(10):
        total_rewards = 0
        obs, info = env.reset(seed=episode)
        while True:
            action = basic_policy(obs)
            obs, reward, done, truncated, info = env.step(action)
            logging.info(
                f"Episode: {episode} Observation: {obs} Reward: {reward}")

            total_rewards += reward
            if done or truncated:
                break

        totals.append(total_rewards)

    logging.info(
        f"Finished with {len(totals)} {totals}")
    env.close()


if __name__ == "__main__":
    app.run(main)
