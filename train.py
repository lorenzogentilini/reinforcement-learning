#!/usr/bin/env python3

import signal as sg
sg.signal(sg.SIGINT, sg.SIG_DFL)

import os
import sys
sys.path.append ( \
                    os.path.split   ( \
                                        os.path.dirname(sys.path[0])
                                    )[0]
                )

import torch
import gymnasium         as gym
import numpy             as np
import matplotlib.pyplot as plt
from   sac               import SAC

EPISODES = 100000

if __name__ == "__main__":
    # Initialize Environment
    # environment = gym.make("Humanoid-v5", render_mode="human")
    environment = gym.make("InvertedDoublePendulum-v5", render_mode="human")
    # environment = gym.make("InvertedPendulum-v5", render_mode="human")
    
    # Print Infos
    print("Observation Space Size:",   environment.observation_space.shape)
    print("Action Space Size:",        environment.action_space.shape     )
    print("Action Space Upper Bound:", environment.action_space.high      )
    print("Action Space Lower Bound:", environment.action_space.low       )

    # Initialize RL Agent
    agent = SAC (
                    observation_channels_ = environment.observation_space.shape[0],
                    action_channels_      = environment.action_space.shape[0]
                )

    # Check for Device
    if torch.cuda.is_available():
        agent.to(torch.device('cuda'))

    # Initialize Data for Log
    figure   = plt.figure()
    episodes = []
    rewards  = []
    
    # Start Training
    for episode in range(EPISODES):
        previous_observation, _ = environment.reset()
        action_lower_bound      = environment.action_space.low
        action_uppuer_bound     = environment.action_space.high
        episode_reward          = 0
        terminal_value          = 0

        while not terminal_value:
            # Sample Action From Agent
            action = agent.action(previous_observation)

            # Scale Action in Between Bounds
            scaled_action = action_lower_bound + 0.5*(1.0 + action)*(action_uppuer_bound - action_lower_bound)
            scaled_action = np.clip(scaled_action, action_lower_bound, action_uppuer_bound)

            # Apply Action to the Environment
            observation, reward, terminal, truncation, _ = environment.step(scaled_action)

            # Elaborate Observation
            terminal_value  = terminal or truncation
            episode_reward += reward

            agent.store ( \
                            previous_observation,
                            observation,
                            action,
                            reward,
                            terminal_value
                        )
            
            # Perform a Training Iteration
            agent.train()

            # Perform a Rendering Step
            environment.render()

            # Refresh Previous Observation
            previous_observation = observation

        # Save Episode Infos
        episodes.append(episode)
        rewards .append(episode_reward)

        # Log Episode Infos
        print("Episode Reward:", episode_reward)

        plt.clf
        plt.title("Episode Total Reward")
        plt.plot (episodes, rewards, color="seagreen")
        plt.draw ()
        plt.pause(1e-6)
