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

import gymnasium as gym
import time
import torch
import numpy as np
from math import prod
from sac         import SAC

EPISODES = 100000

if __name__ == "__main__":
    # env = gym.make("Humanoid-v5", render_mode="human")
    env = gym.make("InvertedPendulum-v5", render_mode="human")
    # env = gym.make("InvertedDoublePendulum-v5", render_mode="human")
    
    print(env.observation_space.shape)
    print(env.action_space.shape)
    print(env.action_space.high)
    print(env.action_space.low)

    agent = SAC     (
                        observation_channels_ = env.observation_space.shape[0],
                        action_channels_      = env.action_space.shape[0],
                        action_bounds_     = torch.Tensor(env.action_space.high)
                    )

    device = torch.device('cpu')
    if torch.cuda.is_available():
        device = torch.device('cuda')

    agent.to(device)
    
    for episode in range(EPISODES):
        previous_observation, _ = env.reset()
        terminal   = 0

        while not terminal:
            action = agent.action(previous_observation.flatten())

            lb = env.action_space.low
            ub = env.action_space.high

            scaled_action = lb + (action + 1.) * 0.5 * (ub - lb)
            scaled_action = np.clip(scaled_action, lb, ub)

            print(action, scaled_action)

            observation, reward, terminal, truncation, _ = env.step(scaled_action)

            terminal = terminal or truncation

            env.render()

            data =  {
                        "observation"     : previous_observation,
                        "next_observation": observation,
                        "action"          : action,
                        "terminal"        : terminal,
                        "reward"          : reward
                    }
            
            previous_observation = observation
            
            agent.store(data)
            agent.train()
