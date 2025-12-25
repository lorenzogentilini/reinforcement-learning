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

import gymnasium as gym
import numpy     as np

from math import prod
from sac  import SAC

EPISODES = 100000

if __name__ == "__main__":
    # env = gym.make_vec("InvertedDoublePendulum-v5", 5, vectorization_mode="sync", render_mode="human")
    # env = gym.make_vec("Humanoid-v5", 10, render_mode="human")

    env_type = "InvertedPendulum-v5"
    # env_type = "InvertedDoublePendulum-v5"
    env_num  = 100

    envs =  [ \
                lambda: gym.make(env_type)
                for ii in range(env_num)
            ]
    
    envs.append(lambda: gym.make(env_type, render_mode="human"))

    env = gym.vector.SyncVectorEnv \
                        ( \
                            envs
                        )

    print("Observation Space Size",     env.observation_space.shape)
    print("Action Space Size:",         env.action_space.shape     )
    print("Action Space Low Bounds: ",  env.action_space.low       )
    print("Action Space High Bounds: ", env.action_space.high      )

    agent = SAC (
                    observation_channels_ = env.observation_space.shape[1],
                    action_channels_      = env.action_space.shape[1],
                    action_bounds_     = torch.Tensor(env.action_space.high)
                )
    
    device = torch.device('cpu')
    if torch.cuda.is_available():
        device = torch.device('cuda')

    agent.to(device)

    previous_observation, _ = env.reset()
    
    for episode in range(EPISODES):
        actions = []
        
        for ii in range(previous_observation.shape[0]):
            action = agent.action(previous_observation[ii].flatten())

            lb = env.action_space.low[0]
            ub = env.action_space.high[0]

            scaled_action = lb + (action + 1.) * 0.5 * (ub - lb)
            scaled_action = np.clip(scaled_action, lb, ub)

            actions.append(scaled_action)

        observation, reward, terminal, truncation, _ = env.step(actions)

        for ii in range(observation.shape[0]):
            data =  {
                        "observation"     : previous_observation[ii],
                        "next_observation": observation[ii],
                        "action"          : actions[ii],
                        "terminal"        : terminal[ii] or truncation[ii],
                        "reward"          : reward[ii]
                    }
            
            agent.store(data)
        
        previous_observation = observation
        
        agent.train()
