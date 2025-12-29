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

import os
import torch
import gymnasium         as gym
import numpy             as np
import matplotlib.pyplot as plt
from   sac               import SAC
from   ppo               import PPO

if __name__ == "__main__":
    # Train Parameters
    total_episodes     = 1000000
    environment_name   = "InvertedPendulum" # "InvertedPendulum" "InvertedDoublePendulum" "HalfCheetah" "Walker2d" "Humanoid"
    environment_number = 10
    save_frequency     = 10

    # Initialize Environment
    environment = gym.vector.SyncVectorEnv \
                            ( \
                                [ \
                                    (lambda: gym.make(environment_name + "-v5"))
                                    if ii < environment_number-1 else
                                    (lambda: gym.make(environment_name + "-v5", render_mode="human"))
                                    for ii in range(environment_number)
                                ]
                            )
    
    # Print Infos
    print("Environment Name:",         environment.envs[0].spec.id                )
    print("Environment Number:",       len(environment.envs)                      )
    print("Observation Space Size:",   environment.envs[0].observation_space.shape)
    print("Action Space Size:",        environment.envs[0].action_space.shape     )
    print("Action Space Upper Bound:", environment.envs[0].action_space.high      )
    print("Action Space Lower Bound:", environment.envs[0].action_space.low       )

    # Initialize RL Agent
    # agent = SAC (
    agent = PPO (
                    observation_channels_ = environment.envs[0].observation_space.shape[0],
                    action_channels_      = environment.envs[0].action_space.shape[0],
                    realization_number_   = environment_number
                )
    
    # Load Petrained Weights (if Available)
    datapath = os.path.dirname(os.path.abspath(__file__)) + "/models/" + environment.envs[0].spec.id + "/" + type(agent).__name__

    # agent.load(datapath)

    # Check for Device
    if torch.cuda.is_available():
        agent.to(torch.device('cuda'))

    # Initialize Data for Log
    episodes = []
    rewards  = [[] for _ in range(environment_number)]
    
    # Start Training
    observation, _     = environment.reset()
    action_lower_bound = environment.envs[0].action_space.low
    action_upper_bound = environment.envs[0].action_space.high
    episode_reward     = [0 for _ in range(environment_number)]
    
    for episode in range(total_episodes):
        with torch.no_grad():
            action, logprob, value = agent.action(observation)

            # Sample Randomly - Then Sample From Agent
            # if agent.istraining():
            #     # Sample Action From Agent
            #     action = agent.action(observation)
            # else:
            #     # Sample Action Randomly
            #     action = np.random.uniform(-1, 1, size = (environment_number, environment.envs[0].action_space.shape[0]))

            # Scale Action in Between Bounds
            scaled_action = action_lower_bound + 0.5*(1.0 + action)*(action_upper_bound - action_lower_bound)
            scaled_action = np.clip(scaled_action, action_lower_bound, action_upper_bound)

            print(scaled_action)

            # Apply Action to the Environment
            next_observation, reward, terminal, truncation, _ = environment.step(scaled_action)

            # Elaborate Observations
            for ii in range(environment_number):
                episode_reward[ii] += reward[ii]

                agent.store ( \
                                observation     [ii],
                                next_observation[ii],
                                action          [ii],
                                reward          [ii],
                                terminal        [ii] or \
                                truncation      [ii],
                                logprob      [ii],
                                value      [ii]
                            )
                
                if terminal[ii] or truncation[ii]:
                    # Log Episode Infos
                    print   ( \
                                "Episode",      episode,
                                "Environment",  ii,
                                "Reward",       episode_reward[ii]
                            )

                    rewards[ii].append(episode_reward[ii])
                    episode_reward[ii] = 0
        
        # Perform a Training Iteration
        agent.train()

        # Save Agent Data
        if episode % save_frequency == 0:
            agent.save(datapath)

        # Refresh Previous Observation
        observation = next_observation
