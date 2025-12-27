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

if __name__ == "__main__":
    # Train Parameters
    total_episodes     = 100000
    environment_name   = "InvertedDoublePendulum" # "InvertedPendulum" "InvertedDoublePendulum" "Humanoid"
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
    agent = SAC (
                    observation_channels_ = environment.envs[0].observation_space.shape[0],
                    action_channels_      = environment.envs[0].action_space.shape[0],
                    realization_number_   = environment_number
                )
    
    # Load Petrained Weights (if Available)
    datapath = os.path.dirname(os.path.abspath(__file__)) + "/models/" + environment.envs[0].spec.id + "/" + type(agent).__name__

    agent.load(datapath)

    # Check for Device
    if torch.cuda.is_available():
        agent.to(torch.device('cuda'))

    # Initialize Data for Log
    episodes = []
    rewards  = [[] for _ in range(environment_number)]
    
    # Start Training
    previous_observation, _ = environment.reset()
    action_lower_bound      = environment.envs[0].action_space.low
    action_uppuer_bound     = environment.envs[0].action_space.high
    episode_reward          = [0 for _ in range(environment_number)]
    
    for episode in range(total_episodes):
        with torch.no_grad():
            # Sample Randomly From Environment - Then Sample From Agent
            if agent.istraining():
                # Sample Action From Agent
                action = agent.action(previous_observation)
            else:
                # Sample Action Randomply From the Environment
                action = np.array([environment.envs[ii].action_space.sample() for ii in range(environment_number)])

            # Scale Action in Between Bounds
            scaled_action = action_lower_bound + 0.5*(1.0 + action)*(action_uppuer_bound - action_lower_bound)
            scaled_action = np.clip(scaled_action, action_lower_bound, action_uppuer_bound)

            # Apply Action to the Environment
            observation, reward, terminal, truncation, _ = environment.step(scaled_action)

            # Elaborate Observations
            for ii in range(environment_number):
                episode_reward[ii] += reward[ii]

                agent.store ( \
                                previous_observation[ii],
                                observation         [ii],
                                action              [ii],
                                reward              [ii],
                                terminal            [ii] or \
                                truncation          [ii]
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
        previous_observation = observation
