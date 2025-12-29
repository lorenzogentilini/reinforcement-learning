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
    total_episodes   = int(1e10)
    environment_name = "InvertedPendulum" # "InvertedPendulum" "InvertedDoublePendulum" "HalfCheetah" "Walker2d" "Humanoid"

    # Initialize Environment
    environment = gym.make(environment_name + "-v5", render_mode="human")
    
    # Print Infos
    print("Environment Name:",         environment.spec.id                )
    print("Observation Space Size:",   environment.observation_space.shape)
    print("Action Space Size:",        environment.action_space.shape     )
    print("Action Space Upper Bound:", environment.action_space.high      )
    print("Action Space Lower Bound:", environment.action_space.low       )

    # Initialize RL Agent
    agent = SAC (
                    observation_channels_ = environment.observation_space.shape[0],
                    action_channels_      = environment.action_space.shape[0]
                )

    # Load Petrained Weights (if Available)
    datapath = os.path.dirname(os.path.abspath(__file__)) + "/models/" + environment.spec.id + "/" + type(agent).__name__

    # agent.load(datapath)

    # Check for Device
    if torch.cuda.is_available():
        agent.to(torch.device('cuda'))

    # Initialize Data for Log
    episodes = []
    rewards  = []
    
    # Start Training
    action_lower_bound = environment.action_space.low
    action_upper_bound = environment.action_space.high
    
    for episode in range(total_episodes):
        episode_reward  = 0.0
        observation, _  = environment.reset()
        observation     = agent.normalize_observation(observation.reshape((1, -1)))

        while True:
            with torch.no_grad():
                # Sample Randomly - Then Sample From Agent
                if agent.istraining():
                    # Sample Action From Agent
                    action = agent.action(observation)
                else:
                    # Sample Action Randomly
                    action = np.random.uniform(-1, 1, size = (1, environment.action_space.shape[0]))

                # Scale Action in Between Bounds
                scaled_action = action_lower_bound + 0.5*(1.0 + action)*(action_upper_bound - action_lower_bound)
                scaled_action = np.clip(scaled_action, action_lower_bound, action_upper_bound)

                # Apply Action to the Environment
                next_observation, reward, terminal, truncation, _ = environment.step(scaled_action.squeeze(0))

                # Normalize Observation
                next_observation = agent.normalize_observation(next_observation.reshape((1, -1)))

                # Elaborate Observations
                agent.store ( \
                                observation.squeeze(0), # Needed Investigation !!!
                                next_observation.squeeze(0),
                                action.squeeze(0),
                                reward,
                                terminal or truncation
                            )
            
            # Perform a Training Iteration
            agent.train()

            # Refresh Previous Observation
            observation = next_observation
            
            # Keep Track of Total Reward
            episode_reward += reward
            
            if terminal or truncation:
                # Log Episode Infos
                print   ( \
                            "Episode", episode,
                            "Reward",  episode_reward
                        )
                
                break

        # Save Agent Data at Each Episode Ends
        agent.save(datapath)
