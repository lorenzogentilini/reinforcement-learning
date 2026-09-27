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

import yaml
import torch
from   registry    import agents
from   environment import *
from   ppo         import PPO
from   sac         import SAC

if __name__ == "__main__":
    # Read Config
    cfgpath = os.path.dirname(os.path.abspath(__file__)) + "/cfg.yaml"
    config  = yaml.safe_load(open(cfgpath))

    # Build Up Environment
    environment = [make(config["environment"], "human" if ii == 0 else None) for ii in range(config["realizations"])]

    # Build Up Agent
    config['agent']['params'].update( \
                                        { \
                                            "observation_channels_": environment[0].observation_size,
                                            "action_channels_"     : environment[0].action_size
                                        }
                                    )
    agent = agents.build( \
                            config['agent']['type'  ],
                            config['agent']['params']
                        )

    # Load Petrained Weights
    datapath = os.path.dirname(os.path.abspath(__file__)) + "/models/" + environment[0].name + "/" + agent.name

    if config["load_pretrained"]:
        agent.load(datapath)

    # Check for Device
    if torch.cuda.is_available():
        agent.to(torch.device('cuda'))
    elif torch.backends.mps.is_available():
        agent.to(torch.device('mps'))

    # Put Agent in Training Mode
    agent.train()

    # Reset All Environments
    observation = [] 
    for item in environment:
        observation.append(agent.normalize(item.reset()))

    # Rollout All Episodes
    episode = 0

    while episode < config["total_episodes"]:
        with torch.no_grad():
            # Sample Action From Agent
            action, info = agent.action(np.stack(observation, axis=0))

            # Apply Action to the Environment
            for ii, item in enumerate(environment):
                data = item.step(action[ii])

                # Normalize Observation
                data["next_observation"] = agent.normalize(data["next_observation"])

                # Store Training Data
                agent.store ( \
                                observation[ii],
                                action[ii],
                                data["next_observation"],
                                data["reward"],
                                data["done"],
                                info
                            )

                # Refresh Observation
                observation[ii] = data["next_observation"]

                # Reset Terminated Environment
                if data["done"]:
                    print   ( \
                                "[Trainer]:",
                                "Episode", episode, " -- ",
                                "Average Reward",  item.averager.average
                            )

                    observation[ii] = agent.normalize(item.reset())
                    episode += 1
        
        # Perform a Training Iteration
        agent.update()

        # Check Weigth Saving
        if episode % config["save_frequency"] == 0:
            # Save Agent Data
            agent.save(datapath)
            
            # Save Reward Plot
            environment[0].plot(datapath)
