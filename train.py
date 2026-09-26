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
    environment = make(config["environment"])

    if environment is None:
        print("[Trainer]: Environment Not Available")
        print("[Trainer]: Here a List of Currently Implemented Environments")

        # Print Available Environments
        printall()

        # Exit Training
        exit()

    # Build Up Agent
    config['agent']['params'].update( \
                                        { \
                                            "observation_channels_": environment.observation_size,
                                            "action_channels_"     : environment.action_size
                                        }
                                    )
    agent = agents.build( \
                            config['agent']['type'  ],
                            config['agent']['params']
                        )

    # Load Petrained Weights
    datapath = os.path.dirname(os.path.abspath(__file__)) + "/models/" + environment.name + "/" + agent.name

    if config["load_pretrained"]:
        agent.load(datapath)

    # Check for Device
    if torch.cuda.is_available():
        agent.to(torch.device('cuda'))
    elif torch.backends.mps.is_available():
        agent.to(torch.device('mps'))

    # Put Agent in Training Mode
    agent.train()

    for episode in range(config["total_episodes"]):
        # Reset Environment
        observation = environment.reset()

        # Normalize Observation
        observation = agent.normalize(observation)

        while True:
            with torch.no_grad():
                # Sample Action From Agent
                action, info = agent.action(observation)

                # Apply Action to the Environment
                data = environment.step(action)

                # Normalize Observation
                data["next_observation"] = agent.normalize(data["next_observation"])

                # Store Training Data
                agent.store ( \
                                observation,
                                action,
                                data["next_observation"],
                                data["reward"],
                                data["done"],
                                info
                            )
            
            # Perform a Training Iteration
            agent.update()

            # Refresh Observation
            observation = data["next_observation"]
            
            if data["done"]:
                print   ( \
                            "[Trainer]:",
                            "Episode", episode, " -- ",
                            "Average Reward",  environment.averager.average
                        )
                
                break

        if episode % config["save_frequency"] == 0:
            # Save Agent Data
            agent.save(datapath)
            
            # Save Reward Plot
            environment.plot(datapath)
