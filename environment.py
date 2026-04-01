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
import time
import numpy             as     np
import matplotlib.pyplot as plt
from   utils             import AverageMeter
from   registry          import environments

try:
    import gymnasium as     gym
    from   gymnasium import envs

    GYMNASIUM = True
except ImportError:
    GYMNASIUM = False

try:
    import mediapy as media
    import jax

    from   jax               import numpy    as jnp
    from   mujoco_playground import registry as playground_registry

    MUJOCO = True
except ImportError:
    MUJOCO = False

def printall():
    print("Available Environments ************************************ \n")

    if GYMNASIUM:
        print("** Gymnasium Environments ** ")
        for item in envs.registry.keys():
            print(item)
        print("\n")

    if MUJOCO:
        print("** Playground Environments ** ")
        for item in playground_registry.ALL_ENVS:
            print(item)
    
    print("************************************************************ \n")

def make(name_):
    if GYMNASIUM and name_ in envs.registry.keys():
        return GymnasiumEnvironment(name_)
    elif MUJOCO and name_ in playground_registry.ALL_ENVS:
        return PlaygroundEnvironment(name_)
    else:
        print("[Environment]: Environment", name_, "Not Implemented Yet")
        return None

if GYMNASIUM:
    @environments.add
    class GymnasiumEnvironment():
        def __init__(self_, name_):
            self_.name             = name_
            self_.environment      = gym.make(name_, render_mode = "human")
            self_.observation_size = self_.environment.observation_space.shape[0]
            self_.action_size      = self_.environment.action_space.shape[0]
            self_.action_lower     = self_.environment.action_space.low
            self_.action_upper     = self_.environment.action_space.high
            self_.averager         = AverageMeter()
            self_.total_rewards    = []

            # Print Environment Infos
            self_.info()

        def reset(self_):
            # Reset Averager
            self_.total_rewards.append(self_.averager.average)
            self_.averager.reset()

            # Reset Environment
            observation, _ = self_.environment.reset()
            return observation

        def step(self_, action_):
            # Scale Action in Between Bounds
            scaled_action = self_.action_lower + 0.5*(1.0 + action_)*(self_.action_upper - self_.action_lower)
            scaled_action = np.clip(scaled_action, self_.action_lower, self_.action_upper)

            # Apply Action to the Environment
            observation, reward, terminal, truncation, _ = self_.environment.step(scaled_action)

            # Update Averager
            self_.averager.update(reward)

            return  { \
                        "next_observation": observation,
                        "reward"          : reward,
                        "done"            : terminal or truncation
                    }
        
        def render(self_, path_):
            if not os.path.exists(path_):
                os.makedirs(path_, exist_ok = True)

            plt.plot(self_.total_rewards, linewidth = 2.0, color = "darkgreen")
            plt.savefig(path_ + "/rewards.png")
        
        def info(self_):
            print("[GymnasiumEnvironment]: Environment Name\t",       self_.name            )
            print("[GymnasiumEnvironment]: Observation Space Size\t", self_.observation_size)
            print("[GymnasiumEnvironment]: Action Space Size\t",      self_.action_size     )

if MUJOCO:
    @environments.add
    class PlaygroundEnvironment():
        def __init__(self_, name_):
            # Setting Environment Variables
            os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_triton_gemm_any=True"
            os.environ["MUJOCO_GL"] = "egl"

            self_.name             = name_
            self_.configs          = playground_registry.get_default_config(name_)
            self_.environment      = playground_registry.load(name_, config = self_.configs)
            self_.reset_function   = jax.jit(self_.environment.reset)
            self_.step_function    = jax.jit(self_.environment.step )
            self_.observation_size = self_.environment.observation_size
            self_.action_size      = self_.environment.action_size
            self_.averager         = AverageMeter()
            self_.current_state    = None
            self_.current_step     = 0
            self_.rollout_states   = []
            self_.total_rewards    = []

            # Print Environment Infos
            self_.info()

        def reset(self_):
            # Reset Averager
            self_.total_rewards.append(self_.averager.average)
            self_.averager.reset()

            # Reset Environment
            self_.current_step   = 1
            self_.current_state  = self_.reset_function(jax.random.key(int(time.time())))
            self_.rollout_states = [self_.current_state]
            return self_.current_state.obs

        def step(self_, action_):
            if self_.current_state is None:
                return None
            
            # Apply Action to the Environment
            self_.current_state = self_.step_function(self_.current_state, jnp.array(action_))
            self_.current_step += 1

            # Keep Track of Rollout States
            self_.rollout_states.append(self_.current_state)

            # Update Averager
            self_.averager.update(float(self_.current_state.reward))

            return  { \
                        "next_observation": self_.current_state.obs,
                        "reward"          : float(self_.current_state.reward),
                        "done"            : int(self_.current_state.done) or (self_.current_step == self_.configs.episode_length)
                    }
        
        def render(self_, path_):
            if not os.path.exists(path_):
                os.makedirs(path_, exist_ok = True)

            plt.plot(self_.total_rewards, linewidth = 2.0, color = "darkgreen")
            plt.savefig(path_ + "/rewards.png")

            option = mujoco.MjvOption()
            option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT ] = False
            option.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE   ] = False
            option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False

            frames = self_.environment.render   ( \
                                                    self_.rollout_states,
                                                    height       = 480,
                                                    width        = 640,
                                                    camera       = 0, 
                                                    scene_option = option
                                                )

            media.write_video(path_ + "/rollout.mp4", frames, fps = 1.0/self_.environment.dt)
        
        def info(self_):
            print("[PlaygroundEnvironment]: Environment Name\t",       self_.name            )
            print("[PlaygroundEnvironment]: Observation Space Size\t", self_.observation_size)
            print("[PlaygroundEnvironment]: Action Space Size\t",      self_.action_size     )
