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
import environments
import numpy             as np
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

def make(name_, render_mode_):
    if GYMNASIUM and name_ in envs.registry.keys():
        return GymnasiumEnvironment(name_, render_mode_)
    elif MUJOCO and name_ in playground_registry.ALL_ENVS:
        return PlaygroundEnvironment(name_, render_mode_)
    else:
        return environments.build(name_, {"render_mode_": render_mode_})

if GYMNASIUM:
    @environments.add
    class GymnasiumEnvironment():
        def __init__(self, name_, render_mode_ = "human"):
            self.name             = name_
            self.environment      = gym.make(name_, render_mode = render_mode_)
            self.observation_size = self.environment.observation_space.shape[0]
            self.action_size      = self.environment.action_space.shape[0]
            self.action_lower     = self.environment.action_space.low
            self.action_upper     = self.environment.action_space.high
            self.averager         = AverageMeter()
            self.total_rewards    = []
            self.render_mode      = render_mode_

            # Print Environment Infos
            self.info()

        def reset(self):
            # Reset Averager
            self.total_rewards.append(self.averager.average)
            self.averager.reset()

            # Reset Environment
            observation, _ = self.environment.reset()
            return observation

        def step(self, action_):
            # Scale Action in Between Bounds
            scaled_action = self.action_lower + 0.5*(1.0 + action_)*(self.action_upper - self.action_lower)
            scaled_action = np.clip(scaled_action, self.action_lower, self.action_upper)

            # Apply Action to the Environment
            observation, reward, terminal, truncation, _ = self.environment.step(scaled_action)

            # Update Averager
            self.averager.update(reward)

            return  { \
                        "next_observation": observation,
                        "reward"          : reward,
                        "done"            : terminal or truncation
                    }
        
        def plot(self, path_):
            if self.render_mode == "human":
                if not os.path.exists(path_):
                    os.makedirs(path_, exist_ok = True)

                plt.plot(self.total_rewards, linewidth = 2.0, color = "darkgreen")
                plt.savefig(path_ + "/rewards.png")
        
        def info(self):
            print("[GymnasiumEnvironment]: Environment Name\t",       self.name            )
            print("[GymnasiumEnvironment]: Observation Space Size\t", self.observation_size)
            print("[GymnasiumEnvironment]: Action Space Size\t",      self.action_size     )

if MUJOCO:
    @environments.add
    class PlaygroundEnvironment():
        def __init__(self, name_, render_mode_ = "human"):
            # Setting Environment Variables
            os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_triton_gemm_any=True"
            os.environ["MUJOCO_GL"] = "egl"

            self.name             = name_
            self.configs          = playground_registry.get_default_config(name_)
            self.environment      = playground_registry.load(name_, config = self.configs)
            self.reset_function   = jax.jit(self.environment.reset)
            self.step_function    = jax.jit(self.environment.step )
            self.observation_size = self.environment.observation_size
            self.action_size      = self.environment.action_size
            self.averager         = AverageMeter()
            self.current_state    = None
            self.current_step     = 0
            self.rollout_states   = []
            self.total_rewards    = []
            self.render_mode      = render_mode_

            # Print Environment Infos
            self.info()

        def reset(self):
            # Reset Averager
            self.total_rewards.append(self.averager.average)
            self.averager.reset()

            # Reset Environment
            self.current_step   = 1
            self.current_state  = self.reset_function(jax.random.key(int(time.time())))
            self.rollout_states = [self.current_state]
            return self.current_state.obs

        def step(self, action_):
            if self.current_state is None:
                return None
            
            # Apply Action to the Environment
            self.current_state = self.step_function(self.current_state, jnp.array(action_))
            self.current_step += 1

            # Keep Track of Rollout States
            self.rollout_states.append(self.current_state)

            # Update Averager
            self.averager.update(float(self.current_state.reward))

            return  { \
                        "next_observation": self.current_state.obs,
                        "reward"          : float(self.current_state.reward),
                        "done"            : int(self.current_state.done) or (self.current_step == self.configs.episode_length)
                    }
        
        def plot(self, path_):
            if self.render_mode == "human":
                if not os.path.exists(path_):
                    os.makedirs(path_, exist_ok = True)

                plt.plot(self.total_rewards, linewidth = 2.0, color = "darkgreen")
                plt.savefig(path_ + "/rewards.png")

                option = mujoco.MjvOption()
                option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT ] = False
                option.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE   ] = False
                option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False

                frames = self.environment.render   ( \
                                                        self.rollout_states,
                                                        height       = 480,
                                                        width        = 640,
                                                        camera       = 0, 
                                                        scene_option = option
                                                    )

                media.write_video(path_ + "/rollout.mp4", frames, fps = 1.0/self.environment.dt)
        
        def info(self):
            print("[PlaygroundEnvironment]: Environment Name\t",       self.name            )
            print("[PlaygroundEnvironment]: Observation Space Size\t", self.observation_size)
            print("[PlaygroundEnvironment]: Action Space Size\t",      self.action_size     )
