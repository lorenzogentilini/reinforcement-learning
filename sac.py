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
import torch.nn             as nn
import torch.nn.functional  as F
import numpy                as np
from   registry             import agents
from   buffer               import ReplayBuffer
from   welford              import Welford

class MultiLayerPerceptron(nn.Module):
    def __init__(
                    self,
                    input_channels_,
                    output_channels_,
                    hidden_channels_,
                    hidden_activation_ = nn.ReLU,
                    output_activation_ = nn.Identity
                ):
        super().__init__()

        self.layers      = nn.ModuleList()
        current_channels = input_channels_

        for item in hidden_channels_:
            self.layers.append ( \
                                    nn.Sequential   ( \
                                                        nn.Linear(current_channels, item),
                                                        hidden_activation_()
                                                    )
                                )
            
            current_channels = item

        self.layers.append ( \
                                nn.Sequential   ( \
                                                    nn.Linear(current_channels, output_channels_),
                                                    output_activation_()
                                                )
                            )
                
        self.apply(self.weights_init_)
      
    def weights_init_(self, module_):
        if isinstance(module_, nn.Linear):
            nn.init.uniform_(module_.weight, -3e-3, 3e-3)
            nn.init.uniform_(module_.bias,   -3e-3, 3e-3)

    def forward(self, x_):
        for item in self.layers:
            x_ = item(x_)

        return x_
    
class Actor(nn.Module):
    def __init__(
                    self,
                    observation_channels_,
                    action_channels_,
                    hidden_channels_    = [256, 256],
                    activation_         = nn.ReLU,
                    minimum_logstddev_  = -20,
                    maximum_logstddev_  =  2
                ):
        super().__init__()

        self.minimum_logstddev = minimum_logstddev_
        self.maximum_logstddev = maximum_logstddev_
        self.mean_layer        = nn.Linear(hidden_channels_[-1], action_channels_)
        self.stddev_layer      = nn.Linear(hidden_channels_[-1], action_channels_)
        self.layers            = MultiLayerPerceptron   ( \
                                                            input_channels_    = observation_channels_,
                                                            output_channels_   = hidden_channels_[-1],
                                                            hidden_channels_   = hidden_channels_,
                                                            hidden_activation_ = activation_,
                                                            output_activation_ = nn.Identity
                                                        )
        
        self.apply(self.weights_init_)

    def weights_init_(self, module_):
        if isinstance(module_, nn.Linear):
            nn.init.uniform_(module_.weight, -3e-3, 3e-3)
            nn.init.uniform_(module_.bias,   -3e-3, 3e-3)

    def forward(self, observation_):
        out    = self.layers(observation_)
        mean   = self.mean_layer(out)
        stddev = torch.exp  ( \
                                torch.clamp ( \
                                                self.stddev_layer(out),
                                                min = self.minimum_logstddev,
                                                max = self.maximum_logstddev
                                            )
                            )
        
        return mean, stddev
    
    def sample(self, observation_, deterministic_ = False):
        mean, stddev = self.forward(observation_)
        distribution = torch.distributions.Normal   ( \
                                                        mean,
                                                        stddev
                                                    )

        if deterministic_:
            # Deterministic Case: Return the Mean
            action   = torch.tanh(mean)
            logprob  = None
        else:
            # Non-Deterministic Case: Sample From Normal Distribution
            sample   = distribution.rsample()
            logprob  = distribution.log_prob(value=sample)

            # Apply Tanh Correction
            action   = torch.tanh (sample)
            logprob -= torch.log  (1 - action.pow(2) + 1e-6)
            logprob  = logprob.sum(1, keepdim=True)

        return action, logprob
    
class Critic(nn.Module):
    def __init__(
                    self,
                    observation_channels_,
                    action_channels_,
                    hidden_channels_   = [256, 256],
                    hidden_activation_ = nn.ReLU,
                ):
        super().__init__()

        self.Q1 = MultiLayerPerceptron  ( \
                                            input_channels_     = observation_channels_ + action_channels_,
                                            output_channels_    = 1,
                                            hidden_channels_    = hidden_channels_,
                                            hidden_activation_  = hidden_activation_,
                                            output_activation_  = nn.Identity
                                        )
        
        self.Q2 = MultiLayerPerceptron  ( \
                                            input_channels_     = observation_channels_ + action_channels_,
                                            output_channels_    = 1,
                                            hidden_channels_    = hidden_channels_,
                                            hidden_activation_  = hidden_activation_,
                                            output_activation_  = nn.Identity
                                        )
    
    def weights_init_(self, module_):
        if isinstance(module_, nn.Linear):
            nn.init.uniform_(module_.weight, -3e-3, 3e-3)
            nn.init.uniform_(module_.bias,   -3e-3, 3e-3)

    def forward(self, observation_, action_):
        return  self.Q1(torch.cat((observation_, action_), dim = -1)), \
                self.Q2(torch.cat((observation_, action_), dim = -1))

@agents.add
class SAC():
    def __init__(
                    self,
                    observation_channels_,
                    action_channels_,
                    batch_size_            = 256,
                    replay_buffer_size_    = int(1e6),
                    warmup_steps_          = int(1e3),
                    observation_clipping_  = 10.0,
                    actor_learning_rate_   = 1e-4,
                    critic_learning_rate_  = 1e-4,
                    entropy_learning_rate_ = 1e-4,
                    training_discount_     = 0.99,
                    soft_tau_              = 1e-2,
                    entropy_               = 0.2,
                    reward_scale_          = 1.0,
                    gradient_steps_        = 1,
                    entropy_tuning_        = True
                ):

        # Create Networks
        self.actor  = Actor (observation_channels_, action_channels_)
        self.critic = Critic(observation_channels_, action_channels_)
        self.target = Critic(observation_channels_, action_channels_)

        # Put Networks in Training Mode
        self.actor .train()
        self.critic.train()
        self.target.train()

        # Initialize Target & Critic With Same Weights
        self.target.load_state_dict(self.critic.state_dict())

        # Initialize Optimizers
        self.actor_optimizer  = torch.optim.Adam(self.actor .parameters(), lr = actor_learning_rate_ )
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr = critic_learning_rate_)

        # Loss Function
        self.loss = nn.MSELoss(reduction="mean")

        # Care About Entropy Tuning
        if entropy_tuning_:
            self.target_entropy    = -action_channels_
            self.entropy           = torch.tensor(entropy_, requires_grad=True)
            self.entropy_optimizer = torch.optim.Adam([self.entropy], lr = entropy_learning_rate_)
        else:
            self.entropy = entropy_

        # Replay Buffer
        self.buffer = ReplayBuffer(size_ = replay_buffer_size_)

        # Observation Normalizer
        self.normalizer = Welford()

        # Keep Track of Useful Params
        self.name                 = self.__class__.__name__
        self.action_channels      = action_channels_
        self.observation_channels = observation_channels_
        self.observation_clipping = observation_clipping_
        self.warmup_steps         = warmup_steps_
        self.batch_size           = batch_size_
        self.training_discount    = training_discount_
        self.entropy_tuning       = entropy_tuning_
        self.soft_tau             = soft_tau_
        self.reward_scale         = reward_scale_
        self.gradient_steps       = gradient_steps_
        self.device               = torch.device('cpu')

    def train(self):
        # Put Networks in Training Mode
        self.actor .train()
        self.critic.train()
        self.target.train()

        # Keep Track of Training Flag
        self.training = True

    def eval(self):
        # Put Networks in Eval Mode
        self.actor .eval()
        self.critic.eval()
        self.target.eval()

        # Keep Track of Training Flag
        self.training = False 

    def normalize(self, observation_):
        if self.training:
            self.normalizer.add(observation_)

        if np.isnan(self.normalizer.sample_variance).any() or (0.0 in self.normalizer.sample_variance):
            return np.clip  ( \
                                (observation_ - self.normalizer.mean),
                                -self.observation_clipping,
                                 self.observation_clipping
                            )
        else:
            return np.clip  ( \
                                (observation_ - self.normalizer.mean)/np.sqrt(self.normalizer.sample_variance),
                                -self.observation_clipping,
                                 self.observation_clipping
                            )

    def update_critic(self, data_):
        with torch.no_grad():
            # Sample Next Action From Policy
            next_action, next_logprob = self.actor.sample(data_["next_observation"])

            # Compute Target Q-Value
            target_qvalue = self.target(data_["next_observation"], next_action)
            target_qvalue = torch.min(target_qvalue[0], target_qvalue[1])
            target_qvalue = self.reward_scale*data_["reward"] + \
                                self.training_discount*(1.0 - data_["terminal"])*(target_qvalue - self.entropy*next_logprob)

        # Get Current Q-Values
        current_qvalue = self.critic(data_["observation"], data_["action"])

        # Compute Critic Loss
        critic_loss = self.loss(current_qvalue[0], target_qvalue.detach()) + self.loss(current_qvalue[1], target_qvalue.detach())

        # Optimize Critic Network
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        return critic_loss

    def update_actor(self, data_):
        # Sample Action From Current Policy
        action, logprob = self.actor.sample(data_["observation"])

        # Compute Q-Value
        current_qvalue = self.critic(data_["observation"], action)
        current_qvalue = torch.min(current_qvalue[0], current_qvalue[1])

        # Compute Actor Loss
        actor_loss = (self.entropy*logprob - current_qvalue).mean()

        # Optimize Actor Network
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update Entropy Value
        entropy_loss = 0.0

        if self.entropy_tuning:
            entropy_loss = (-self.entropy*(logprob + self.target_entropy).detach()).mean()

            # Optimize Entropy
            self.entropy_optimizer.zero_grad()
            entropy_loss.backward()
            self.entropy_optimizer.step()

        return actor_loss, entropy_loss

    def update_target(self):
        for target_param, param in zip(self.target.parameters(), self.critic.parameters()):
            target_param.data.copy_(self.soft_tau*param.data + (1.0 - self.soft_tau)*target_param.data)

    def update(self):
        # Wait At Least Warmup Steps
        if len(self.buffer) < max(self.batch_size, self.warmup_steps):
            return
        
        for _ in range(self.gradient_steps):
            # Sample Batch From Replay Buffer
            sample = self.buffer.sample(self.batch_size)

            # Compose Batch & Move to Device
            data = {}
            for item in sample:
                for key, value in item.items():
                    if key in data.keys():
                        data[key] = torch.cat((data[key], value.unsqueeze(0)), dim=0)
                    else:
                        data[key] = value.unsqueeze(0)

            for key, value in data.items():
                data[key] = data[key].to(self.device)

            # Update Critic
            self.update_critic(data)

            # Update Actor
            self.update_actor(data)

            # Soft Update for Target Network
            self.update_target()

        return
    
    def save(self, path_):
        if not os.path.exists(path_):
            os.makedirs(path_, exist_ok = True)

        # Save Observation Normalization Data
        self.normalizer.save(path_)

        # Save Network Data
        torch.save(self.actor .state_dict(), path_ + "/sacactor.pth" )
        torch.save(self.critic.state_dict(), path_ + "/saccritic.pth")
        torch.save(self.target.state_dict(), path_ + "/sactarget.pth")

    def load(self, path_):
        if os.path.exists(path_):
            try:
                # Load Network Data
                self.actor .load_state_dict(torch.load(path_ + "/sacactor.pth" , weights_only = True))
                self.critic.load_state_dict(torch.load(path_ + "/saccritic.pth", weights_only = True))
                self.target.load_state_dict(torch.load(path_ + "/sactarget.pth", weights_only = True))

                # Load Normalization Data
                self.normalizer.load(path_)

                print("[SAC]: Loaded Weights From", path_)

            except:
                # Init Network
                self.actor .apply(self.actor .weights_init_)
                self.critic.apply(self.critic.weights_init_)
                self.target.apply(self.target.weights_init_)

                # Init Normalizer
                self.normalizer.reset()

                print("[SAC]: Unable to Load Weights From", path_)

    def to(self, device_):
        self.device = device_
        self.actor  = self.actor .to(device_)
        self.critic = self.critic.to(device_)
        self.target = self.target.to(device_)
        self.loss   = self.loss  .to(device_)

        if self.entropy_tuning:
            self.entropy = self.entropy.to(device_)

    def store   (
                    self,
                    observation_,
                    action_,
                    next_observation_,
                    reward_,
                    terminal_,
                    info_
                ):
        
        # Build-up Data Dictionary
        data =  {
                    "observation"     : observation_,
                    "action"          : action_,
                    "next_observation": next_observation_,
                    "reward"          : reward_,
                    "terminal"        : terminal_
                }
        
        # Convert to Torch Tensors
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                data[key] = torch.from_numpy(value).type(torch.float)
            else:
                data[key] = torch.Tensor([value]).type(torch.float)

        # Store Data Into Replay Buffer
        self.buffer.add(data)

    def action(self, observation_):
        if self.training and (len(self.buffer) < max(self.batch_size, self.warmup_steps)):
            # Sample Action Randomly
            action = np.random.uniform(-1, 1, size = (self.action_channels))

            return action, None
        else:
            with torch.no_grad():
                # Convert Observation to Torch Tensor
                observation = torch.from_numpy(observation_).type(torch.float).to(self.device).unsqueeze(0)

                # Sample From Actor
                action, _ = self.actor.sample(observation, deterministic_ = not self.training)

            return action.squeeze(0).detach().cpu().numpy(), None
