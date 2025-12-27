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
from   buffer               import ReplayBuffer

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
            self.layers.append  ( \
                                    nn.Sequential   ( \
                                                        nn.Linear(current_channels, item),
                                                        hidden_activation_(inplace=True)
                                                    )
                                )
            
            current_channels = item

        self.layers.append  ( \
                                nn.Sequential   ( \
                                                    nn.Linear(current_channels, output_channels_),
                                                    output_activation_(inplace=True)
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
                                                            output_activation_ = activation_
                                                        )
        
        self.apply(self.weights_init_)

    def weights_init_(self, module_):
        if isinstance(module_, nn.Linear):
            nn.init.uniform_(module_.weight, -3e-3, 3e-3)
            nn.init.uniform_(module_.bias,   -3e-3, 3e-3)

    def forward(self, observation_):
        out    = self.layers    (observation_)
        mean   = self.mean_layer(out)
        stddev = torch.exp      ( \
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

class SAC():
    def __init__(
                    self,
                    observation_channels_,
                    action_channels_,
                    batch_size_            = 256,
                    replay_buffer_size_    = 1e6,
                    warmup_steps_          = 1e3,
                    actor_learning_rate_   = 1e-4,
                    critic_learning_rate_  = 1e-4,
                    entropy_learning_rate_ = 1e-4,
                    training_discount_     = 0.99,
                    soft_tau_              = 1e-2,
                    entropy_               = 0.2,
                    reward_scale_          = 1.0,
                    gradient_steps_        = 1,
                    realization_number_    = 1,
                    entropy_tuning_        = True
                ):

        # Create Networks
        self.actor  = Actor (observation_channels_, action_channels_)
        self.critic = Critic(observation_channels_, action_channels_)
        self.target = Critic(observation_channels_, action_channels_)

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
            self.logentropy        = torch.zeros(1, requires_grad=True)
            self.entropy           = self.logentropy.exp()
            self.entropy_optimizer = torch.optim.Adam([self.logentropy], lr = entropy_learning_rate_)
        else:
            self.entropy = entropy_

        # Replay Buffer
        self.buffer = ReplayBuffer(size_ = replay_buffer_size_)

        # Keep Track of Useful Params
        self.warmup_steps        = warmup_steps_*realization_number_
        self.batch_size          = batch_size_
        self.training_discount   = training_discount_
        self.entropy_tuning      = entropy_tuning_
        self.soft_tau            = soft_tau_
        self.reward_scale        = reward_scale_
        self.gradient_steps      = gradient_steps_
        self.realization_number  = realization_number_
        self.training_step       = 0
        self.device              = torch.device('cpu')

    def train_critic(self, data_):
        with torch.no_grad():
            # Sample Next Action From Policy
            next_action, next_logprob = self.actor.sample(data_["observation"])

            # Compute Target Q-Value
            target_qvalue = self.target(data_["observation"], next_action)
            target_qvalue = torch.min(target_qvalue[0], target_qvalue[1])
            target_qvalue = self.reward_scale*data_["reward"] + \
                                self.training_discount*(1.0 - data_["terminal"])*(target_qvalue - self.entropy*next_logprob)

        # Get Current Q-Values
        current_qvalue = self.critic(data_["previous_observation"], data_["action"])

        # Compute Critic Loss
        critic_loss = self.loss(current_qvalue[0], target_qvalue) + self.loss(current_qvalue[1], target_qvalue)

        # Optimize Critic Network
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        return critic_loss

    def train_actor(self, data_):
        # Sample Action From Current Policy
        action, logprob = self.actor.sample(data_["previous_observation"])

        # Compute Q-Value
        current_qvalue = self.critic(data_["previous_observation"], action)
        current_qvalue = torch.min(current_qvalue[0], current_qvalue[1])

        # Compute Actor Loss
        actor_loss = (self.entropy*logprob - current_qvalue).mean()

        # Optimize Actor Network
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update Entropy Value
        entropy_loss = None

        if self.entropy_tuning:
            entropy_loss = (-self.logentropy*(logprob + self.target_entropy).detach()).mean()

            # Optimize Entropy
            self.entropy_optimizer.zero_grad()
            entropy_loss.backward()
            self.entropy_optimizer.step()

            # Update Entropy Value
            self.entropy = self.logentropy.exp()

        return actor_loss, entropy_loss

    def update_target(self):
        for target_param, param in zip(self.target.parameters(), self.critic.parameters()):
            target_param.data.copy_(self.soft_tau*param.data + (1.0 - self.soft_tau)*target_param.data)

    def train(self):
        total_actor_loss   = 0.0
        total_critic_loss  = 0.0
        total_entropy_loss = 0.0

        # Wait At Least Warmup Steps
        if len(self.buffer) < max(self.batch_size, self.warmup_steps):
            return total_actor_loss, total_critic_loss, total_entropy_loss
        
        for _ in range(self.gradient_steps*self.realization_number):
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
            critic_loss = self.train_critic(data)

            # Update Actor
            actor_loss, entropy_loss = self.train_actor(data)

            # Soft Update for Target Network
            self.update_target()

            # Refresh Training Step Number
            self.training_step = self.training_step + 1
            
            total_actor_loss   += actor_loss
            total_critic_loss  += critic_loss
            total_entropy_loss += entropy_loss

        return  total_actor_loss   / self.gradient_steps*self.realization_number, \
                total_critic_loss  / self.gradient_steps*self.realization_number, \
                total_entropy_loss / self.gradient_steps*self.realization_number
    
    def save(self, path_):
        if not os.path.exists(path_):
            os.makedirs(path_, exist_ok = True)

        torch.save(self.actor .state_dict(), path_ + "/sacactor.pth" )
        torch.save(self.critic.state_dict(), path_ + "/saccritic.pth")
        torch.save(self.target.state_dict(), path_ + "/sactarget.pth")

    def load(self, path_):
        if os.path.exists(path_):
            try:
                self.actor .load_state_dict(torch.load(path_ + "/sacactor.pth" , weights_only = True))
                self.critic.load_state_dict(torch.load(path_ + "/saccritic.pth", weights_only = True))
                self.target.load_state_dict(torch.load(path_ + "/sactarget.pth", weights_only = True))
                print("Loaded Weights From", path_)

            except:
                self.actor .apply(self.actor .weights_init_)
                self.critic.apply(self.critic.weights_init_)
                self.target.apply(self.target.weights_init_)
                print("Unable to Load Weights From", path_)

    def to(self, device_):
        self.device = device_
        self.actor  = self.actor .to(device_)
        self.critic = self.critic.to(device_)
        self.target = self.target.to(device_)
        self.loss   = self.loss  .to(device_)

        if self.entropy_tuning:
            self.logentropy = self.logentropy.to(device_)
            self.entropy    = self.entropy   .to(device_)

    def store   (
                    self,
                    previous_observation_,
                    observation_,
                    action_,
                    reward_,
                    terminal_
                ):
        
        # Build-up Data Dictionary
        data =  {
                    "previous_observation" : previous_observation_,
                    "observation"          : observation_,
                    "action"               : action_,
                    "reward"               : reward_,
                    "terminal"             : terminal_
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
        with torch.no_grad():
            # Convert Observation to Torch Tensor
            observation = torch.from_numpy(observation_).type(torch.float).to(self.device).unsqueeze(0)

            # Sample From Actor
            action, _ = self.actor.sample(observation)

        return action.squeeze(0).cpu().numpy()
    
    def istraining(self):
        return len(self.buffer) > max(self.batch_size, self.warmup_steps)
