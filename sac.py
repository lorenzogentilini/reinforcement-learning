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
import torch.nn            as nn
import torch.nn.functional as F
import numpy               as np

from buffer import ReplayBuffer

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

        self.layers = nn.ModuleList()
        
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
            nn.init.uniform_(module_.bias, -3e-3, 3e-3)

            # torch.nn.init.xavier_uniform_(module_.weight, gain=1)
            # torch.nn.init.constant_      (module_.bias,   0     )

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
            nn.init.uniform_(module_.bias, -3e-3, 3e-3)
            # torch.nn.init.xavier_uniform_(module_.weight, gain=1)
            # torch.nn.init.constant_      (module_.bias,   0     )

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
            action   = torch.tanh(mean)
            logprob  = None
        else:
            sample   = distribution.rsample()
            logprob  = distribution.log_prob(value=sample)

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
    
    def forward(self, observation_, action_):
        return  self.Q1(torch.cat((observation_, action_), dim = -1)), \
                self.Q2(torch.cat((observation_, action_), dim = -1))

class SAC():
    def __init__(
                    self,
                    observation_channels_,
                    action_channels_,
                    action_bounds_,
                    batch_size_              = 256,
                    replay_buffer_size_ = 1e6,
                    warmup_steps_ = 1e3,
                    entropy_tuning_ = True,
                    actor_learning_rate_ = 1e-4,
                    critic_learning_rate_ = 1e-4,
                    alpha_learning_rate_ = 1e-4,
                    gamma_ = 0.99,
                    tau_ = 1e-2,
                    alpha_ = 0.2,


                    training_discount_       = 0.99,
                    reward_scale_            = 1.0, #20.0,
                    soft_target_tau_ 	     = 1e-2,
                    target_update_period_ 	 = 1
                ):

        # Create Networks
        self.actor   = Actor (observation_channels_, action_channels_)
        self.critic  = Critic(observation_channels_, action_channels_)
        self.ctarget = Critic(observation_channels_, action_channels_)

        # Initialize Target Critic as the Same of Critic
        self.ctarget.load_state_dict(self.critic.state_dict())

        # Initialize Optimizers
        self.actor_optimizer  = torch.optim.Adam(self.actor .parameters(), lr = actor_learning_rate_ )
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr = critic_learning_rate_)

        # Care About Entropy Tuning
        if entropy_tuning_:
            self.target_entropy  = -action_channels_
            self.alpha_entropy   = torch.zeros(1, requires_grad=True)
            self.alpha           = self.alpha_entropy.exp()

            self.alpha_optimizer = torch.optim.Adam([self.alpha_entropy], lr = alpha_learning_rate_)
        else:
            self.alpha = alpha_

        # Replay Buffer
        self.buffer = ReplayBuffer(size_ = replay_buffer_size_)

        # Keep Track of Input Params
        self.warmup_steps = warmup_steps_
        self.batch_size = batch_size_
        self.gamma = gamma_
        self.entropy_tuning = entropy_tuning_
        self.tau = tau_





        self.training_step_number   = 0


        self.training_discount      = training_discount_
        self.reward_scale           = reward_scale_
        self.soft_target_tau        = soft_target_tau_
        self.target_update_period   = target_update_period_

        self.total_steps = 0
        self.device = torch.device('cpu')

    def update_critic   ( \
                            self,
                            data_
                        ):
        
        with torch.no_grad():
            # Sample Next Action From Policy
            next_action, next_logprob = self.actor.sample(data_["next_observation"])

            # Compute Target Q-Value
            target_q1, target_q2 = self.ctarget(data_["next_observation"], next_action)
            target_q = torch.min(target_q1, target_q2)
            target_q = self.reward_scale*data_["reward"] + self.gamma*(1.0 - data_["terminal"])*(target_q - self.alpha*next_logprob)

        # Get Current Q-Values
        current_q1, current_q2 = self.critic(data_["observation"], data_["action"])

        # Compute Critic Loss
        critic_loss = F.mse_loss(current_q1, target_q.detach()) + F.mse_loss(current_q2, target_q.detach())

        # Optimize Critic Network
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        return critic_loss

    def update_actor( \
                        self,
                        data_
                    ):
        
        # Sample Action From Current Policy
        action, logprob = self.actor.sample(data_["observation"])

        # Compute Q-Values
        q1, q2 = self.critic(data_["observation"], action)
        q = torch.min(q1, q2)

        # Compute Actor Loss
        actor_loss = (self.alpha*logprob - q).mean()

        # Optimize Actor Network
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update Entropy Value
        alpha_loss = None

        if self.entropy_tuning:
            alpha_loss = (-self.alpha_entropy*(logprob + self.target_entropy).detach()).mean()

            # Optimize Alpha Entropy
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

            # Update Entropy Value
            self.alpha = self.alpha_entropy.exp()

        return actor_loss, alpha_loss

    def soft_update_target(self):
        for target_param, param in zip(self.ctarget.parameters(), self.critic.parameters()):
            target_param.data.copy_(self.tau*param.data + (1.0 - self.tau)*target_param.data)

    def train(self):
        # Wait At Least Warmup Steps
        if len(self.buffer) < max(self.batch_size, self.warmup_steps):
            return
        
        self.training_step_number = self.training_step_number + 1
        print("TRAINING STEP:", self.training_step_number)
        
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
        critic_loss = self.update_critic(data)

        # Update Actor
        actor_loss, alpha_loss = self.update_actor(data)

        # self.actor_optimizer.zero_grad()
        # actor_loss.backward()
        # self.actor_optimizer.step()

        # self.alpha_optimizer.zero_grad()
        # alpha_loss.backward()
        # self.alpha_optimizer.step()

        # self.critic_optimizer.zero_grad()
        # critic_loss.backward()
        # self.critic_optimizer.step()



        # self.alpha = self.alpha_entropy.exp()

        

        # Soft Update for Target Networks
        self.soft_update_target()

    def to(self, device_):
        self.device = device_

        if self.entropy_tuning:
            self.alpha_entropy = self.alpha_entropy.to(device_)

            self.alpha = self.alpha.to(device_)

        self.actor = self.actor.to(device_)
        self.critic = self.critic.to(device_)
        self.ctarget = self.ctarget.to(device_)

    def store   (
                    self,
                    data_
                ):
        
        for key, value in data_.items():
            if isinstance(value, np.ndarray):
                data_[key] = torch.from_numpy(value).type(torch.float)
            else:
                data_[key] = torch.Tensor([value]).type(torch.float)

        self.buffer.add(data_)

    def action  (
                    self,
                    observation_
                ):
        
        with torch.no_grad():
            # Convert Observation to Torch Tensor
            observation = torch.from_numpy(observation_).type(torch.float).to(self.device).unsqueeze(0)

            action, _ = self.actor.sample(observation)

        return action.squeeze(0).detach().cpu().numpy()
