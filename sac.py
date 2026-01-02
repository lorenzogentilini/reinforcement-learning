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
                    self_,
                    input_channels_,
                    output_channels_,
                    hidden_channels_,
                    hidden_activation_ = nn.ReLU,
                    output_activation_ = nn.Identity
                ):
        super().__init__()

        self_.layers     = nn.ModuleList()
        current_channels = input_channels_

        for item in hidden_channels_:
            self_.layers.append ( \
                                    nn.Sequential   ( \
                                                        nn.Linear(current_channels, item),
                                                        hidden_activation_()
                                                    )
                                )
            
            current_channels = item

        self_.layers.append ( \
                                nn.Sequential   ( \
                                                    nn.Linear(current_channels, output_channels_),
                                                    output_activation_()
                                                )
                            )
                
        self_.apply(self_.weights_init_)
      
    def weights_init_(self_, module_):
        if isinstance(module_, nn.Linear):
            nn.init.uniform_(module_.weight, -3e-3, 3e-3)
            nn.init.uniform_(module_.bias,   -3e-3, 3e-3)

    def forward(self_, x_):
        for item in self_.layers:
            x_ = item(x_)

        return x_
    
class Actor(nn.Module):
    def __init__(
                    self_,
                    observation_channels_,
                    action_channels_,
                    hidden_channels_    = [256, 256],
                    activation_         = nn.ReLU,
                    minimum_logstddev_  = -20,
                    maximum_logstddev_  =  2
                ):
        super().__init__()

        self_.minimum_logstddev = minimum_logstddev_
        self_.maximum_logstddev = maximum_logstddev_
        self_.mean_layer        = nn.Linear(hidden_channels_[-1], action_channels_)
        self_.stddev_layer      = nn.Linear(hidden_channels_[-1], action_channels_)
        self_.layers            = MultiLayerPerceptron   ( \
                                                            input_channels_    = observation_channels_,
                                                            output_channels_   = hidden_channels_[-1],
                                                            hidden_channels_   = hidden_channels_,
                                                            hidden_activation_ = activation_,
                                                            output_activation_ = nn.Identity
                                                        )
        
        self_.apply(self_.weights_init_)

    def weights_init_(self_, module_):
        if isinstance(module_, nn.Linear):
            nn.init.uniform_(module_.weight, -3e-3, 3e-3)
            nn.init.uniform_(module_.bias,   -3e-3, 3e-3)

    def forward(self_, observation_):
        out    = self_.layers(observation_)
        mean   = self_.mean_layer(out)
        stddev = torch.exp  ( \
                                torch.clamp ( \
                                                self_.stddev_layer(out),
                                                min = self_.minimum_logstddev,
                                                max = self_.maximum_logstddev
                                            )
                            )
        
        return mean, stddev
    
    def sample(self_, observation_, deterministic_ = False):
        mean, stddev = self_.forward(observation_)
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
                    self_,
                    observation_channels_,
                    action_channels_,
                    hidden_channels_   = [256, 256],
                    hidden_activation_ = nn.ReLU,
                ):
        super().__init__()

        self_.Q1 = MultiLayerPerceptron  ( \
                                            input_channels_     = observation_channels_ + action_channels_,
                                            output_channels_    = 1,
                                            hidden_channels_    = hidden_channels_,
                                            hidden_activation_  = hidden_activation_,
                                            output_activation_  = nn.Identity
                                        )
        
        self_.Q2 = MultiLayerPerceptron  ( \
                                            input_channels_     = observation_channels_ + action_channels_,
                                            output_channels_    = 1,
                                            hidden_channels_    = hidden_channels_,
                                            hidden_activation_  = hidden_activation_,
                                            output_activation_  = nn.Identity
                                        )
    
    def weights_init_(self_, module_):
        if isinstance(module_, nn.Linear):
            nn.init.uniform_(module_.weight, -3e-3, 3e-3)
            nn.init.uniform_(module_.bias,   -3e-3, 3e-3)

    def forward(self_, observation_, action_):
        return  self_.Q1(torch.cat((observation_, action_), dim = -1)), \
                self_.Q2(torch.cat((observation_, action_), dim = -1))

@agents.add
class SAC():
    def __init__(
                    self_,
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
        self_.actor  = Actor (observation_channels_, action_channels_)
        self_.critic = Critic(observation_channels_, action_channels_)
        self_.target = Critic(observation_channels_, action_channels_)

        # Put Networks in Training Mode
        self_.actor .train()
        self_.critic.train()
        self_.target.train()

        # Initialize Target & Critic With Same Weights
        self_.target.load_state_dict(self_.critic.state_dict())

        # Initialize Optimizers
        self_.actor_optimizer  = torch.optim.Adam(self_.actor .parameters(), lr = actor_learning_rate_ )
        self_.critic_optimizer = torch.optim.Adam(self_.critic.parameters(), lr = critic_learning_rate_)

        # Loss Function
        self_.loss = nn.MSELoss(reduction="mean")

        # Care About Entropy Tuning
        if entropy_tuning_:
            self_.target_entropy    = -action_channels_
            self_.logentropy        = torch.zeros(1, requires_grad=True)
            self_.entropy           = self_.logentropy.exp()
            self_.entropy_optimizer = torch.optim.Adam([self_.logentropy], lr = entropy_learning_rate_)
        else:
            self_.entropy = entropy_

        # Replay Buffer
        self_.buffer = ReplayBuffer(size_ = replay_buffer_size_)

        # Observation Normalizer
        self_.normalizer = Welford()

        # Keep Track of Useful Params
        self_.name                 = self_.__class__.__name__
        self_.action_channels      = action_channels_
        self_.observation_channels = observation_channels_
        self_.observation_clipping = observation_clipping_
        self_.warmup_steps         = warmup_steps_
        self_.batch_size           = batch_size_
        self_.training_discount    = training_discount_
        self_.entropy_tuning       = entropy_tuning_
        self_.soft_tau             = soft_tau_
        self_.reward_scale         = reward_scale_
        self_.gradient_steps       = gradient_steps_
        self_.training             = True
        self_.device               = torch.device('cpu')

    def train(self_):
        # Put Networks in Training Mode
        self_.actor .train()
        self_.critic.train()
        self_.target.train()

        # Keep Track of Training Flag
        self_.training = True

    def eval(self_):
        # Put Networks in Eval Mode
        self_.actor .eval()
        self_.critic.eval()
        self_.target.eval()

        # Keep Track of Training Flag
        self_.training = False 

    def normalize(self_, observation_):
        if self_.training:
            self_.normalizer.add(observation_)

        if np.isnan(self_.normalizer.sample_variance).any() or (0.0 in self_.normalizer.sample_variance):
            return np.clip  ( \
                                (observation_ - self_.normalizer.mean),
                                -self_.observation_clipping,
                                 self_.observation_clipping
                            )
        else:
            return np.clip  ( \
                                (observation_ - self_.normalizer.mean)/np.sqrt(self_.normalizer.sample_variance),
                                -self_.observation_clipping,
                                 self_.observation_clipping
                            )

    def update_critic(self_, data_):
        with torch.no_grad():
            # Sample Next Action From Policy
            next_action, next_logprob = self_.actor.sample(data_["next_observation"])

            # Compute Target Q-Value
            target_qvalue = self_.target(data_["next_observation"], next_action)
            target_qvalue = torch.min(target_qvalue[0], target_qvalue[1])
            target_qvalue = self_.reward_scale*data_["reward"] + \
                                self_.training_discount*(1.0 - data_["terminal"])*(target_qvalue - self_.entropy*next_logprob)

        # Get Current Q-Values
        current_qvalue = self_.critic(data_["observation"], data_["action"])

        # Compute Critic Loss
        critic_loss = self_.loss(current_qvalue[0], target_qvalue.detach()) + self_.loss(current_qvalue[1], target_qvalue.detach())

        # Optimize Critic Network
        self_.critic_optimizer.zero_grad()
        critic_loss.backward()
        self_.critic_optimizer.step()

        return critic_loss

    def update_actor(self_, data_):
        # Sample Action From Current Policy
        action, logprob = self_.actor.sample(data_["observation"])

        # Compute Q-Value
        current_qvalue = self_.critic(data_["observation"], action)
        current_qvalue = torch.min(current_qvalue[0], current_qvalue[1])

        # Compute Actor Loss
        actor_loss = (self_.entropy*logprob - current_qvalue).mean()

        # Optimize Actor Network
        self_.actor_optimizer.zero_grad()
        actor_loss.backward()
        self_.actor_optimizer.step()

        # Update Entropy Value
        entropy_loss = 0.0

        if self_.entropy_tuning:
            entropy_loss = (-self_.logentropy*(logprob + self_.target_entropy).detach()).mean()

            # Optimize Entropy
            self_.entropy_optimizer.zero_grad()
            entropy_loss.backward()
            self_.entropy_optimizer.step()

            # Update Entropy Value
            self_.entropy = self_.logentropy.exp()

        return actor_loss, entropy_loss

    def update_target(self_):
        for target_param, param in zip(self_.target.parameters(), self_.critic.parameters()):
            target_param.data.copy_(self_.soft_tau*param.data + (1.0 - self_.soft_tau)*target_param.data)

    def update(self_):
        # Wait At Least Warmup Steps
        if len(self_.buffer) < max(self_.batch_size, self_.warmup_steps):
            return
        
        for _ in range(self_.gradient_steps):
            # Sample Batch From Replay Buffer
            sample = self_.buffer.sample(self_.batch_size)

            # Compose Batch & Move to Device
            data = {}
            for item in sample:
                for key, value in item.items():
                    if key in data.keys():
                        data[key] = torch.cat((data[key], value.unsqueeze(0)), dim=0)
                    else:
                        data[key] = value.unsqueeze(0)

            for key, value in data.items():
                data[key] = data[key].to(self_.device)

            # Update Critic
            self_.update_critic(data)

            # Update Actor
            self_.update_actor(data)

            # Soft Update for Target Network
            self_.update_target()

        return
    
    def save(self_, path_):
        if not os.path.exists(path_):
            os.makedirs(path_, exist_ok = True)

        # Save Observation Normalization Data
        self_.normalizer.save(path_)

        # Save Network Data
        torch.save(self_.actor .state_dict(), path_ + "/sacactor.pth" )
        torch.save(self_.critic.state_dict(), path_ + "/saccritic.pth")
        torch.save(self_.target.state_dict(), path_ + "/sactarget.pth")

    def load(self_, path_):
        if os.path.exists(path_):
            try:
                # Load Network Data
                self_.actor .load_state_dict(torch.load(path_ + "/sacactor.pth" , weights_only = True))
                self_.critic.load_state_dict(torch.load(path_ + "/saccritic.pth", weights_only = True))
                self_.target.load_state_dict(torch.load(path_ + "/sactarget.pth", weights_only = True))

                # Load Normalization Data
                self_.normalizer.load(path_)

                print("[SAC]: Loaded Weights From", path_)

            except:
                # Init Network
                self_.actor .apply(self_.actor .weights_init_)
                self_.critic.apply(self_.critic.weights_init_)
                self_.target.apply(self_.target.weights_init_)

                # Init Normalizer
                self_.normalizer.reset()

                print("[SAC]: Unable to Load Weights From", path_)

    def to(self_, device_):
        self_.device = device_
        self_.actor  = self_.actor .to(device_)
        self_.critic = self_.critic.to(device_)
        self_.target = self_.target.to(device_)
        self_.loss   = self_.loss  .to(device_)

        if self_.entropy_tuning:
            self_.logentropy = self_.logentropy.to(device_)
            self_.entropy    = self_.entropy   .to(device_)

    def store   (
                    self_,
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
        self_.buffer.add(data)

    def action(self_, observation_):
        if self_.training and (len(self_.buffer) < max(self_.batch_size, self_.warmup_steps)):
            # Sample Action Randomly
            action = np.random.uniform(-1, 1, size = (self_.action_channels))

            return action, None
        else:
            with torch.no_grad():
                # Convert Observation to Torch Tensor
                observation = torch.from_numpy(observation_).type(torch.float).to(self_.device).unsqueeze(0)

                # Sample From Actor
                action, _ = self_.actor.sample(observation, deterministic_ = not self_.training)

            return action.squeeze(0).detach().cpu().numpy(), None
