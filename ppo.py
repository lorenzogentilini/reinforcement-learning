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
from   buffer               import RolloutBuffer
from   welford              import Welford

class MultiLayerPerceptron(nn.Module):
    def __init__(
                    self,
                    input_channels_,
                    output_channels_,
                    hidden_channels_,
                    hidden_activation_ = nn.Tanh,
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
            nn.init.orthogonal_(module_.weight, gain = np.sqrt(2))
            nn.init.constant_  (module_.bias,   0.0)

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
                    activation_         = nn.Tanh,
                    minimum_logstddev_  = -20,
                    maximum_logstddev_  =  2
                ):
        super().__init__()

        self.minimum_logstddev = minimum_logstddev_
        self.maximum_logstddev = maximum_logstddev_
        self.mean_layer        = nn.Linear(hidden_channels_[-1], action_channels_)
        self.stddev_layer      = nn.Linear(hidden_channels_[-1], action_channels_)
        self.layers            = MultiLayerPerceptron  ( \
                                                            input_channels_    = observation_channels_,
                                                            output_channels_   = hidden_channels_[-1],
                                                            hidden_channels_   = hidden_channels_,
                                                            hidden_activation_ = activation_,
                                                            output_activation_ = nn.Identity
                                                        )
        
        self.init()

    def init(self):
        self.layers.apply(self.layers.weights_init_)

        nn.init.orthogonal_(self.mean_layer  .weight, gain = 0.01)
        nn.init.constant_  (self.mean_layer  .bias,   0.0        )
        nn.init.uniform_   (self.stddev_layer.weight, -3e-3, 3e-3)
        nn.init.uniform_   (self.stddev_layer.bias,   -3e-3, 3e-3)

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
    
    def evaluate(self, observation_, action_):
        mean, stddev = self.forward(observation_)
        distribution = torch.distributions.Normal   ( \
                                                        mean,
                                                        stddev
                                                    )

        # Inverse Tanh to Get Pre-Tanh Action
        sample = torch.atanh(torch.clamp(action_, (-1.0 + 1e-6), (1.0 - 1e-6)))

        # Compute LOG Probability
        logprob  = distribution.log_prob(value=sample)
        logprob -= torch.log  (1 - action_.pow(2) + 1e-6)
        logprob  = logprob.sum(1, keepdim=True)

        # Compute Entropy
        entropy = distribution.entropy().sum(1, keepdim=True)

        return logprob, entropy
    
class Critic(nn.Module):
    def __init__(
                    self,
                    observation_channels_,
                    hidden_channels_   = [256, 256],
                    hidden_activation_ = nn.Tanh,
                ):
        super().__init__()

        self.value = MultiLayerPerceptron   ( \
                                                input_channels_     = observation_channels_,
                                                output_channels_    = 1,
                                                hidden_channels_    = hidden_channels_,
                                                hidden_activation_  = hidden_activation_,
                                                output_activation_  = nn.Identity
                                            )
    
        self.init()

    def init(self):
        self.value.apply(self.value.weights_init_)

    def forward(self, observation_):
        return  self.value(observation_)

@agents.add
class PPO():
    def __init__(
                    self,
                    observation_channels_,
                    action_channels_,
                    rollout_steps_         = 2048,
                    batch_size_            = 128,
                    number_of_epochs_      = 10,
                    observation_clipping_  = 10.0,
                    actor_learning_rate_   = 3e-4,
                    critic_learning_rate_  = 3e-4,
                    training_discount_     = 0.99,
                    gae_lambda_            = 0.95,
                    clip_epsilon_          = 0.2,
                    entropy_coefficient_   = 0.01,
                    value_coefficient_     = 0.5,
                    max_gradient_norm_     = 0.5
                ):
        
        # Create Networks
        self.actor  = Actor (observation_channels_, action_channels_)
        self.critic = Critic(observation_channels_)

        # Initialize Optimizers
        self.actor_optimizer  = torch.optim.Adam(self.actor .parameters(), lr = actor_learning_rate_ )
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr = critic_learning_rate_)

        # Rollout Buffer
        self.buffer = RolloutBuffer()

        # Observation Normalizer
        self.normalizer = Welford()

        # Keep Track of Useful Params
        self.name                  = self.__class__.__name__
        self.rollout_steps         = rollout_steps_
        self.batch_size            = batch_size_
        self.number_of_epochs      = number_of_epochs_
        self.observation_clipping  = observation_clipping_
        self.training_discount     = training_discount_
        self.gae_lambda            = gae_lambda_
        self.clip_epsilon          = clip_epsilon_
        self.entropy_coefficient   = entropy_coefficient_
        self.value_coefficient     = value_coefficient_
        self.max_gradient_norm     = max_gradient_norm_
        self.training_step         = 0
        self.training              = True
        self.device                = torch.device('cpu')

    def train(self):
        # Put Networks in Training Mode
        self.actor .train()
        self.critic.train()

        # Keep Track of Training Flag
        self.training = True

    def eval(self):
        # Put Networks in Eval Mode
        self.actor .eval()
        self.critic.eval()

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

    def estimate_advantage(self):
        advantages    = []
        values        = []
        ga_estimation = 0.0

        with torch.no_grad():
            for ii in range(len(self.buffer)):
                values.append(self.critic(self.buffer.get(ii)["observation"].to(self.device).unsqueeze(0)).squeeze(0).cpu())

            for ii in reversed(range(len(self.buffer))):
                current_value = values[ii]

                if ii == len(self.buffer) - 1:
                    next_value = self.critic(self.buffer.get(ii)["next_observation"].to(self.device).unsqueeze(0)).squeeze(0).cpu()
                else:
                    next_value = values[ii + 1]
                
                temporal_difference = self.buffer.get(ii)["reward"] + self.training_discount*next_value*(1.0 - self.buffer.get(ii)["terminal"]) - current_value
                ga_estimation       = temporal_difference + self.training_discount*self.gae_lambda*(1.0 - self.buffer.get(ii)["terminal"])*ga_estimation

                advantages.append(ga_estimation)

            advantages.reverse()

            advantages = torch.stack(advantages).type(torch.float).to(self.device)
            returns    = torch.stack(values    ).type(torch.float).to(self.device) + advantages

        return advantages, returns
    
    def train_step(self, indices_, advantages_, returns_):
        # Compose Batch & Move to Device
        data = {}
        for ii in indices_:
            for key, value in self.buffer.get(ii).items():
                if key in data.keys():
                    data[key] = torch.cat((data[key], value.unsqueeze(0)), dim=0)
                else:
                    data[key] = value.unsqueeze(0)

        for key, value in data.items():
            data[key] = data[key].to(self.device)

        # Evaluate Actions with Current Policy
        logprobs, entropy = self.actor.evaluate(data["observation"], data["action"])
        values            = self.critic(data["observation"])

        # Compute Ratio for PPO
        ratio = torch.exp(logprobs - data["logprob"].detach())

        # Compute Surrogate Losses
        surr1 = ratio*advantages_
        surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)*advantages_

        # Actor Loss
        actor_loss = -torch.min(surr1, surr2).mean()

        # Entropy Loss
        entropy_loss = -entropy.mean()

        # Critic Loss
        critic_loss = F.mse_loss(values, returns_.detach())

        # Total Loss
        total_loss = actor_loss + self.entropy_coefficient*entropy_loss + self.value_coefficient*critic_loss

        # Optimize
        self.actor_optimizer .zero_grad()
        self.critic_optimizer.zero_grad()

        total_loss.backward()

        # Clip Gradient
        nn.utils.clip_grad_norm_(self.actor.parameters (), self.max_gradient_norm)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_gradient_norm)

        self.actor_optimizer .step()
        self.critic_optimizer.step()

        return

    def update(self):
        # Wait At Least Rollout Steps
        if len(self.buffer) < self.rollout_steps:
            return
        
        # Compute Advantages and Returns
        advantages, returns = self.estimate_advantage()

        # Normalize Advantages
        advantages = (advantages - advantages.mean())/(advantages.std() + 1e-8)
        
        # Train for Multiple Epochs
        indices = np.arange(len(self.buffer))

        for _ in range(self.number_of_epochs):
            np.random.shuffle(indices)

            for start_index in range(0, len(self.buffer), min(self.batch_size, len(self.buffer))):
                end_index     = start_index + min(self.batch_size, len(self.buffer))
                batch_indices = indices[start_index:end_index]

                self.train_step(batch_indices, advantages[batch_indices], returns[batch_indices])

        # Clear the Buffer
        self.buffer.clear()

        return
        
    def save(self, path_):
        if not os.path.exists(path_):
            os.makedirs(path_, exist_ok = True)

        # Save Observation Normalization Data
        self.normalizer.save(path_)

        # Save Network Data
        torch.save(self.actor .state_dict(), path_ + "/ppoactor.pth" )
        torch.save(self.critic.state_dict(), path_ + "/ppocritic.pth")

    def load(self, path_):
        if os.path.exists(path_):
            try:
                # Load Network Data
                self.actor .load_state_dict(torch.load(path_ + "/ppoactor.pth" , weights_only = True))
                self.critic.load_state_dict(torch.load(path_ + "/ppocritic.pth", weights_only = True))

                # Load Normalization Data
                self.normalizer.load(path_)

                print("[PPO]: Loaded Weights From", path_)

            except:
                # Init Network
                self.actor .init()
                self.critic.init()

                # Init Normalizer
                self.normalizer.reset()

                print("[PPO]: Unable to Load Weights From", path_)

    def to(self, device_):
        self.device = device_
        self.actor  = self.actor .to(device_)
        self.critic = self.critic.to(device_)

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
                    "terminal"        : terminal_,
                    "logprob"         : info_
                }
        
        # Convert to Torch Tensors
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                data[key] = torch.from_numpy(value).type(torch.float)
            else:
                data[key] = torch.Tensor([value]).type(torch.float)

        # Store Data Into Rollout Buffer
        self.buffer.add(data)

    def action(self, observation_):
        with torch.no_grad():
            # Convert Observation to Torch Tensor
            observation = torch.from_numpy(observation_).type(torch.float).to(self.device).unsqueeze(0)

            # Sample From Actor
            action, logprob = self.actor.sample(observation, deterministic_ = not self.training)

        return  action .squeeze(0).detach().cpu().numpy(), \
                logprob.squeeze(0).detach().cpu().numpy()
