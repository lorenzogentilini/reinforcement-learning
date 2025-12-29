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
from   buffer               import RolloutBuffer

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
            self.layers.append  ( \
                                    nn.Sequential   ( \
                                                        nn.Linear(current_channels, item),
                                                        hidden_activation_()
                                                    )
                                )
            
            current_channels = item

        self.layers.append  ( \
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
                    hidden_channels_ = [256, 256],
                    activation_      = nn.Tanh,
                    minimum_logstddev_  = -20,
                    maximum_logstddev_  =  2
                ):
        super().__init__()

        self.minimum_logstddev = minimum_logstddev_
        self.maximum_logstddev = maximum_logstddev_
        self.mean_layer   = nn.Linear(hidden_channels_[-1], action_channels_)
        self.stddev_layer = nn.Linear(hidden_channels_[-1], action_channels_)
        self.layers       = MultiLayerPerceptron( \
                                                    input_channels_    = observation_channels_,
                                                    output_channels_   = hidden_channels_[-1],
                                                    hidden_channels_   = hidden_channels_,
                                                    hidden_activation_ = activation_,
                                                    output_activation_ = nn.Identity
                                                )
        
        self.init()

    def init(self):
        self.layers.apply(self.layers.weights_init_)

        nn.init.orthogonal_(self.mean_layer.weight, gain = 0.01)
        nn.init.constant_  (self.mean_layer.bias,   0.0)
        
        nn.init.uniform_(self.stddev_layer.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.stddev_layer.bias,   -3e-3, 3e-3)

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
    
    def sample(self, observation_):
        mean, stddev = self.forward(observation_)
        distribution = torch.distributions.Normal   ( \
                                                        mean,
                                                        stddev
                                                    )

        # Sample Action
        sample = distribution.rsample()
        action = torch.tanh(sample)

        # Compute LOG Probability
        logprob  = distribution.log_prob(value=sample)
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

class PPO():
    def __init__(
                    self,
                    observation_channels_,
                    action_channels_,
                    rollout_steps_         = 2048,
                    batch_size_            = 64,
                    number_of_epochs_      = 10,
                    actor_learning_rate_   = 3e-4,
                    critic_learning_rate_  = 3e-4,
                    training_discount_     = 0.99,
                    gae_lambda_            = 0.95,
                    clip_epsilon_          = 0.2,
                    entropy_coefficient_   = 0.02,
                    value_coefficient_     = 0.5,
                    max_gradient_norm_     = 0.5,
                    realization_number_    = 1
                ):

        # Create Networks
        self.actor  = Actor (observation_channels_, action_channels_)
        self.critic = Critic(observation_channels_)

        # Initialize Optimizers
        self.actor_optimizer  = torch.optim.Adam(self.actor .parameters(), lr = actor_learning_rate_ )
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr = critic_learning_rate_)

        # Rollout Buffer
        self.buffer = RolloutBuffer()

        # Keep Track of Useful Params
        self.rollout_steps          = rollout_steps_
        self.batch_size             = batch_size_
        self.number_of_epochs       = number_of_epochs_
        self.training_discount      = training_discount_
        self.gae_lambda             = gae_lambda_
        self.clip_epsilon           = clip_epsilon_
        self.entropy_coefficient    = entropy_coefficient_
        self.value_coefficient      = value_coefficient_
        self.max_gradient_norm      = max_gradient_norm_
        self.training_step          = 0
        self.device                 = torch.device('cpu')

    def estimate_advantage(self):
        gae = 0
        advantages = []
        values = []

        with torch.no_grad():
            all_values = []
            for ii in range(len(self.buffer)):
                value = self.critic(self.buffer.get(ii)["observation"].to(self.device))
                all_values.append(value)
                # all_values.append(self.buffer.get(ii)["value"])

            for ii in reversed(range(len(self.buffer))):
                if ii == len(self.buffer) - 1:
                    # next_value = self.buffer.get(ii)["value"].to(self.device) * (1.0 - self.buffer.get(ii)["terminal"].to(self.device))
                    next_value = self.critic(self.buffer.get(ii)["next_observation"].to(self.device))
                else:
                    next_value = all_values[ii + 1].to(self.device)

                current_value = all_values[ii]

                

                # Evaluate TD Error
                # td_error = self.buffer.get(ii)["reward"].to(self.device) + self.training_discount*next_value*(1.0 - self.buffer.get(ii)["terminal"].to(self.device)) - current_value.to(self.device)
                # td_error = self.buffer.get(ii)["reward"].to(self.device) + (self.training_discount*next_value) - current_value.to(self.device)

                # GAE
                # gae = td_error + self.training_discount*self.gae_lambda*(1.0 - self.buffer.get(ii)["terminal"].to(self.device))*gae
                # gae = td_error + self.training_discount*self.gae_lambda*gae

                td_error = self.buffer.get(ii)["reward"].to(self.device) + self.training_discount*next_value*(1.0 - self.buffer.get(ii)["terminal"].to(self.device)) - current_value.to(self.device)
                gae = td_error + self.training_discount*self.gae_lambda*(1.0 - self.buffer.get(ii)["terminal"].to(self.device))*gae

                
                # gae = self.buffer.get(ii)["reward"].to(self.device) + self.training_discount*self.gae_lambda*gae \
                #             + self.training_discount*next_value - current_value.to(self.device)

                advantages.append(gae)
                values.append(current_value)

            advantages.reverse()
            values.reverse()

            advantages = torch.stack(advantages).type(torch.float).to(self.device)
            returns = advantages + torch.stack(values).type(torch.float).to(self.device)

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
        values = self.critic(data["observation"])

        # Compute Ratio for PPO
        # ratio = torch.exp(logprobs-torch.clamp(data["logprob"],min=np.log(1e-5)))

        ratio = torch.exp(logprobs - data["logprob"].detach())
        # ratio = torch.clamp(ratio, 0.0, 10.0)

        # Compute Surrogate Losses
        surr1 = ratio*advantages_
        surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)*advantages_

        # Actor Loss
        actor_loss = -torch.min(surr1, surr2).mean()

        # Entropy Loss
        entropy_loss = -entropy.mean()

        # Criti Loss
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

    def train(self, force):
        # Wait At Least Rollout Steps
        if len(self.buffer) < self.rollout_steps:
            return
        
        print("TRAINING !!!")
        
        # Compute Adantages and Returs
        advantages, returns = self.estimate_advantage()

        # Normalize Advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Train for Multiple epochs
        dataset_size = len(self.buffer)
        indices = np.arange(len(self.buffer))

        for ephoc in range(self.number_of_epochs):
            np.random.shuffle(indices)

            for start in range(0, dataset_size, min(self.batch_size, len(self.buffer))):
                end = start + min(self.batch_size, len(self.buffer))
                batch_indices = indices[start:end]

                # batch_advantages = (advantages[batch_indices] - advantages[batch_indices].mean()) / (advantages[batch_indices].std() + 1e-8)

                self.train_step(batch_indices, advantages[batch_indices], returns[batch_indices])

        self.buffer.clear()

        return
        
    def save(self, path_):
        if not os.path.exists(path_):
            os.makedirs(path_, exist_ok = True)

        torch.save(self.actor .state_dict(), path_ + "/ppoactor.pth" )
        torch.save(self.critic.state_dict(), path_ + "/ppocritic.pth")

    def load(self, path_):
        if os.path.exists(path_):
            try:
                self.actor .load_state_dict(torch.load(path_ + "/ppoactor.pth" , weights_only = True))
                self.critic.load_state_dict(torch.load(path_ + "/ppocritic.pth", weights_only = True))
                print("Loaded Weights From", path_)

            except:
                self.actor .init()
                self.critic.init()
                print("Unable to Load Weights From", path_)

    def to(self, device_):
        self.device = device_
        self.actor  = self.actor .to(device_)
        self.critic = self.critic.to(device_)

    def store   (
                    self,
                    observation_,
                    next_observation_,
                    action_,
                    reward_,
                    terminal_,
                    logprob_,
                    value_
                ):
        
        # Build-up Data Dictionary
        data =  {
                    "observation"     : observation_,
                    "next_observation": next_observation_,
                    "action"          : action_,
                    "reward"          : reward_,
                    "terminal"        : terminal_,
                    "logprob"         : logprob_,
                    # "value"           : value_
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
            observation = torch.from_numpy(observation_).type(torch.float).to(self.device)

            # Sample From Actor
            action, logprob = self.actor.sample(observation)

            # Get Value Estimate
            value = self.critic(observation)

        return  action .detach().cpu().numpy(), \
                logprob.detach().cpu().numpy(), \
                value  .detach().cpu().numpy(),
    