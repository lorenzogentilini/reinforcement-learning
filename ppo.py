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
                    self_,
                    input_channels_,
                    output_channels_,
                    hidden_channels_,
                    hidden_activation_ = nn.Tanh,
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
            nn.init.orthogonal_(module_.weight, gain = np.sqrt(2))
            nn.init.constant_  (module_.bias,   0.0)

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
                    activation_         = nn.Tanh,
                    minimum_logstddev_  = -20,
                    maximum_logstddev_  =  2
                ):
        super().__init__()

        self_.minimum_logstddev = minimum_logstddev_
        self_.maximum_logstddev = maximum_logstddev_
        self_.mean_layer        = nn.Linear(hidden_channels_[-1], action_channels_)
        self_.stddev_layer      = nn.Linear(hidden_channels_[-1], action_channels_)
        self_.layers            = MultiLayerPerceptron  ( \
                                                            input_channels_    = observation_channels_,
                                                            output_channels_   = hidden_channels_[-1],
                                                            hidden_channels_   = hidden_channels_,
                                                            hidden_activation_ = activation_,
                                                            output_activation_ = nn.Identity
                                                        )
        
        self_.init()

    def init(self_):
        self_.layers.apply(self_.layers.weights_init_)

        nn.init.orthogonal_(self_.mean_layer  .weight, gain = 0.01)
        nn.init.constant_  (self_.mean_layer  .bias,   0.0        )
        nn.init.uniform_   (self_.stddev_layer.weight, -3e-3, 3e-3)
        nn.init.uniform_   (self_.stddev_layer.bias,   -3e-3, 3e-3)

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
    
    def evaluate(self_, observation_, action_):
        mean, stddev = self_.forward(observation_)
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
                    self_,
                    observation_channels_,
                    hidden_channels_   = [256, 256],
                    hidden_activation_ = nn.Tanh,
                ):
        super().__init__()

        self_.value = MultiLayerPerceptron   ( \
                                                input_channels_     = observation_channels_,
                                                output_channels_    = 1,
                                                hidden_channels_    = hidden_channels_,
                                                hidden_activation_  = hidden_activation_,
                                                output_activation_  = nn.Identity
                                            )
    
        self_.init()

    def init(self_):
        self_.value.apply(self_.value.weights_init_)

    def forward(self_, observation_):
        return  self_.value(observation_)

@agents.add
class PPO():
    def __init__(
                    self_,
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
        self_.actor  = Actor (observation_channels_, action_channels_)
        self_.critic = Critic(observation_channels_)

        # Initialize Optimizers
        self_.actor_optimizer  = torch.optim.Adam(self_.actor .parameters(), lr = actor_learning_rate_ )
        self_.critic_optimizer = torch.optim.Adam(self_.critic.parameters(), lr = critic_learning_rate_)

        # Rollout Buffer
        self_.buffer = RolloutBuffer()

        # Observation Normalizer
        self_.normalizer = Welford()

        # Keep Track of Useful Params
        self_.name                  = self_.__class__.__name__
        self_.rollout_steps         = rollout_steps_
        self_.batch_size            = batch_size_
        self_.number_of_epochs      = number_of_epochs_
        self_.observation_clipping  = observation_clipping_
        self_.training_discount     = training_discount_
        self_.gae_lambda            = gae_lambda_
        self_.clip_epsilon          = clip_epsilon_
        self_.entropy_coefficient   = entropy_coefficient_
        self_.value_coefficient     = value_coefficient_
        self_.max_gradient_norm     = max_gradient_norm_
        self_.training_step         = 0
        self_.training              = True
        self_.device                = torch.device('cpu')

    def train(self_):
        # Put Networks in Training Mode
        self_.actor .train()
        self_.critic.train()

        # Keep Track of Training Flag
        self_.training = True

    def eval(self_):
        # Put Networks in Eval Mode
        self_.actor .eval()
        self_.critic.eval()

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

    def estimate_advantage(self_):
        advantages    = []
        values        = []
        ga_estimation = 0.0

        with torch.no_grad():
            for ii in range(len(self_.buffer)):
                values.append(self_.critic(self_.buffer.get(ii)["observation"].to(self_.device).unsqueeze(0)).squeeze(0).cpu())

            for ii in reversed(range(len(self_.buffer))):
                current_value = values[ii]

                if ii == len(self_.buffer) - 1:
                    next_value = self_.critic(self_.buffer.get(ii)["next_observation"].to(self_.device).unsqueeze(0)).squeeze(0).cpu()
                else:
                    next_value = values[ii + 1]
                
                temporal_difference = self_.buffer.get(ii)["reward"] + self_.training_discount*next_value*(1.0 - self_.buffer.get(ii)["terminal"]) - current_value
                ga_estimation       = temporal_difference + self_.training_discount*self_.gae_lambda*(1.0 - self_.buffer.get(ii)["terminal"])*ga_estimation

                advantages.append(ga_estimation)

            advantages.reverse()

            advantages = torch.stack(advantages).type(torch.float).to(self_.device)
            returns    = torch.stack(values    ).type(torch.float).to(self_.device) + advantages

        return advantages, returns
    
    def train_step(self_, indices_, advantages_, returns_):
        # Compose Batch & Move to Device
        data = {}
        for ii in indices_:
            for key, value in self_.buffer.get(ii).items():
                if key in data.keys():
                    data[key] = torch.cat((data[key], value.unsqueeze(0)), dim=0)
                else:
                    data[key] = value.unsqueeze(0)

        for key, value in data.items():
            data[key] = data[key].to(self_.device)

        # Evaluate Actions with Current Policy
        logprobs, entropy = self_.actor.evaluate(data["observation"], data["action"])
        values            = self_.critic(data["observation"])

        # Compute Ratio for PPO
        ratio = torch.exp(logprobs - data["logprob"].detach())

        # Compute Surrogate Losses
        surr1 = ratio*advantages_
        surr2 = torch.clamp(ratio, 1.0 - self_.clip_epsilon, 1.0 + self_.clip_epsilon)*advantages_

        # Actor Loss
        actor_loss = -torch.min(surr1, surr2).mean()

        # Entropy Loss
        entropy_loss = -entropy.mean()

        # Critic Loss
        critic_loss = F.mse_loss(values, returns_.detach())

        # Total Loss
        total_loss = actor_loss + self_.entropy_coefficient*entropy_loss + self_.value_coefficient*critic_loss

        # Optimize
        self_.actor_optimizer .zero_grad()
        self_.critic_optimizer.zero_grad()

        total_loss.backward()

        # Clip Gradient
        nn.utils.clip_grad_norm_(self_.actor.parameters (), self_.max_gradient_norm)
        nn.utils.clip_grad_norm_(self_.critic.parameters(), self_.max_gradient_norm)

        self_.actor_optimizer .step()
        self_.critic_optimizer.step()

        return

    def update(self_):
        # Wait At Least Rollout Steps
        if len(self_.buffer) < self_.rollout_steps:
            return
        
        # Compute Advantages and Returns
        advantages, returns = self_.estimate_advantage()

        # Normalize Advantages
        advantages = (advantages - advantages.mean())/(advantages.std() + 1e-8)
        
        # Train for Multiple Epochs
        indices = np.arange(len(self_.buffer))

        for _ in range(self_.number_of_epochs):
            np.random.shuffle(indices)

            for start_index in range(0, len(self_.buffer), min(self_.batch_size, len(self_.buffer))):
                end_index     = start_index + min(self_.batch_size, len(self_.buffer))
                batch_indices = indices[start_index:end_index]

                self_.train_step(batch_indices, advantages[batch_indices], returns[batch_indices])

        # Clear the Buffer
        self_.buffer.clear()

        return
        
    def save(self_, path_):
        if not os.path.exists(path_):
            os.makedirs(path_, exist_ok = True)

        # Save Observation Normalization Data
        self_.normalizer.save(path_)

        # Save Network Data
        torch.save(self_.actor .state_dict(), path_ + "/ppoactor.pth" )
        torch.save(self_.critic.state_dict(), path_ + "/ppocritic.pth")

    def load(self_, path_):
        if os.path.exists(path_):
            try:
                # Load Network Data
                self_.actor .load_state_dict(torch.load(path_ + "/ppoactor.pth" , weights_only = True))
                self_.critic.load_state_dict(torch.load(path_ + "/ppocritic.pth", weights_only = True))

                # Load Normalization Data
                self_.normalizer.load(path_)

                print("[PPO]: Loaded Weights From", path_)

            except:
                # Init Network
                self_.actor .init()
                self_.critic.init()

                # Init Normalizer
                self_.normalizer.reset()

                print("[PPO]: Unable to Load Weights From", path_)

    def to(self_, device_):
        self_.device = device_
        self_.actor  = self_.actor .to(device_)
        self_.critic = self_.critic.to(device_)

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
        self_.buffer.add(data)

    def action(self_, observation_):
        with torch.no_grad():
            # Convert Observation to Torch Tensor
            observation = torch.from_numpy(observation_).type(torch.float).to(self_.device).unsqueeze(0)

            # Sample From Actor
            action, logprob = self_.actor.sample(observation, deterministic_ = not self_.training)

        return  action .squeeze(0).detach().cpu().numpy(), \
                logprob.squeeze(0).detach().cpu().numpy()
