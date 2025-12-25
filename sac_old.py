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

import random
import torch
import torch.nn            as nn
import torch.nn.functional as F
import numpy               as np

class ReplayBuffer():
    def __init__(
                    self,
                    size_ = 1e6
                ):
        
        self.buffer = []
        self.size   = size_

    def add(self, dict_):
        self.buffer.append(dict_)

        if len(self.buffer) > self.size:
            self.buffer.pop(0)

    def sample(self, size_):
        return random.sample(self.buffer, size_)
    
    def __len__(self):
        return len(self.buffer)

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
            torch.nn.init.xavier_uniform_(module_.weight, gain=1)
            torch.nn.init.constant_      (module_.bias,   0     )

    def forward(self, x_):
        for item in self.layers:
            x_ = item(x_)

        return x_
    
class TanhGaussianDistribution():
    def __init__(
                    self,
                    mean_,
                    stddev_,
                    bounds_
                ):
        super().__init__()

        self.mean_value   = mean_
        self.stddev_value = stddev_
        self.bounds       = bounds_
        self.distribution = torch.distributions.Normal  ( \
                                                            mean_,
                                                            stddev_
                                                        )

    def mean(self):
        return self.mean_value
    
    def stddev(self):
        return self.stddev_value
    
    def sample(self):
        # Sampling from Distribution
        sample  = self.distribution.rsample ()
        logprob = self.distribution.log_prob(value=sample)
        sample  = torch.tanh(sample)

        # Enforcing Action Bound
        logprob -= torch.log  (1 - sample.pow(2) + 1e-6)
        logprob  = logprob.sum(-1, keepdim=True)

        return sample, logprob
        # return (sample*self.bounds).clamp_(-self.bounds, self.bounds), logprob
    
class TanhGaussianPolicy(nn.Module):
    def __init__(
                    self,
                    input_channels_,
                    output_channels_,
                    hidden_channels_,
                    policy_bounds_,
                    hidden_activation_ = nn.ReLU,
                ):
        super().__init__()

        self.min_stddev     = -20
        self.max_stddev     =  2
        self.policy_bounds  = policy_bounds_
        self.mean_layer     = nn.Linear(hidden_channels_[-1], output_channels_)
        self.stddev_layer   = nn.Linear(hidden_channels_[-1], output_channels_)
        self.layers         = MultiLayerPerceptron  ( \
                                                        input_channels_,
                                                        hidden_channels_[-1],
                                                        hidden_channels_,
                                                        hidden_activation_,
                                                        nn.Identity
                                                    )
        
        self.apply(self.weights_init_)
      
    def weights_init_(self, module_):
        if isinstance(module_, nn.Linear):
            torch.nn.init.xavier_uniform_(module_.weight, gain=1)
            torch.nn.init.constant_      (module_.bias,   0     )

    def forward(self, x_):
        out    = self.layers    (x_ )
        mean   = self.mean_layer(out)
        stddev = torch.exp      ( \
                                    torch.clamp ( \
                                                    self.stddev_layer(out),
                                                    min = self.min_stddev,
                                                    max = self.max_stddev
                                                )
                                )
        
        return TanhGaussianDistribution(mean, stddev, self.policy_bounds)

class SAC():
    def __init__(
                    self,
                    observation_channels_,
                    action_channels_,
                    action_bounds_,
                    batch_size_              = 256,
                    qfunction_learning_rate_ = 1.0e-3,
                    policy_learning_rate_    = 1.0e-3,
                    training_discount_       = 0.99,
                    reward_scale_            = 5.0,#20.0,
                    soft_target_tau_ 	     = 0.01,
                    target_update_period_ 	 = 1
                ):

        # Initialize Networks
        def qfunction_approximator():
            return MultiLayerPerceptron ( \
                                            # Input Dimension
                                            # Observation Dimension + Action Dimension
                                            input_channels_     = observation_channels_ + action_channels_,
                                            # Output Dimension
                                            # Scalar Functions Required !!
                                            output_channels_    = 1,
                                            # Hidden Layers
                                            hidden_channels_    = [256, 256],
                                            # Hidden Activation
                                            hidden_activation_  = nn.ReLU,
                                            # Output Activation
                                            output_activation_  = nn.Identity
                                        )
        
        def vfunction_approximator():
            return MultiLayerPerceptron ( \
                                            # Input Dimension
                                            # Observation Dimension + Action Dimension
                                            input_channels_     = observation_channels_,
                                            # Output Dimension
                                            # Scalar Functions Required !!
                                            output_channels_    = 1,
                                            # Hidden Layers
                                            hidden_channels_    = [256, 256],
                                            # Hidden Activation
                                            hidden_activation_  = nn.ReLU,
                                            # Output Activation
                                            output_activation_  = nn.Identity
                                        )
        
        def policy_approximator():
            return TanhGaussianPolicy   ( \
                                            # Input Dimension
                                            # Observation Dimension
                                            input_channels_     = observation_channels_,
                                            # Output Dimension
                                            # Action Dimension
                                            output_channels_    = action_channels_,
                                            # Hidden Layers
                                            hidden_channels_    = [256, 256],
                                            # Hidden Activation
                                            hidden_activation_  = nn.ReLU,
                                            # Policy Bounds
                                            policy_bounds_      = action_bounds_
                                        )

        self.first_qfunction_approximator   = qfunction_approximator()
        self.first_qfunction_target         = qfunction_approximator()
        
        self.second_qfunction_approximator  = qfunction_approximator()
        self.second_qfunction_target        = qfunction_approximator()

        self.policy_approximator            = policy_approximator()


        self.value_network = vfunction_approximator()
        self.value_target_network = vfunction_approximator()
        self.value_target_network.load_state_dict(self.value_network.state_dict())
        self.value_target_network.eval()

        # Alpha Entropy
        self.target_entropy = -action_channels_
        self.alpha_entropy  = torch.zeros(1, requires_grad=True)

        self.alpha = 1

        # Initialize Optimizers
        self.first_qfunction_optimizer  = torch.optim.Adam(self.first_qfunction_approximator .parameters(), lr = qfunction_learning_rate_)
        self.second_qfunction_optimizer = torch.optim.Adam(self.second_qfunction_approximator.parameters(), lr = qfunction_learning_rate_)
        self.policy_optimizer           = torch.optim.Adam(self.policy_approximator          .parameters(), lr = policy_learning_rate_   )
        self.alpha_entropy_optimizer    = torch.optim.Adam([self.alpha_entropy],                            lr = policy_learning_rate_   )
        self.value_opt = torch.optim.Adam(self.value_network.parameters(), lr=qfunction_learning_rate_)

        # Losses
        self.qfuction_criterion = nn.MSELoss(reduction="mean")
        self.value_loss = nn.MSELoss(reduction="mean")

        # Replay Buffer
        self.replay_buffer = ReplayBuffer()

        # Keep Track of Input Params
        self.training_step_number   = 0
        self.batch_size             = batch_size_
        self.training_discount      = training_discount_
        self.reward_scale           = reward_scale_
        self.soft_target_tau        = soft_target_tau_
        self.target_update_period   = target_update_period_

    def store   (
                    self,
                    data_
                ):
        
        for key, value in data_.items():
            if isinstance(value, np.ndarray):
                data_[key] = torch.from_numpy(value).type(torch.float)
            elif isinstance(value, int):
                data_[key] = torch.Tensor([value]).type(torch.int)
            elif isinstance(value, float):
                data_[key] = torch.Tensor([value]).type(torch.float)

        self.replay_buffer.add(data_)

    def action  (
                    self,
                    observation_
                ):
        
        # Convert Observation to Torch Tensor
        observation = torch.from_numpy(observation_).type(torch.float).unsqueeze(0)

        # Evaluate Current Action Distribution
        action_distribution = self.policy_approximator(observation)

        # Resampling & Log Probability Evaluation
        action, _ = action_distribution.sample()

        return action.detach().squeeze(0).cpu().numpy()

    def train   (
                    self
                ):
        
        if len(self.replay_buffer) < self.batch_size:
            return
        
        # Sample Data From Replay Buffer
        data   = {}
        sample = self.replay_buffer.sample(self.batch_size)

        for item in sample:
            for key, value in item.items():
                if key in data.keys():
                    data[key] = torch.cat((data[key], value.unsqueeze(0)), dim=0)
                else:
                    data[key] = value.unsqueeze(0)

        # Evaluate Losses
        policy_loss,                    \
            value_loss,                 \
                first_qfunction_loss,   \
                    second_qfunction_loss = self.loss(data)
        
        print("Policy Loss: ", policy_loss)
        print("Value Loss: ", value_loss)
        print("Q1 Loss: ", first_qfunction_loss)
        print("Q2 Loss: ", second_qfunction_loss)
        
        # Refresh Training Step Number
        self.training_step_number = self.training_step_number + 1

        # Perform A Training Step
        # Train Alpha Entropy
        self.value_opt.zero_grad   ()
        value_loss.backward                      ()
        self.value_opt.step        ()

        # Train Policy Approximator
        self.policy_optimizer.zero_grad          ()
        policy_loss.backward                     ()
        self.policy_optimizer.step               ()

        # Train First QFunction Approximator
        self.first_qfunction_optimizer.zero_grad ()
        first_qfunction_loss.backward            ()
        self.first_qfunction_optimizer.step      ()

        # Train Second QFunction Approximator
        self.second_qfunction_optimizer.zero_grad()
        second_qfunction_loss.backward           ()
        self.second_qfunction_optimizer.step     ()

        for target_param, local_param in zip(self.value_target_network.parameters(), self.value_network.parameters()):
            target_param.data.copy_(self.soft_target_tau * local_param.data + (1 - self.soft_target_tau) * target_param.data)

        # if self.training_step_number % self.target_update_period == 0:
        #     with torch.no_grad():
        #         for target_parameter, approx_parameter in zip   ( \
        #                                                             self.first_qfunction_target      .parameters(),
        #                                                             self.first_qfunction_approximator.parameters()
        #                                                         ):
        #             target_parameter.data.copy_ ( \
        #                                             target_parameter.data*(1.0 - self.soft_target_tau) +
        #                                             approx_parameter.data*(      self.soft_target_tau)
        #                                         )

        #         for target_parameter, approx_parameter in zip   ( \
        #                                                             self.second_qfunction_target      .parameters(),
        #                                                             self.second_qfunction_approximator.parameters()
        #                                                         ):
        #             target_parameter.data.copy_ ( \
        #                                             target_parameter.data*(1.0 - self.soft_target_tau) +
        #                                             approx_parameter.data*(      self.soft_target_tau)
        #                                         )

    def loss    (
                    self,
                    data_
                ):

        # Policy Loss
        # Alpha Entropy Loss
        # Evaluate Current Action Distribution
        current_action_distribution = self.policy_approximator(data_["observation"])

        # Resampling & Log Probability Evaluation
        current_action_new, current_logprob_new = current_action_distribution.sample()

        # Evaluate Alpha Entropy Loss
        # alpha_loss = (-self.alpha_entropy*(current_logprob_new + self.target_entropy).detach()).mean()

        q1 = self.first_qfunction_approximator(torch.cat((data_["observation"], current_action_new), dim=1))
        q2 = self.second_qfunction_approximator(torch.cat((data_["observation"], current_action_new), dim=1))
        q = torch.min(q1, q2)
        target_value = q.detach() - self.alpha * current_logprob_new.detach()

        value = self.value_network(data_["observation"])
        value_loss = self.value_loss(value, target_value)

        # Calculating the Q-Value target
        with torch.no_grad():
            target_q = self.reward_scale * data_["reward"] + \
                        self.training_discount * self.value_target_network(data_["next_observation"]) * (1 - data_["terminal"])
            
        q1 = self.first_qfunction_approximator(torch.cat((data_["observation"], data_["action"]), dim=1))
        q2 = self.second_qfunction_approximator(torch.cat((data_["observation"], data_["action"]), dim=1))
        first_qfunction_loss = self.qfuction_criterion(q1, target_q)
        second_qfunction_loss = self.qfuction_criterion(q2, target_q)

        policy_loss = (self.alpha * current_logprob_new - q).mean()

        # Evaluate Policy Loss
        # policy_loss =   ( \
        #                     self.alpha_entropy.exp()*current_logprob_new -
        #                     torch.min   ( \
        #                                     self.first_qfunction_approximator (torch.cat((data_["observation"], current_action_new), dim=1)),
        #                                     self.second_qfunction_approximator(torch.cat((data_["observation"], current_action_new), dim=1))
        #                                 )
        #                 ).mean()

        # # Q Function Loss
        # # Evaluate Next Action Distribution
        # next_action_distribution = self.policy_approximator(data_["next_observation"])

        # # Resampling & Log Probability Evaluation
        # next_action_new, next_logprob_new = next_action_distribution.sample()

        # # Evaluate Q Functions Prediction
        # first_qfunction_approximator_prediction  = self.first_qfunction_approximator (torch.cat((data_["observation"], data_["action"]), dim=1))
        # second_qfunction_approximator_prediction = self.second_qfunction_approximator(torch.cat((data_["observation"], data_["action"]), dim=1))

        # # Evaluate Q Functions Target Prediction
        # first_qfunction_target_prediction  = self.first_qfunction_target (torch.cat((data_["next_observation"], next_action_new), dim=1))
        # second_qfunction_target_prediction = self.second_qfunction_target(torch.cat((data_["next_observation"], next_action_new), dim=1))

        # # Evaluate Q Functions Target
        # q_function_target = (  \
        #                         self.reward_scale*data_["reward"] + 
        #                         (1.0 - data_["terminal"])*self.training_discount
        #                     )* \
        #                     (  \
        #                         torch.min(first_qfunction_target_prediction, second_qfunction_target_prediction) -
        #                         self.alpha_entropy.exp()*next_logprob_new
        #                     )

        # # Evaluate Q Functions Losses
        # first_qfunction_loss  = self.qfuction_criterion(first_qfunction_approximator_prediction,  q_function_target.detach())
        # second_qfunction_loss = self.qfuction_criterion(second_qfunction_approximator_prediction, q_function_target.detach())

        return policy_loss, value_loss, first_qfunction_loss, second_qfunction_loss
