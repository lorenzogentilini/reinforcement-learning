import os
import json
import copy
import pygame
import numpy             as np
import matplotlib.pyplot as plt

from utils             import AverageMeter
from scipy.interpolate import splprep, splev
from registry          import environments

class Track:
    def __init__(self, name_, width_ = 10.0):
        # Load All Available Circuits
        data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "circuits.json")
        with open(data_path, "r") as file:
            circuits_data = json.load(file)

        coordinates     = np.array(circuits_data[name_]["coordinates"], dtype=np.float64)
        coordinates     = self.poject_coordinates(coordinates)
        self.centerline = self.resample(coordinates)

        self.width = width_
        self.nn    = len(self.centerline)

        self.tangents  = np.roll(self.centerline, -1, axis=0) - np.roll(self.centerline, 1, axis=0)
        self.tangents /= np.linalg.norm(self.tangents, axis=1, keepdims=True) + 1e-8
        self.normals   = np.stack([-self.tangents[:, 1], self.tangents[:, 0]], axis=1)

        self.left_boundary  = self.centerline + self.normals*(self.width/2.0)
        self.right_boundary = self.centerline - self.normals*(self.width/2.0)

        segments_lengths       = np.linalg.norm(np.roll(self.centerline, 1, axis=0) - self.centerline, axis=1)
        self.cumulative_length = np.concatenate([[0.0], np.cumsum(segments_lengths)])[:-1]
        self.total_length      = segments_lengths.sum()
        self.track_segments    = np.concatenate([
            np.stack([self.left_boundary,  np.roll(self.left_boundary,  -1, axis=0)], axis=1),
            np.stack([self.right_boundary, np.roll(self.right_boundary, -1, axis=0)], axis=1)
        ], axis=0)

    def start_pose(self):
        first_point  = self.centerline[0]
        second_point = self.centerline[1]
        heading      = np.arctan2(second_point[1] - first_point[1], second_point[0] - first_point[0])
        return np.array([first_point[0], first_point[1], heading])

    def poject_coordinates(self, coordinates_):
        # Mean Earth Radius
        R = 6371000.0

        return np.stack([
                np.radians(coordinates_[:,0] - coordinates_[:,0].mean())*R*np.cos(np.radians(coordinates_[:,1].mean())),
                np.radians(coordinates_[:,1] - coordinates_[:,1].mean())*R
            ], axis=1)

    def resample(self, points_, samples_ = 2000):
        # Fit a BSpline Curve
        coefficients, _ = splprep([points_[:, 0], points_[:, 1]], k=3, per=np.allclose(points_[0], points_[-1], atol=1e-3))
    
        # Densely Resample Curve
        x, y = splev(np.linspace(0.0, 1.0, samples_), coefficients)

        return np.column_stack([x, y])

    def nearest_index(self, point_):
        return int(np.argmin(np.linalg.norm(self.centerline - point_[None, :], axis=1)))

    def progress(self, point_):
        return self.cumulative_length[self.nearest_index(point_)]

    def offset(self, point_):
        index = self.nearest_index(point_)
        delta = point_ - self.centerline[index]
        return float(np.dot(delta, self.normals[index]))

    def raycast(self, origin_, heading_, rays_ = 50, fov_ = np.pi, range_ = 30.0):
        angles  = heading_ + np.linspace(-0.5*fov_, 0.5*fov_, rays_)
        returns = np.full(rays_, range_, dtype=np.float32)

        segment           = self.track_segments[:, 0, :]
        segment_direction = self.track_segments[:, 1, :] - segment

        for ii, angle in enumerate(angles):
            # If the Ray Intersect a Segment Then
            # origin + rho_ray*ray_direction = segment + rho_segment*segment_direction
            # rho_ray     = cross(segment - origin, segment_direction) / cross(ray_direction, segment_direction)
            # rho_segment = cross(segment - origin, ray_direction)     / cross(ray_direction, segment_direction)

            denominator   = np.cos(angle)*segment_direction[:, 1] - np.sin(angle)*segment_direction[:, 0]
            valid_entries = np.abs(denominator) > 1e-9

            rho_ray     = np.full(len(segment), np.inf)
            rho_segment = np.full(len(segment), np.inf)

            delta                      = segment - origin_
            rho_ray    [valid_entries] = (delta[valid_entries, 0]*segment_direction[valid_entries, 1] - delta[valid_entries, 1]*segment_direction[valid_entries, 0]) / denominator[valid_entries]
            rho_segment[valid_entries] = (delta[valid_entries, 0]*np.sin(angle) - delta[valid_entries, 1]*np.cos(angle)) / denominator[valid_entries]

            hit = valid_entries & (rho_ray >= 0) & (rho_ray <= range_) & (rho_segment >= 0) & (rho_segment <= 1)
        
            if np.any(hit):
                returns[ii] = float(np.min(rho_ray[hit]))

        return returns

@environments.add
class RaceCar():
    def __init__(
                    self,
                    render_mode_ = "human",
                    params_ = {
                            "dt"                : 0.05,
                            "track_width"       : 12.0,
                            "rays"              : 50,
                            "fov"               : np.pi,
                            "range"             : 80.0,
                            "speed"             : 100,
                            "acceleration"      : 10,
                            "steering"          : 0.5,
                            "wheelbase"         : 3.6,
                            "width"             : 1.9,
                            "lock_to_lock_time" : 0.5,
                            "maximum_steps"     : 2000,
                            "render_zoom"       : 4.0,
                            "render_size"       : 800,
                            "render_fps"        : 30,
                            "history"           : 1000
                        }
                ):
        
        self.name             = "RaceCar"
        self.track            = Track("silverstone", params_["track_width"])
        self.params           = params_
        self.observation_size = params_["rays"] + 2
        self.action_size      = 2
        self.action_lower     = -1.0
        self.action_upper     = +1.0
        self.state            = np.zeros((5))
        self.steps            = 0
        self.progress         = 0
        self.cumulator        = 0
        self.averager         = AverageMeter()
        self.total_rewards    = []
        self.history          = []
        self.render_mode      = render_mode_

        self.params["steering_rate"] = 2*self.params["steering"]/self.params["lock_to_lock_time"]

        # Setup Pygame Window
        if self.render_mode == "human":
            pygame.init()
            self.screen = pygame.display.set_mode((self.params["render_size"], self.params["render_size"]))
            self.clock  = pygame.time.Clock()

            pygame.display.set_caption("RaceCar")

        # Print Environment Infos
        self.info()

    def observation(self):
        # Get LiDAR Observation
        scan = self.track.raycast(
                    self.state [0:2],
                    self.state [2],
                    self.params["rays"],
                    self.params["fov"],
                    self.params["range"]
                )

        observation = np.concatenate([
                scan/self.params["range"],
                np.array([self.state[3]/self.params["speed"]]),
                np.array([self.state[4]/self.params["steering"]])
            ])

        return observation

    def reset(self):
        # Reset Averager
        self.total_rewards.append(self.averager.average)
        self.averager.reset()

        # Reset Environment
        self.steps      = 0
        self.state      = np.zeros((5))
        self.state[0:3] = self.track.start_pose()
        self.progress   = self.track.progress(self.state[0:2])
        self.cumulator  = 0
        self.history    = []

        return self.observation()

    def step(self, action_):
        # Update State
        steering_rate = np.clip(action_[0], -1.0, 1.0)*self.params["steering_rate"]
        acceleration  = np.clip(action_[1], -1.0, 1.0)*self.params["acceleration"]
 
        def model(state_, steering_rate_, acceleration_):
            return np.array([
                    state_[3]*np.cos(state_[2]),
                    state_[3]*np.sin(state_[2]),
                    state_[3]*np.tan(state_[4]) / self.params["wheelbase"],
                    acceleration_,
                    steering_rate_
                ])

        # Runge-Kutta Method
        k1 = model(self.state,                            steering_rate, acceleration)
        k2 = model(self.state + k1*self.params["dt"]*0.5, steering_rate, acceleration)
        k3 = model(self.state + k2*self.params["dt"]*0.5, steering_rate, acceleration)
        k4 = model(self.state + k3*self.params["dt"],     steering_rate, acceleration)

        self.state    = self.state + (k1 + 2*k2 + 2*k3 + k4)*self.params["dt"]/6.0
        self.state[3] = np.clip(self.state[3], -self.params["speed"],    self.params["speed"])
        self.state[4] = np.clip(self.state[4], -self.params["steering"], self.params["steering"])
        self.history.append(copy.deepcopy(self.state))

        if len(self.history) > self.params["history"]:
            self.history.pop(0)

        self.steps += 1

        # Collect Environment Data
        offset   = self.track.offset  (self.state[0:2])
        progress = self.track.progress(self.state[0:2])

        # Detect Lap Completion
        delta_progress = progress - self.progress
        self.progress  = progress

        if delta_progress > self.track.total_length/2.0:
            delta_progress -= self.track.total_length
        elif delta_progress < -self.track.total_length/2.0:
            delta_progress += self.track.total_length

            # Lap Done
            if self.cumulator > self.track.total_length/2.0:
                print("[RaceCar]: Lap Completed in", self.steps*self.params["dt"], "Seconds")

                self.steps     = 0
                self.cumulator = 0

        self.cumulator += delta_progress

        # Detect Offtrack
        is_car_offtrack = abs(offset) > (self.params["track_width"]/2.0 - self.params["width"]/2.0)

        # Compute Reward
        terminal = self.steps >= self.params["maximum_steps"]
        reward   = delta_progress - self.params["dt"] 

        if is_car_offtrack:
            reward  -= 10.0
            terminal = True

        # Update Averager
        self.averager.update(reward)

        # Render Step
        if self.render_mode == "human":
            self.render()

        return  { \
                    "next_observation": self.observation(),
                    "reward"          : reward,
                    "done"            : terminal
                }

    def plot(self, path_):
        if not os.path.exists(path_):
            os.makedirs(path_, exist_ok = True)

        plt.plot(self.total_rewards, linewidth = 2.0, color = "darkgreen")
        plt.savefig(path_ + "/rewards.png")
    
    def info(self):
        print("[RaceCar]: Environment Name\t",       self.name            )
        print("[RaceCar]: Observation Space Size\t", self.observation_size)
        print("[RaceCar]: Action Space Size\t",      self.action_size     )

    def render(self):
        surface = pygame.Surface((self.params["render_size"], self.params["render_size"]), pygame.SRCALPHA)
        surface.fill((30, 30, 30))
 
        def convert_to_screen(point_):
            return (
                int(self.params["render_size"]/2.0 + (point_[0] - self.state[0])*self.params["render_zoom"]),
                int(self.params["render_size"]/2.0 - (point_[1] - self.state[1])*self.params["render_zoom"])
            )
 
        left_points  = [convert_to_screen(point) for point in self.track.left_boundary ]
        right_points = [convert_to_screen(point) for point in self.track.right_boundary]
        centroid     = self.track.centerline.mean(axis=0)

        outer_points, inner_points = \
            (left_points, right_points) \
                if np.mean(np.linalg.norm(self.track.left_boundary - centroid, axis=1)) > np.mean(np.linalg.norm(self.track.right_boundary - centroid, axis=1)) \
                else (right_points, left_points)

        def draw_striped_boundary(surface_, boundary_, stripe_length_ = 5.0, colors_ = [(200, 200, 0), (220, 30, 30)], width_ = 2):
            next_points  = np.roll(boundary_, -1, axis=0)
            lengths      = np.linalg.norm(next_points - boundary_, axis=1)
            cumulative   = np.concatenate([[0.0], np.cumsum(lengths)])[:-1]
            stripe_index = (cumulative // stripe_length_).astype(int)

            for ii in range(len(boundary_)):
                index = (ii + 1) % len(boundary_)
                color = colors_[0] if stripe_index[index] % 2 == 0 else colors_[1]
                pygame.draw.line(surface_, color, convert_to_screen(boundary_[ii]), convert_to_screen(boundary_[index]), width_)
 
        # Draw Circuit
        pygame.draw.polygon(surface, (70, 70, 70), outer_points, width=0)
        pygame.draw.polygon(surface, (30, 30, 30), inner_points, width=0)
        draw_striped_boundary(surface, self.track.left_boundary)
        draw_striped_boundary(surface, self.track.right_boundary)

        # Draw Car Point
        pygame.draw.circle(surface, (255, 0, 0), convert_to_screen(self.state[0:2]), 5)

        # Draw Car History Position
        if len(self.history) > 1:
            for ii in range(1, len(self.history)):
                parameter = min(abs(self.history[ii][3])/self.params["speed"], 1.0)
                color     = (int(255*parameter), 0, int(255*(1 - parameter)))

                pygame.draw.line(surface, color, convert_to_screen(self.history[ii][0:2]), convert_to_screen(self.history[ii-1][0:2]), 2)

        # Draw LiDAR Rays
        angles = self.state[2] + np.linspace(-0.5*self.params["fov"], 0.5*self.params["fov"], self.params["rays"])
        scan   = self.track.raycast(
                            self.state [0:2],
                            self.state [2],
                            self.params["rays"],
                            self.params["fov"],
                            self.params["range"]
                        )
        
        for angle, distance in zip(angles, scan):
            endpoint   = (self.state[0] + distance*np.cos(angle), self.state[1] + distance*np.sin(angle))
            startpoint = (self.state[0] + 2.0*np.cos(angle), self.state[1] + 2.0*np.sin(angle))
            pygame.draw.line(surface, (0, 255, 0, 100), convert_to_screen(startpoint), convert_to_screen(endpoint), 1)
 
        self.screen.blit(surface, (0, 0))
 
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                raise KeyboardInterrupt
            
        pygame.display.flip()
        self.clock.tick(self.params["render_fps"])
 
    def close(self):
        pygame.quit()
