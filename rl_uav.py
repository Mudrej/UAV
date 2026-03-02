from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import random
from typing import List, Tuple

from uav_controller import UAVNeuralNetwork


@dataclass
class UAVState:
    """Состояние БПЛА — без высоты"""
    latitude: float  # широта
    longitude: float  # долгота
    yaw: float  # рыскание
    pitch: float  # тангаж
    speed: float  # скорость


class UnmannedAerialVehicle:
    MIN_SPEED = 150
    MAX_SPEED = 200
    MIN_PITCH = -20
    MAX_PITCH = 20
    MAX_YAW_CHANGE = 3
    MAX_PITCH_CHANGE = 3
    MAX_SPEED_CHANGE = 5
    EARTH_RADIUS = 6371000
    TIME_STEP = 1

    def __init__(self, initial_latitude: float, initial_longitude: float,
                 initial_yaw: float = 0.0, initial_pitch: float = 0.0,
                 initial_speed: float = 175.0):
        initial_speed = max(self.MIN_SPEED, min(self.MAX_SPEED, initial_speed))
        initial_pitch = max(self.MIN_PITCH, min(self.MAX_PITCH, initial_pitch))

        self.state = UAVState(
            latitude=initial_latitude,
            longitude=initial_longitude,
            yaw=initial_yaw,
            pitch=initial_pitch,
            speed=initial_speed
        )

    def apply_command(self, yaw_change: float, pitch_change: float, speed_change: float):
        yaw_change = max(-self.MAX_YAW_CHANGE, min(self.MAX_YAW_CHANGE, yaw_change))
        pitch_change = max(-self.MAX_PITCH_CHANGE, min(self.MAX_PITCH_CHANGE, pitch_change))
        speed_change = max(-self.MAX_SPEED_CHANGE, min(self.MAX_SPEED_CHANGE, speed_change))

        new_yaw = (self.state.yaw + yaw_change) % 360
        new_pitch = self._normalize_angle(self.state.pitch + pitch_change, -90, 90)
        new_speed = max(self.MIN_SPEED, min(self.MAX_SPEED, self.state.speed + speed_change))
        new_pitch = max(self.MIN_PITCH, min(self.MAX_PITCH, new_pitch))

        self.state.yaw = new_yaw
        self.state.pitch = new_pitch
        self.state.speed = new_speed

    def step(self):
        speed_ms = self.state.speed * 1000 / 3600
        yaw_rad = math.radians(self.state.yaw)
        pitch_rad = math.radians(self.state.pitch)

        v_x = speed_ms * math.cos(pitch_rad) * math.cos(yaw_rad)
        v_y = speed_ms * math.cos(pitch_rad) * math.sin(yaw_rad)

        delta_lat = math.degrees(v_x / self.EARTH_RADIUS)
        self.state.latitude += delta_lat * self.TIME_STEP

        if abs(self.state.latitude) < 89:
            lat_rad = math.radians(self.state.latitude)
            cos_lat = math.cos(lat_rad)
            if cos_lat > 1e-12:
                delta_lon = math.degrees(v_y / (self.EARTH_RADIUS * cos_lat))
            else:
                delta_lon = 0.0
            self.state.longitude += delta_lon * self.TIME_STEP
            self.state.longitude = self._normalize_longitude(self.state.longitude)

        if self.state.latitude > 90:
            self.state.latitude = 180 - self.state.latitude
            self.state.longitude += 180
        elif self.state.latitude < -90:
            self.state.latitude = -180 - self.state.latitude
            self.state.longitude += 180
        self.state.longitude = self._normalize_longitude(self.state.longitude)

    def get_state(self) -> UAVState:
        return self.state

    def _normalize_longitude(self, lon: float) -> float:
        return ((lon + 180) % 360) - 180

    def _normalize_angle(self, angle: float, min_angle: float, max_angle: float) -> float:
        if angle < min_angle:
            return min_angle
        elif angle > max_angle:
            return max_angle
        return angle


# ================== Policy Network ==================
class PolicyNetwork(UAVNeuralNetwork):
    def __init__(self, max_neighbors: int = 5, action_std: float = 0.1):
        super().__init__(max_neighbors)
        self.action_std = action_std

    def get_action(self, own_state, target_point, neighbors_states, neighbors_mask):
        mean = self.forward(own_state, target_point, neighbors_states, neighbors_mask).squeeze(0)
        action = mean + torch.randn_like(mean) * self.action_std
        log_prob = -0.5 * (((action - mean) / self.action_std) ** 2).sum() \
                   - math.log(self.action_std) * mean.shape[0] \
                   - 0.5 * math.log(2 * math.pi) * mean.shape[0]
        return action, log_prob


# ================== RLAgent ==================
class RLAgent:
    def __init__(self, idx: int, max_neighbors: int = 5, lr: float = 1e-3, gamma: float = 0.99):
        self.idx = idx
        self.gamma = gamma
        self.policy = PolicyNetwork(max_neighbors)  # Передаем max_neighbors
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.log_probs = []
        self.rewards = []

    def store_transition(self, log_prob, reward):
        self.log_probs.append(log_prob)
        self.rewards.append(reward)

    def get_action(self, own_state, target_point, neighbors_states, neighbors_mask):
        # own_state: [1, 5] - [lat, lon, pitch, yaw, speed]
        # target_point: [1, 2] - [lat, lon]
        # neighbors_states: [1, 5, 5] - для каждого из 5 соседей по 5 признаков
        # neighbors_mask: [1, 5] - маска
        action, log_prob = self.policy.get_action(
            own_state, 
            target_point, 
            neighbors_states, 
            neighbors_mask
        )
        return action.detach().cpu().numpy(), log_prob

    def finish_episode(self):
        returns = []
        R = 0
        for r in reversed(self.rewards):
            R = r + self.gamma * R
            returns.insert(0, R)
        returns = torch.tensor(returns, dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-9)

        policy_loss = torch.stack([-log_prob * R for log_prob, R in zip(self.log_probs, returns)]).sum()
        
        self.optimizer.zero_grad()
        policy_loss.backward()
        self.optimizer.step()

        self.log_probs = []
        self.rewards = []


# ================== UAVEnvironment ==================
class UAVEnvironment:
    def __init__(self, n_uavs: int = 6, target_point=(55.8, 37.7), max_steps: int = 200, goal_threshold: float = 50.0):
        self.n_uavs = n_uavs
        self.target_point = target_point  # (lat, lon)
        self.max_steps = max_steps
        self.goal_threshold = goal_threshold
        self.sim = None
        self.current_step = 0
        self.reached_goal = [False] * n_uavs

    def reset(self):
        from rl_swarm import UAVSimulation
        self.sim = UAVSimulation(n_uavs=self.n_uavs, target_point=self.target_point)
        self.current_step = 0
        self.reached_goal = [False] * self.n_uavs
        return self.sim.get_uavs_states()

    def step(self, actions):
        for uav, act in zip(self.sim.uavs, actions):
            uav.apply_command(*act)
        for uav in self.sim.uavs:
            uav.step()
        self.current_step += 1
        next_states = self.sim.get_uavs_states()
        rewards = self._compute_rewards(next_states)
        done = self.current_step >= self.max_steps
        return next_states, rewards, done, {}

    def _compute_rewards(self, states):
        rewards = []
        target_lat, target_lon = self.target_point
        for i, s in enumerate(states):
            dist = haversine(s['latitude'], s['longitude'], target_lat, target_lon)
            target_reward = -(dist / 1000.0) ** 2
            bonus = 0.0
            if not self.reached_goal[i] and dist < self.goal_threshold:
                bonus = 1000.0
                self.reached_goal[i] = True
            formation_penalty = 0.0
            for j, s2 in enumerate(states):
                if i != j:
                    d = haversine(s['latitude'], s['longitude'], s2['latitude'], s2['longitude'])
                    if d < 20 or d > 30:
                        formation_penalty += (min(abs(d - 20), abs(d - 30)) / 10) ** 2
            reward = target_reward + bonus - 0.01 * formation_penalty - 0.1 * abs(s['pitch']) / 90.0
            rewards.append(reward)
        return rewards


def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c
