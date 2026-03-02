import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
from typing import List, Tuple


class UAVNeuralNetwork(nn.Module):
    def __init__(self, max_neighbors: int = 5):
        super().__init__()
        self.max_neighbors = max_neighbors
        self.input_size = 3 + 5 * max_neighbors + max_neighbors  # 3 + 25 + 5 = 33
        self.output_size = 3

        # Архитектура
        self.fc1 = nn.Linear(self.input_size, 64)
        self.fc2 = nn.Linear(64, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 32)
        self.fc5 = nn.Linear(32, 3)  # можно убрать fc5, если fc4 -> 3

        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

        self.apply(self._init_weights)


        self.pitch_scale = 20.0
        self.speed_scale = 25.0
        self.speed_mean = 175.0
        self.dist_scale = 10000.0

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def _calculate_target_info(self, own_lat, own_lon, target_lat, target_lon):
        R = 6371000
        own_lat_rad = torch.deg2rad(own_lat)
        own_lon_rad = torch.deg2rad(own_lon)
        target_lat_rad = torch.deg2rad(target_lat)
        target_lon_rad = torch.deg2rad(target_lon)

        dlat = target_lat_rad - own_lat_rad
        dlon = target_lon_rad - own_lon_rad
        a = torch.sin(dlat/2)**2 + torch.cos(own_lat_rad) * torch.cos(target_lat_rad) * torch.sin(dlon/2)**2
        c = 2 * torch.atan2(torch.sqrt(a), torch.sqrt(1-a))
        horiz_dist = R * c

        y = torch.sin(dlon) * torch.cos(target_lat_rad)
        x = torch.cos(own_lat_rad) * torch.sin(target_lat_rad) - \
            torch.sin(own_lat_rad) * torch.cos(target_lat_rad) * torch.cos(dlon)
        azimuth = torch.atan2(y, x)
        return horiz_dist, azimuth

    def forward(self, own_state, target_point, neighbors_states, neighbors_mask):
        batch_size = own_state.shape[0]
        device = own_state.device

        # --- ИНФОРМАЦИЯ О ЦЕЛИ (относительно текущего направления) ---
        own_lat = own_state[:, 0:1]  # всё ещё нужны для вычислений
        own_lon = own_state[:, 1:2]
        own_yaw = own_state[:, 3:4]  # для направления

        target_lat = target_point[:, 0:1]
        target_lon = target_point[:, 1:2]

        # Вычисляем расстояние и азимут до цели
        R = 6371000
        own_lat_rad = torch.deg2rad(own_lat)
        own_lon_rad = torch.deg2rad(own_lon)
        target_lat_rad = torch.deg2rad(target_lat)
        target_lon_rad = torch.deg2rad(target_lon)

        dlat = target_lat_rad - own_lat_rad
        dlon = target_lon_rad - own_lon_rad
        a = torch.sin(dlat/2)**2 + torch.cos(own_lat_rad) * torch.cos(target_lat_rad) * torch.sin(dlon/2)**2
        c = 2 * torch.atan2(torch.sqrt(a), torch.sqrt(1-a))
        horiz_dist = R * c

        y = torch.sin(dlon) * torch.cos(target_lat_rad)
        x = torch.cos(own_lat_rad) * torch.sin(target_lat_rad) - \
            torch.sin(own_lat_rad) * torch.cos(target_lat_rad) * torch.cos(dlon)
        azimuth = torch.atan2(y, x)

        own_yaw_rad = torch.deg2rad(own_yaw)
        rel_angle_to_target = azimuth - own_yaw_rad
        rel_angle_to_target = torch.atan2(torch.sin(rel_angle_to_target), torch.cos(rel_angle_to_target))

        # Нормализация
        dist_to_target_norm = horiz_dist / 10000.0  # до 10 км
        sin_dir = torch.sin(rel_angle_to_target)
        cos_dir = torch.cos(rel_angle_to_target)

        target_info = torch.cat([dist_to_target_norm, sin_dir, cos_dir], dim=1)  # [B, 3]

        # --- СОСЕДИ: уже переданы как относительные признаки ---
        # neighbors_states: [B, max_neighbors, 5]
        #   [0]: dist_norm
        #   [1]: sin_dir
        #   [2]: cos_dir
        #   [3]: rel_pitch_norm
        #   [4]: rel_yaw_norm
        flat_neighbors = neighbors_states.reshape(batch_size, -1)  # [B, 25]

        # --- Маска ---
        mask_flat = neighbors_mask  # [B, 5]

        # --- Объединение ---
        x = torch.cat([
            target_info,         # [B, 3]
            flat_neighbors,      # [B, 25]
            mask_flat            # [B, 5]
        ], dim=1)  # Итого: [B, 33]

        # --- Прямой проход ---
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.tanh(self.fc4(x))  # можно оставить tanh на последнем слое

        yaw_change = x[:, 0] * 3.0
        pitch_change = x[:, 1] * 3.0
        speed_change = x[:, 2] * 5.0

        return torch.stack([yaw_change, pitch_change, speed_change], dim=1)



class FormationLoss(nn.Module):
    def __init__(self, target_distance: float = 25.0):
        super().__init__()
        self.target_distance = target_distance

    def forward(self, uavs_positions, target_point, commands=None):
        device = uavs_positions.device if isinstance(uavs_positions, torch.Tensor) else 'cpu'
        uavs_positions = torch.tensor(uavs_positions, dtype=torch.float32, device=device)
        target_point = torch.tensor(target_point, dtype=torch.float32, device=device)

        n_uavs = uavs_positions.shape[0]
        formation_loss = 0.0
        for i in range(n_uavs):
            distances = torch.norm(uavs_positions[i] - uavs_positions, dim=1)
            distances = distances[torch.arange(n_uavs) != i]
            for d in distances:
                if d < 20 or d > 30:
                    formation_loss += (min(abs(d - 20), abs(d - 30)) / 10) ** 2
        formation_loss /= n_uavs

        target_distances = torch.norm(uavs_positions - target_point.unsqueeze(0), dim=1)
        target_loss = torch.mean(target_distances) / 100.0
        command_loss = 0.1 * torch.mean(torch.abs(commands)) if commands is not None else 0.0

        total_loss = formation_loss + target_loss + command_loss
        return total_loss, {'formation': formation_loss.item(), 'target': target_loss.item(), 'total': total_loss.item()}


class UAVController:
    def __init__(self, n_uavs, target_point, max_neighbors=5):
        self.n_uavs = n_uavs
        self.target_point = target_point[:2]  # (lat, lon)
        self.max_neighbors = max_neighbors
        self.networks = [UAVNeuralNetwork(max_neighbors) for _ in range(n_uavs)]
        self.optimizers = [optim.Adam(net.parameters(), lr=0.001) for net in self.networks]
        self.loss_fn = FormationLoss()

    def get_commands(self, states):
        positions_m = torch.tensor([[s['latitude']*111000, s['longitude']*111000*math.cos(math.radians(s['latitude']))] for s in states])
        commands = []
        for i in range(self.n_uavs):
            neighbors, mask = self._get_neighbors(i, positions_m, states)
            own = torch.tensor([states[i]['latitude'], states[i]['longitude'], states[i]['pitch'], states[i]['yaw'], states[i]['speed']], dtype=torch.float32)
            target = torch.tensor(self.target_point, dtype=torch.float32)
            with torch.no_grad():
                cmd = self.networks[i](own.unsqueeze(0), target.unsqueeze(0), neighbors.unsqueeze(0), mask.unsqueeze(0))
                commands.append(cmd.squeeze().tolist())
        return commands

    def _get_neighbors(self, uav_idx: int, positions_m: torch.Tensor, uavs_states: List[dict]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Получение информации о соседях для БАС uav_idx"""
        n_uavs = len(uavs_states)
        neighbors = torch.zeros(self.max_neighbors, 5, dtype=torch.float32)  # [5, 5] - 5 соседей по 5 признаков
        mask = torch.zeros(self.max_neighbors, dtype=torch.float32)

        current_pos = positions_m[uav_idx]
        own_state = uavs_states[uav_idx]

        # Собираем информацию о всех других БАС
        data = []
        for j in range(n_uavs):
            if j == uav_idx:
                continue
            other_state = uavs_states[j]
            other_pos = positions_m[j]

            # Расстояние между БАС
            dx = other_pos[0] - current_pos[0]
            dy = other_pos[1] - current_pos[1]
            distance = math.sqrt(dx*dx + dy*dy)
            
            # Относительный угол
            dx = other_pos[0] - current_pos[0]
            dy = other_pos[1] - current_pos[1]
            abs_angle = math.atan2(dy, dx)
            own_yaw_rad = math.radians(own_state['yaw'])
            rel_angle = abs_angle - own_yaw_rad
            rel_angle = math.atan2(math.sin(rel_angle), math.cos(rel_angle))
            
            # Относительные pitch и yaw
            rel_pitch = other_state['pitch'] - own_state['pitch']
            rel_yaw = (other_state['yaw'] - own_state['yaw']) % 360
            if rel_yaw > 180:
                rel_yaw -= 360
                
            # Относительная скорость
            rel_speed = other_state['speed'] - own_state['speed']

            data.append((distance, rel_angle, rel_pitch, rel_yaw, rel_speed, j))

        # Сортируем по расстоянию
        data.sort(key=lambda x: x[0])

        # Берем до max_neighbors ближайших соседей
        for k, (dist, rel_angle, rel_pitch, rel_yaw, rel_speed, j) in enumerate(data[:self.max_neighbors]):
            # Нормализуем признаки
            dist_norm = dist / 1000.0  # в км
            sin_dir = math.sin(rel_angle)
            cos_dir = math.cos(rel_angle)
            rel_pitch_norm = rel_pitch / 20.0
            rel_yaw_norm = rel_yaw / 180.0
            rel_speed_norm = rel_speed / 25.0

            neighbors[k] = torch.tensor([
                dist_norm,
                sin_dir,
                cos_dir,
                rel_pitch_norm,
                rel_speed_norm  # Используем speed вместо yaw для 5-го признака
            ])
            mask[k] = 1.0

        return neighbors, mask


    def train_step(self, states, commands):
        pos_m = torch.tensor([[s['latitude']*111000, s['longitude']*111000*math.cos(math.radians(s['latitude']))] for s in states])
        cmd_t = torch.tensor(commands)
        loss_total = 0.0
        for i in range(self.n_uavs):
            self.optimizers[i].zero_grad()
            neighbors, mask = self._get_neighbors(i, pos_m, states)
            own = torch.tensor([states[i]['latitude'], states[i]['longitude'], states[i]['pitch'], states[i]['yaw'], states[i]['speed']])
            target = torch.tensor(self.target_point)
            out = self.networks[i](own.unsqueeze(0), target.unsqueeze(0), neighbors.unsqueeze(0), mask.unsqueeze(0))
            loss, _ = self.loss_fn(pos_m, self.target_point, cmd_t)
            loss.backward()
            self.optimizers[i].step()
            loss_total += loss.item()
        return {'total_loss': loss_total / self.n_uavs}
