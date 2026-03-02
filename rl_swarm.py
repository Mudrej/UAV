import random
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from typing import List, Tuple
import torch
from torch import optim

from uav_controller import UAVController
from rl_uav import UnmannedAerialVehicle, UAVEnvironment, RLAgent

class UAVSimulation:
    """
    Класс для симуляции полета группы БАС
    """
    
    def __init__(self, n_uavs: int = 6, target_point: Tuple[float, float, float] = (55.8, 37.7, 500)):
        self.n_uavs = n_uavs
        self.target_point = target_point
        self.uavs = []
        self.controller = None
        
        # Создаем БАС
        self._create_uavs(n_uavs)
        
        # Создаем контроллер
        self.controller = UAVController(n_uavs, target_point)
        
        # История для визуализации
        self.history = [[] for _ in range(n_uavs)]
        
    def _create_uavs(self, n_uavs: int = 6):
        """Создание 6 объектов БАС с разными начальными параметрами"""
        
        # Центр начального расположения
        center_lat, center_lon, center_alt = 55.75, 37.6, 800
        
        for i in range(n_uavs):
            # Случайное смещение от центра
            lat_offset = random.uniform(-0.0001, 0.0001)
            lon_offset = random.uniform(-0.0001, 0.0001)
            alt_offset = random.uniform(-5, 5)

            # Случайная начальная ориентация
            yaw = random.uniform(44, 45)
            pitch = random.uniform(-1, 1)
            
            # Случайная начальная скорость в допустимом диапазоне
            speed = random.uniform(174, 176)
            
            # Создаем БАС
            uav = UnmannedAerialVehicle(
                initial_latitude = center_lat + lat_offset,
                initial_longitude = center_lon + lon_offset,
                initial_yaw = yaw,
                initial_pitch = pitch,
                initial_speed = speed
            )
            
            self.uavs.append(uav)

    def get_uavs_states(self) -> List[dict]:
        """Получение текущих состояний всех БАС"""

        states = []
        for uav in self.uavs:
            state = uav.get_state()
            states.append({
                'latitude': state.latitude,
                'longitude': state.longitude,
                'yaw': state.yaw,
                'pitch': state.pitch,
                'speed': state.speed
            })
        return states
    
    def run_simulation_step(self, train: bool = True):
        """
        Выполнение одного шага симуляции
        Args:
            train: если True, выполняет шаг обучения
        """

        # Получаем текущие состояния
        states = self.get_uavs_states()
        
        # Получаем команды от нейронных сетей
        commands = self.controller.get_commands(states)
        
        # Применяем команды к каждому БАС
        for i, (uav, command) in enumerate(zip(self.uavs, commands)):
            yaw_change, pitch_change, speed_change = command
            uav.apply_command(yaw_change, pitch_change, speed_change)
        
        # Выполняем шаг полета
        for uav in self.uavs:
            uav.step()
        
        # Сохраняем в историю
        for i, uav in enumerate(self.uavs):
            state = uav.get_state()
            self.history[i].append((state.latitude, state.longitude, state.altitude))
        
        # Обучаем нейронные сети
        if train:
            new_states = self.get_uavs_states()
            loss_components = self.controller.train_step(new_states, commands)
            return loss_components
        
        return None
    
    def run_simulation(self, n_steps: int = 100, train: bool = True):
        """
        Запуск симуляции на несколько шагов
        Args:
            n_steps: количество шагов
            train: обучать ли нейронные сети
        """

        print(f"Запуск симуляции на {n_steps} шагов...")
        print(f"Целевая точка: широта = {self.target_point[0]:.4f}, "
              f"долгота = {self.target_point[1]:.4f}, высота = {self.target_point[2]}м")
        print("-" * 60)
        
        for step in range(n_steps):
            loss = self.run_simulation_step(train)
            
            if train and step % 10 == 0:
                print(f"Шаг {step}: Total Loss = {loss['total_loss']:.4f}, "
                      f"Formation Loss = {loss['formation_loss']:.4f}, "
                      f"Target Loss = {loss['target_loss']:.4f}")
        
        print("-" * 60)
        print("Симуляция завершена!")
    
    def visualize_3d(self, step: int = -1):
        """
        3D визуализация текущего положения БАС
        Args:
            step: шаг для визуализации (-1 для последнего шага)
        """

        fig = plt.figure(figsize = (12, 8))
        ax = fig.add_subplot(111, projection = '3d')
        
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']
        
        # Отображаем траектории
        for i in range(self.n_uavs):
            if len(self.history[i]) > 0:
                positions = self.history[i]
                lats, lons, alts = zip(*positions)
                
                # Преобразуем в локальные координаты для лучшего отображения
                center_lat, center_lon = positions[0][0], positions[0][1]
                x = [(lon - center_lon) * 111000 * math.cos(math.radians(lat)) 
                     for lat, lon in zip(lats, lons)]
                y = [(lat - center_lat) * 111000 for lat in lats]
                z = alts
                
                ax.plot(x, y, z, color = colors[i], alpha = 0.5, linewidth = 1, 
                       label = f'UAV {i+1}')
                ax.scatter(x[-1:], y[-1:], z[-1:], color = colors[i], s = 50)
        
        # Отображаем целевую точку
        target_lat, target_lon, target_alt = self.target_point
        if len(self.history[0]) > 0:
            center_lat, center_lon = self.history[0][0][0], self.history[0][0][1]
            target_x = (target_lon - center_lon) * 111000 * math.cos(math.radians(target_lat))
            target_y = (target_lat - center_lat) * 111000
            ax.scatter([target_x], [target_y], [target_alt], 
                      color = 'black', s = 200, marker = '*', label = 'Цель')
        
        ax.set_xlabel('Восток-Запад (м)')
        ax.set_ylabel('Север-Юг (м)')
        ax.set_zlabel('Высота (м)')
        ax.set_title('Траектории полета БАС')
        ax.legend()
        
        plt.tight_layout()
        plt.show()
    
    def print_formation_info(self):
        """Вывод информации о текущей формации"""

        states = self.get_uavs_states()
        positions = []
        
        # Преобразуем координаты в метры для расчета расстояний
        for state in states:
            lat_m = state['latitude'] * 111000
            lon_m = state['longitude'] * 111000 * math.cos(math.radians(state['latitude']))
            positions.append((lat_m, lon_m, state['altitude']))
        
        print("\n" + "="*60)
        print("ИНФОРМАЦИЯ О ФОРМАЦИИ")
        print("="*60)
        
        for i in range(self.n_uavs):
            distances = []
            for j in range(self.n_uavs):
                if i != j:
                    dist = math.sqrt(
                        (positions[i][0] - positions[j][0])**2 +
                        (positions[i][1] - positions[j][1])**2 +
                        (positions[i][2] - positions[j][2])**2
                    )
                    distances.append((j, dist))
            
            distances.sort(key = lambda x: x[1])
            
            # Определяем соседей в допустимом диапазоне
            neighbors = [j for j, dist in distances if 20 <= dist <= 30]
            
            print(f"\nБАС {i+1}:")
            print(f"  Позиция: ({states[i]['latitude']:.6f}, {states[i]['longitude']:.6f}, "
                  f"{states[i]['altitude']:.1f})")
            print(f"  Количество соседей: {len(neighbors)} из {self.n_uavs-1}")
            print(f"  Расстояния до ближайших:")
            for j, dist in distances[:5]:
                status = "✓" if 20 <= dist <= 30 else "✗"
                print(f"    до БАС {j+1}: {dist:.2f} м {status}")
        
        # Информация о цели
        print("\n" + "="*60)
        print("ИНФОРМАЦИЯ О ЦЕЛИ")
        print("="*60)
        for i in range(self.n_uavs):
            dist_to_target = math.sqrt(
                (positions[i][0] - self.target_point[0]*111000)**2 +
                (positions[i][1] - self.target_point[1]*111000 *
                 math.cos(math.radians(states[i]['latitude'])))**2 +
                (positions[i][2] - self.target_point[2])**2
            )
            print(f"БАС {i+1}: расстояние до цели {dist_to_target:.2f} м")

def main_rl():
    print("ОБУЧЕНИЕ БЕЗ ВЫСОТЫ")
    n_uavs = 6
    target = (55.8, 37.7)  # без высоты
    env = UAVEnvironment(n_uavs=n_uavs, target_point=target, max_steps=150)
    agents = [RLAgent(i) for i in range(n_uavs)]
    best_reward = -float('inf')
    best_state = None

    for episode in range(100):
        states = env.reset()
        episode_rewards = [[] for _ in range(n_uavs)]

        while True:
            positions_m = [[s['latitude']*111000, s['longitude']*111000*math.cos(math.radians(s['latitude']))] for s in states]
            actions = []
            log_probs = []

            for i, agent in enumerate(agents):
                # Поиск ближайших соседей
                dists = [(math.hypot(positions_m[i][0]-positions_m[j][0], positions_m[i][1]-positions_m[j][1]), j) 
                         for j in range(n_uavs) if i != j]
                dists.sort()
                
                # Подготовка данных о соседях (5 признаков на соседа)
                neighbors = []
                mask = []
                for k, (_, j) in enumerate(dists[:5]):
                    s = states[j]
                    # Для каждого соседа передаем 5 признаков:
                    # [latitude, longitude, pitch, yaw, speed]
                    neighbors.append([
                        s['latitude'], 
                        s['longitude'], 
                        s['pitch'], 
                        s['yaw'],
                        s['speed']  # Добавляем speed
                    ])
                    mask.append(1.0)
                
                # Дополняем до 5 соседей нулями
                while len(neighbors) < 5:
                    neighbors.append([0.0] * 5)  # 5 признаков
                    mask.append(0.0)

                # Собственное состояние (5 признаков)
                own = torch.tensor([
                    states[i]['latitude'], 
                    states[i]['longitude'], 
                    states[i]['pitch'], 
                    states[i]['yaw'], 
                    states[i]['speed']
                ], dtype=torch.float32)
                
                # Цель (2 признака)
                target_t = torch.tensor(target, dtype=torch.float32)
                
                # Получаем действие
                action, log_prob = agent.get_action(
                    own.unsqueeze(0), 
                    target_t.unsqueeze(0),
                    torch.tensor(neighbors, dtype=torch.float32).unsqueeze(0),
                    torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
                )
                actions.append(action)
                log_probs.append(log_prob)

            next_states, rewards, done, _ = env.step(actions)
            for i, r in enumerate(rewards):
                agents[i].store_transition(log_probs[i], r)
                episode_rewards[i].append(r)
            states = next_states
            if done:
                break

        total_rew = [sum(r) for r in episode_rewards]
        print(f"Episode {episode}: {total_rew}")
        for a in agents:
            a.finish_episode()

        best_idx = np.argmax(total_rew)
        if total_rew[best_idx] > best_reward:
            best_reward = total_rew[best_idx]
            best_state = agents[best_idx].policy.state_dict()

    torch.save(best_state, "best_uav_rl_flat.pth")


if __name__ == "__main__":
    main_rl()