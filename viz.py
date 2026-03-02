import math
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def visualize_trained_rl_models(n_uavs=6, target=(55.8, 37.7, 500), model_path="best_uav_rl_flat.pth", n_steps=100):
    """
    Визуализация полёта группы БПЛА с использованием обученной RL-модели
    с относительной информацией о цели.
    """
    
    from rl_uav import PolicyNetwork
    from rl_swarm import UAVSimulation

    # Загружаем модель
    policy = PolicyNetwork()
    try:
        policy.load_state_dict(torch.load(model_path))
        policy.eval()
        print(f"✅ Модель загружена из {model_path}")
    except Exception as e:
        raise RuntimeError(f"❌ Ошибка загрузки модели: {e}")

    # Копируем одну и ту же политику для всех агентов
    agents = [policy for _ in range(n_uavs)]
    print(f"🔁 Используется одна модель для всех {n_uavs} БАС")

    # Создаём симуляцию
    sim = UAVSimulation(n_uavs=n_uavs, target_point=target)

    # Основной цикл симуляции
    for step in range(n_steps):
        states = sim.get_uavs_states()

        # Вычисляем позиции в метрах для сортировки соседей
        positions_m = []
        for s in states:
            lat = s['latitude']
            lon = s['longitude']
            x = lon * 111000 * math.cos(math.radians(lat))
            y = lat * 111000
            positions_m.append((x, y))

        actions = []
        for i in range(n_uavs):
            # Поиск ближайших соседей
            distances = []
            for j in range(n_uavs):
                if i == j:
                    continue
                dx = positions_m[i][0] - positions_m[j][0]
                dy = positions_m[i][1] - positions_m[j][1]
                dist = math.sqrt(dx*dx + dy*dy)

                distances.append((dist, j))
            distances.sort()

            max_neighbors = 5
            neighbors_states_list = []
            neighbors_mask = []

            for k in range(max_neighbors):
                if k < len(distances):
                    _, idx = distances[k]
                    ns = states[idx]
                    neighbors_states_list.append([
                        ns['latitude'],
                        ns['longitude'],
                        ns['pitch'],
                        ns['yaw']
                    ])
                    neighbors_mask.append(1.0)
                else:
                    neighbors_states_list.append([0.0] * 4)
                    neighbors_mask.append(0.0)

            # Подготовка тензоров
            own_state_tensor = torch.tensor([
                states[i]['latitude'],
                states[i]['longitude'],
                states[i]['pitch'],
                states[i]['yaw'],
                states[i]['speed']
            ], dtype=torch.float32)

            target_tensor = torch.tensor(target[:2], dtype=torch.float32)
            neighbors_tensor = torch.tensor(neighbors_states_list, dtype=torch.float32)
            mask_tensor = torch.tensor(neighbors_mask, dtype=torch.float32)

            # Получаем действие
            with torch.no_grad():
                action_mean = policy(
                    own_state=own_state_tensor.unsqueeze(0),
                    target_point=target_tensor.unsqueeze(0),
                    neighbors_states=neighbors_tensor.unsqueeze(0),
                    neighbors_mask=mask_tensor.unsqueeze(0)
                )
                action = action_mean.squeeze(0).cpu().numpy()

            actions.append(action)

        # Применяем команды
        for i, uav in enumerate(sim.uavs):
            uav.apply_command(actions[i][0], actions[i][1], actions[i][2])

        # Выполняем шаг
        for uav in sim.uavs:
            uav.step()

        # Сохраняем историю
        for i, uav in enumerate(sim.uavs):
            state = uav.get_state()
            sim.history[i].append((state.latitude, state.longitude, 500))

    # Финальная визуализация
    print("\n📊 Отображение траекторий...")
    sim.visualize_3d()
    sim.print_formation_info()


if __name__ == "__main__":
    # Визуализация с использованием лучшей модели
    visualize_trained_rl_models(
        n_uavs=6,
        target=(55.8, 37.7, 500),
        model_path="best_uav_rl_flat.pth",
        n_steps=100
    )