import gymnasium as gym
import flappy_bird_gymnasium
from stable_baselines3 import PPO
import time
import os

# Основні налаштування
env_id = "FlappyBird-v0"
model_path = "flappy_bird_pro.zip"

# Перевірка, чи файл моделі вже існує:
if os.path.exists(model_path):
    print("--- Знайдено навчену модель! Завантажую готовий 'мозок'... ---")
    model = PPO.load(model_path)
else:
    # Якщо файлу немає — починаємо вчити з нуля
    print("--- Моделі не знайдено. Починаю навчання (200,000 кроків)... ---")
    env = gym.make(env_id)
    # n_steps та batch_size — налаштування для стабільного навчання
    model = PPO("MlpPolicy", env, verbose=1, n_steps=2048, batch_size=64, learning_rate=0.0003)
    model.learn(total_timesteps=200000)
    model.save("flappy_bird_pro")
    print("--- Навчання завершено та модель збережена! ---")

# Перевірка результату
# Створюю вікно гри, щоб подивитися, як пташка літає
env = gym.make(env_id, render_mode="human")
obs, info = env.reset()

print("Гра ШІ")
for _ in range(2000):
    # ШІ вибирає дію на основі навчених знань
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    
    # Якщо пташка програла — починаємо новий раунд
    if terminated or truncated:
        obs, info = env.reset()
    
    time.sleep(1/30) # Швидкість для комфортного перегляду

env.close()