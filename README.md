
# RL-Stock-XY: 强化学习股票交易系统

## 功能介绍

本项目基于强化学习（RL）方法实现股票自动交易，支持多种自定义和主流 RL 股票交易环境，适合学术研究与策略实验。

- **多环境支持**：内置四种股票交易环境（详见 `rlenv/` 目录），支持自定义和基于 gym_anytrading 的多种 RL 训练场景。
- **主流算法集成**：默认集成 Stable-Baselines3 的 PPO 算法，可扩展其他 RL 算法。
- **数据处理与可视化**：支持股票数据自动下载、预处理、训练过程与结果可视化。
- **Docker 支持**：可选 Docker 镜像，便于 GPU 加速和环境一致性。

## 安装

### 方式一：本地环境
1. 安装 Python 3.8+，建议使用虚拟环境（如 venv、conda）。
2. 安装依赖：
	```bash
	pip install -r requirements.txt
	```
3. （可选）如需中文字体支持，确保 `font/` 目录下有合适的字体文件。

### 方式二：Docker
1. 安装 [Docker](https://www.docker.com/) 及（可选）NVIDIA GPU 驱动。
2. 构建镜像：
	```bash
	docker build -t stock-rl:gpu .
	```
3. 启动容器：
	```bash
	docker-compose up -d
	```

## 运行

### 1. 数据准备
- 可直接使用 `stockdata/train/` 和 `stockdata/test/` 下的示例数据。
- 或运行 `get_stock_data.py` 下载指定股票历史数据：
  ```bash
  python get_stock_data.py --stock_code sh.600036
  ```

### 2. 训练 RL 策略
以招商银行为例：
```bash
python main.py
```
训练日志和模型会保存在 `log/` 目录。

### 3. 结果可视化
可用 `vis.ipynb` Jupyter Notebook 查看训练结果、收益曲线等。

### 4. 其它
- 环境实现详见 `rlenv/README.md`。
- 如需自定义环境或算法，请参考 `main.py` 和 `rlenv/` 目录源码。

---

## 说明

本项目最初基于 [RL-Stock](https://github.com/wangshub/RL-Stock) 进行开发，感谢原作者的开源工作与启发。
由于后续进行了较多改动和扩展，现版本已与原项目有所不同，因此以新的形式继续维护与更新。

