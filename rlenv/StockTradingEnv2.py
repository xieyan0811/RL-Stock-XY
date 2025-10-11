"""
StockTradingEnv2 - 扩展型 gym_anytrading 股票交易环境

本环境在 Env1 基础上，增加了更多自定义特征、奖励函数和交易逻辑，
兼顾 gym_anytrading 的便利性和自定义需求，适合需要更多实验性功能的场景。
"""

import numpy as np
import pandas as pd
from gymnasium import spaces
from gym_anytrading.envs import TradingEnv
from gym_anytrading.datasets import STOCKS_GOOGL
import random

# 常量定义
INITIAL_ACCOUNT_BALANCE = 100000
MAX_SHARE_PRICE = 5000
MAX_VOLUME = 1000e8
MAX_AMOUNT = 3e10


class StockTradingEnv2(TradingEnv):
    """
    基于 gym_anytrading 的简化股票交易环境
    充分利用 gym_anytrading 的内置功能，只自定义必要部分
    """
    
    def __init__(self, df, window_size=20, frame_bound=None, initial_balance=INITIAL_ACCOUNT_BALANCE):
        """
        初始化交易环境
        
        Args:
            df: 股票数据 DataFrame，需包含 OHLCV 列
            window_size: 观察窗口大小
            frame_bound: 数据范围 (start, end)，默认使用全部数据
            initial_balance: 初始资金
        """
        # 预处理数据，确保包含必要的列
        df = self._prepare_data(df)
        
        # 设置数据边界
        if frame_bound is None:
            frame_bound = (window_size, len(df))
        
        # 调用父类初始化（TradingEnv 不接受 frame_bound 参数）
        super().__init__(df=df, window_size=window_size)
        
        # 手动设置 frame_bound
        self._start_tick = frame_bound[0]
        self._end_tick = frame_bound[1] - 1
        
        # 自定义动作空间：[action_type, amount_ratio]
        # action_type: 0=buy, 1=sell, 2=hold
        # amount_ratio: 操作比例 [0, 1]
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32), 
            high=np.array([2.99, 1.0], dtype=np.float32), 
            dtype=np.float32
        )
        
        # 扩展观察空间，包含更多特征
        # 基础价格特征 + 技术指标 + 账户信息
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.window_size + 8,), dtype=np.float32
        )
        
        # 交易相关变量
        self.initial_balance = initial_balance
        self.reset_account()
        
    def _prepare_data(self, df):
        """预处理数据，确保包含必要的列并计算技术指标"""
        df = df.copy()
        
        # 确保基本OHLCV列存在
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"数据必须包含 {col} 列")
        
        # 计算技术指标（利用 gym_anytrading 可能支持的特征）
        df['sma_5'] = df['close'].rolling(5).mean()
        df['sma_20'] = df['close'].rolling(20).mean()
        df['rsi'] = self._calculate_rsi(df['close'])
        df['volatility'] = df['close'].rolling(10).std()
        
        # 填充NaN值
        df = df.bfill().ffill()
        
        return df
    
    def _calculate_rsi(self, prices, period=14):
        """计算RSI技术指标"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    def reset_account(self):
        """重置账户状态"""
        self.balance = self.initial_balance
        self.shares_held = 0
        self.cost_basis = 0
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        
    def _get_observation(self):
        """
        获取当前观察状态
        重写父类方法，添加自定义特征
        """
        # 获取基础的价格窗口数据
        start = self._current_tick - self.window_size + 1
        end = self._current_tick + 1
        
        # 价格数据归一化
        price_window = self.df['close'].iloc[start:end].values
        price_normalized = (price_window - price_window.min()) / (price_window.max() - price_window.min() + 1e-8)
        
        # 当前步骤的技术指标
        current_data = self.df.iloc[self._current_tick]
        
        # 计算额外特征
        additional_features = np.array([
            # 技术指标 (归一化到 [0,1])
            current_data['rsi'] / 100.0 if not pd.isna(current_data['rsi']) else 0.5,
            min(current_data['volatility'] / current_data['close'], 1.0) if not pd.isna(current_data['volatility']) else 0,
            
            # 账户状态
            min(self.balance / self.initial_balance, 2.0) / 2.0,  # 资金比例
            min(self.shares_held * current_data['close'] / self.initial_balance, 2.0) / 2.0,  # 持仓价值比例
            min(self.net_worth / self.initial_balance, 3.0) / 3.0,  # 净资产比例
            
            # 市场状态
            min(current_data['volume'] / MAX_VOLUME, 1.0) if not pd.isna(current_data['volume']) else 0,
            (current_data['high'] - current_data['low']) / current_data['close'] if current_data['close'] > 0 else 0,  # 日内振幅
            1.0 if self.shares_held > 0 else 0.0,  # 是否持仓
        ], dtype=np.float32)
        
        # 合并所有特征
        observation = np.concatenate([price_normalized, additional_features])
        
        # 确保没有NaN值
        observation = np.nan_to_num(observation, nan=0.0, posinf=1.0, neginf=0.0)
        
        return observation
    
    def _calculate_reward(self, action):
        """
        计算奖励函数
        可以根据需要自定义奖励逻辑
        """
        # 基于净资产变化的奖励
        profit_ratio = (self.net_worth - self.initial_balance) / self.initial_balance
        
        # 使用tanh函数平滑奖励
        base_reward = np.tanh(profit_ratio)
        
        # 添加一些额外的奖励/惩罚机制
        current_price = self.df['close'].iloc[self._current_tick]
        
        # 持仓奖励：鼓励在合适时机持仓
        if self.shares_held > 0 and profit_ratio > 0:
            base_reward += 0.01
        
        # 风险控制：如果净资产损失过大，给予惩罚
        if self.net_worth <= self.initial_balance * 0.1:
            base_reward = -1.0
            
        return base_reward
    
    def _update_profit(self, action):
        """
        执行交易动作并更新账户状态
        重写父类方法实现自定义交易逻辑
        """
        action_type = int(action[0])
        amount_ratio = np.clip(action[1], 0, 1)
        
        current_price = self.df['close'].iloc[self._current_tick]
        
        if action_type == 0:  # 买入
            self._execute_buy(current_price, amount_ratio)
        elif action_type == 1:  # 卖出
            self._execute_sell(current_price, amount_ratio)
        # action_type == 2 为持有，不执行操作
        
        # 更新净资产
        self.net_worth = self.balance + self.shares_held * current_price
        self.max_net_worth = max(self.max_net_worth, self.net_worth)
        
        # 如果没有持仓，持仓成本归零
        if self.shares_held == 0:
            self.cost_basis = 0
            
    def _execute_buy(self, current_price, amount_ratio):
        """执行买入操作"""
        if self.balance <= 0 or current_price <= 0:
            return
            
        # 计算可买入的股数
        max_shares = int(self.balance / current_price)
        shares_to_buy = int(max_shares * amount_ratio)
        
        if shares_to_buy > 0:
            cost = shares_to_buy * current_price
            
            # 更新持仓成本（加权平均）
            if self.shares_held > 0:
                total_cost = self.cost_basis * self.shares_held + cost
                total_shares = self.shares_held + shares_to_buy
                self.cost_basis = total_cost / total_shares
            else:
                self.cost_basis = current_price
                
            self.balance -= cost
            self.shares_held += shares_to_buy
            
    def _execute_sell(self, current_price, amount_ratio):
        """执行卖出操作"""
        if self.shares_held <= 0:
            return
            
        shares_to_sell = int(self.shares_held * amount_ratio)
        
        if shares_to_sell > 0:
            revenue = shares_to_sell * current_price
            self.balance += revenue
            self.shares_held -= shares_to_sell
            
    def step(self, action):
        """
        执行一步交易
        重写父类方法以使用自定义的交易和奖励逻辑
        """
        self._done = False
        self._current_tick += 1
        
        if self._current_tick == self._end_tick:
            self._done = True
        
        # 执行交易
        self._update_profit(action)
        
        # 计算奖励
        reward = self._calculate_reward(action)
        
        # 获取新的观察状态
        observation = self._get_observation()
        
        # 检查是否应该终止
        if self.net_worth <= self.initial_balance * 0.1:
            self._done = True
            
        info = {
            'net_worth': self.net_worth,
            'balance': self.balance,
            'shares_held': self.shares_held,
            'current_price': self.df['close'].iloc[self._current_tick]
        }
        
        return observation, reward, self._done, False, info
    
    def reset(self, seed=None, options=None):
        """重置环境"""
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            
        # 重置账户
        self.reset_account()
        
        # 调用父类reset方法
        observation, info = super().reset(seed=seed, options=options)
        
        # 返回自定义观察状态
        observation = self._get_observation()
        
        return observation, info
    
    def render(self, mode='human'):
        """渲染当前状态"""
        current_price = self.df['close'].iloc[self._current_tick]
        profit = self.net_worth - self.initial_balance
        profit_pct = (profit / self.initial_balance) * 100
        
        print(f"Step: {self._current_tick}")
        print(f"Price: {current_price:.2f}")
        print(f"Balance: {self.balance:.2f}")
        print(f"Shares: {self.shares_held}")
        print(f"Net Worth: {self.net_worth:.2f}")
        print(f"Profit: {profit:.2f} ({profit_pct:.2f}%)")
        print("-" * 40)
        
        return profit
    
    def _process_data(self):
        """
        处理数据，返回价格数组和信号特征
        这是 TradingEnv 要求实现的方法
        """
        # 返回收盘价作为主要价格信号
        prices = self.df['close'].values
        
        # 返回所有特征作为信号特征
        signal_features = self.df[['open', 'high', 'low', 'close', 'volume']].values
        
        return prices, signal_features


# 使用示例
if __name__ == "__main__":
    import os
    
    # 尝试加载股票数据
    stock_data_path = "../stockdata/train/sh.600036.招商银行.csv"
    if os.path.exists(stock_data_path):
        df = pd.read_csv(stock_data_path)
        print(f"Loaded data from {stock_data_path}, shape: {df.shape}")
    else:
        # 使用 gym_anytrading 提供的示例数据进行测试
        df = STOCKS_GOOGL.copy()
        print("Using STOCKS_GOOGL sample data")
    
    # 创建环境
    env = StockTradingEnv2(df, window_size=10)
    
    # 简单测试
    obs, info = env.reset()
    print(f"Initial observation shape: {obs.shape}")
    
    for _ in range(5):
        action = env.action_space.sample()  # 随机动作
        obs, reward, done, truncated, info = env.step(action)
        env.render()
        
        if done:
            break
