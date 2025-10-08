"""
StockTradingEnv1 - 基于 gym_anytrading 的股票交易环境

本环境基于 gym_anytrading 实现，只重写了必要部分（如 _process_data），
大部分功能直接复用 gym_anytrading 的默认实现，代码简洁，适合快速实验和原型开发。
"""

import random
import numpy as np
import pandas as pd
from gymnasium import spaces
from gym_anytrading.envs import TradingEnv

MAX_ACCOUNT_BALANCE = 2147483647
MAX_NUM_SHARES = 2147483647
MAX_SHARE_PRICE = 5000
MAX_VOLUME = 1000e8
MAX_AMOUNT = 3e10
INITIAL_ACCOUNT_BALANCE = 100000

class StockTradingEnvAnyTrading(TradingEnv):
    """基于 gym_anytrading 实现的股票交易环境，兼容原版功能"""
    
    def __init__(self, df, window_size=20, frame_bound=(20, None)):
        """
        初始化环境
        
        Args:
            df: 股票数据 DataFrame
            window_size: 观察窗口大小
            frame_bound: 数据范围边界
        """
        self.original_df = df.copy()        
        processed_df = self._process_dataframe(df)
        
        # 设置默认的 frame_bound
        if frame_bound[1] is None:
            frame_bound = (frame_bound[0], len(processed_df) - 1)
        
        # 调用父类初始化
        super().__init__(
            df=processed_df,
            window_size=window_size
        )
        
        # 设置frame_bound
        self._start_tick = frame_bound[0]
        self._end_tick = frame_bound[1] if frame_bound[1] else len(processed_df) - 1
        
        # 重写动作空间为连续空间，兼容原版本
        self.action_space = spaces.Box(
            low=np.array([0, 0]), 
            high=np.array([3, 1]), 
            dtype=np.float32
        )
        
        # 扩展状态空间，兼容原版本的19维特征
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(19,), dtype=np.float32
        )
        
        # 初始化账户状态
        self.initial_balance = INITIAL_ACCOUNT_BALANCE
        self.balance = INITIAL_ACCOUNT_BALANCE
        self.shares_held = 0
        self.cost_basis = 0
        self.total_shares_sold = 0
        self.total_sales_value = 0
        self.max_net_worth = INITIAL_ACCOUNT_BALANCE
        
    def _process_dataframe(self, df):
        """处理数据格式"""
        processed_df = df.copy()
        
        # 重命名列名，确保有 Close 列
        if 'close' in processed_df.columns and 'Close' not in processed_df.columns:
            processed_df['Close'] = processed_df['close']
        elif 'Close' not in processed_df.columns:
            processed_df['Close'] = processed_df.iloc[:, -1]  # 使用最后一列作为价格
        
        # 填充 NaN 值
        processed_df['Close'] = processed_df['Close'].ffill().fillna(100)
        
        return processed_df
    
    def _process_data(self):
        """处理数据，返回价格和信号特征"""
        prices = self.df['Close'].values
        signal_features = np.zeros((len(self.df), 0))  # 空的信号特征
        return prices, signal_features
    
    def _get_observation(self):
        """获取观察值，返回19维特征向量"""
        # 获取当前时间步的数据
        current_idx = self._current_tick
        if current_idx >= len(self.original_df):
            current_idx = len(self.original_df) - 1
            
        current_data = self.original_df.iloc[current_idx]
        
        def safe_normalize(value, max_val, default=0.0):
            """安全的归一化函数"""
            if pd.isna(value) or max_val == 0:
                return default
            return np.clip(float(value) / max_val, 0, 1)
        
        # 构建19维特征向量
        obs = np.array([
            safe_normalize(current_data.get('open', current_data.get('close', 100)), MAX_SHARE_PRICE),
            safe_normalize(current_data.get('high', current_data.get('close', 100)), MAX_SHARE_PRICE), 
            safe_normalize(current_data.get('low', current_data.get('close', 100)), MAX_SHARE_PRICE),
            safe_normalize(current_data.get('close', 100), MAX_SHARE_PRICE),
            safe_normalize(current_data.get('volume', 1000000), MAX_VOLUME),
            safe_normalize(current_data.get('amount', 100000000), MAX_AMOUNT),
            safe_normalize(current_data.get('adjustflag', 1), 10),
            safe_normalize(current_data.get('tradestatus', 1), 1),
            safe_normalize(current_data.get('pctChg', 0), 100),
            safe_normalize(current_data.get('peTTM', 20), 1e4),
            safe_normalize(current_data.get('pbMRQ', 2), 100),
            safe_normalize(current_data.get('psTTM', 1), 100),
            safe_normalize(current_data.get('pctChg', 0), 1e3),
            safe_normalize(self.balance, MAX_ACCOUNT_BALANCE),
            safe_normalize(self.max_net_worth, MAX_ACCOUNT_BALANCE),
            safe_normalize(self.shares_held, MAX_NUM_SHARES),
            safe_normalize(self.cost_basis, MAX_SHARE_PRICE),
            safe_normalize(self.total_shares_sold, MAX_NUM_SHARES),
            safe_normalize(self.total_sales_value, MAX_NUM_SHARES * MAX_SHARE_PRICE),
        ], dtype=np.float32)
        
        # 确保没有 NaN 或无穷值
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=0.0)
        return obs
    
    def _calculate_reward(self, action):
        """计算奖励"""
        # 获取当前价格
        if self._current_tick < len(self.prices):
            current_price = self.prices[self._current_tick]
        else:
            current_price = self.prices[-1]
        
        # 执行交易动作
        self._take_action_custom(action, current_price)
        
        # 计算净资产
        net_worth = self.balance + self.shares_held * current_price
        self.max_net_worth = max(self.max_net_worth, net_worth)
        
        # 计算奖励
        profit_ratio = (net_worth - self.initial_balance) / self.initial_balance
        reward = np.tanh(profit_ratio)
        
        # 如果净资产过低，给予惩罚
        if net_worth <= self.initial_balance * 0.1:
            reward = -1.0
            
        return reward
    
    def _take_action_custom(self, action, current_price):
        """执行自定义交易动作"""
        if len(action) < 2:
            return
            
        action_type = action[0]
        amount = np.clip(action[1], 0, 1)
        
        if current_price <= 0:
            return
            
        if action_type < 1 and self.balance > 0:
            # 买入
            total_possible = int(self.balance / current_price)
            shares_bought = int(total_possible * amount)
            
            if shares_bought > 0:
                prev_cost = self.cost_basis * self.shares_held
                additional_cost = shares_bought * current_price
                
                self.balance -= additional_cost
                if self.shares_held + shares_bought > 0:
                    self.cost_basis = (prev_cost + additional_cost) / (self.shares_held + shares_bought)
                self.shares_held += shares_bought
                
        elif action_type < 2 and self.shares_held > 0:
            # 卖出
            shares_sold = int(self.shares_held * amount)
            
            if shares_sold > 0:
                self.balance += shares_sold * current_price
                self.shares_held -= shares_sold
                self.total_shares_sold += shares_sold
                self.total_sales_value += shares_sold * current_price
        
        # 如果没有持仓，成本归零
        if self.shares_held == 0:
            self.cost_basis = 0
    
    def step(self, action):
        """执行一步交易"""
        # 确保动作格式正确
        if isinstance(action, (int, float)):
            if action == 0:
                action = np.array([2.0, 0.0])  # 持有
            elif action == 1:
                action = np.array([0.0, 1.0])  # 买入
            elif action == 2:
                action = np.array([1.0, 1.0])  # 卖出
            else:
                action = np.array([2.0, 0.0])
        else:
            action = np.array(action)
        
        # 计算奖励
        reward = self._calculate_reward(action)
        
        # 移动到下一个时间步
        self._current_tick += 1
        
        # 检查是否结束
        done = self._current_tick >= self._end_tick
        truncated = False
        
        # 获取新的观察值
        observation = self._get_observation()
        
        # 计算当前净资产
        if self._current_tick < len(self.prices):
            current_price = self.prices[self._current_tick]
        else:
            current_price = self.prices[-1]
            
        net_worth = self.balance + self.shares_held * current_price
        
        # 如果净资产过低，提前结束
        if net_worth <= self.initial_balance * 0.1:
            done = True
        
        info = {
            'net_worth': float(net_worth),
            'balance': float(self.balance),
            'shares_held': int(self.shares_held),
            'cost_basis': float(self.cost_basis),
            'total_profit': float(net_worth - self.initial_balance)
        }
        
        return observation, float(reward), done, truncated, info
    
    def reset(self, seed=None, options=None):
        """重置环境"""
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        # 重置账户状态
        self.balance = self.initial_balance
        self.shares_held = 0
        self.cost_basis = 0
        self.total_shares_sold = 0
        self.total_sales_value = 0
        self.max_net_worth = self.initial_balance
        
        # 调用父类重置
        observation, info = super().reset(seed=seed, options=options)
        
        # 返回自定义观察值
        observation = self._get_observation()
        
        return observation, info
    
    def render(self, mode='human'):
        """渲染环境状态"""
        if self._current_tick < len(self.prices):
            current_price = self.prices[self._current_tick]
        else:
            current_price = self.prices[-1]
            
        net_worth = self.balance + self.shares_held * current_price
        profit = net_worth - self.initial_balance
        
        if mode == 'human':
            print('-' * 30)
            print(f'当前步数: {self._current_tick}')
            print(f'账户余额: {self.balance:.2f}')
            print(f'持有股票: {self.shares_held} (累计卖出: {self.total_shares_sold})')
            print(f'持仓成本: {self.cost_basis:.2f} (累计卖出金额: {self.total_sales_value:.2f})')
            print(f'当前净资产: {net_worth:.2f} (最大净资产: {self.max_net_worth:.2f})')
            print(f'当前利润: {profit:.2f}')
            
        return profit

# 兼容性函数
def StockTradingEnv(df):
    """兼容原版本的工厂函数"""
    return StockTradingEnvAnyTrading(df)
