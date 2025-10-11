"""
StockTradingEnv3 - 最简化股票交易环境

本环境基于 gym_anytrading，只实现了必须的函数（_process_data、_calculate_reward、_update_profit），
其余全部采用默认逻辑，不添加任何自定义特征或复杂交易逻辑。
适合教学、baseline 或快速实验。
"""

import pandas as pd
from gym_anytrading.envs import TradingEnv
from gym_anytrading.datasets import STOCKS_GOOGL


class StockTradingEnv3(TradingEnv):
    """
    最简化的股票交易环境
    直接使用 gym_anytrading 的默认实现，不添加任何自定义特征
    """
    
    def __init__(self, df, window_size=10, frame_bound=None):
        """
        初始化交易环境
        
        Args:
            df: 股票数据 DataFrame，需包含 OHLCV 列
            window_size: 观察窗口大小，默认10
            frame_bound: 数据范围 (start, end)
        """
        # 确保数据格式正确
        df = self._prepare_data(df)
        
        # 设置默认的数据边界
        if frame_bound is None:
            frame_bound = (window_size, len(df))
        
        # 直接调用父类初始化，使用所有默认设置
        super().__init__(
            df=df, 
            window_size=window_size
        )
        
        # 手动设置frame_bound（因为父类可能不接受这个参数）
        self._start_tick = frame_bound[0]
        self._end_tick = frame_bound[1] - 1
    
    def _prepare_data(self, df):
        """
        最简数据预处理，只确保必需列存在
        """
        df = df.copy()
        
        # 检查必需的列
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            raise ValueError(f"数据缺少必需的列: {missing_cols}")
        
        # 简单的缺失值处理
        df = df.dropna()
        
        return df
    
    def _process_data(self):
        """
        处理数据，返回价格和信号特征
        这是 TradingEnv 基类要求的方法
        """
        # 使用收盘价作为主要价格信号
        prices = self.df['close'].values
        
        # 使用 OHLCV 作为信号特征
        signal_features = self.df[['open', 'high', 'low', 'close', 'volume']].values
        
        return prices, signal_features
    
    def _calculate_reward(self, action):
        """
        计算奖励 - 最简实现
        基于价格变化的简单奖励
        """
        # 获取当前和前一个价格
        current_price = self.prices[self._current_tick]
        prev_price = self.prices[self._current_tick - 1]
        
        # 计算价格变化率
        price_change = (current_price - prev_price) / prev_price
        
        # 根据动作计算奖励
        if action == 1:  # 买入/持有
            reward = price_change  # 价格上涨时获得正奖励
        elif action == 0:  # 卖出/不持有
            reward = -price_change  # 价格下跌时获得正奖励
        else:
            reward = 0  # 其他情况无奖励
        
        return reward
    
    def _update_profit(self, action):
        """
        更新利润 - 最简实现
        这里只是为了满足接口要求，实际的利润计算在奖励函数中体现
        """
        # 最简实现：不需要维护复杂的持仓状态
        # 利润信息通过奖励函数体现
        pass


# 使用示例和测试
if __name__ == "__main__":
    import os
    
    print("StockTradingEnv3 - 最简化交易环境测试")
    
    # 尝试加载本地股票数据
    stock_data_path = "../stockdata/train/sh.600036.招商银行.csv"
    
    if os.path.exists(stock_data_path):
        # 使用本地数据
        df = pd.read_csv(stock_data_path)
        print(f"使用本地数据: {stock_data_path}")
        print(f"数据形状: {df.shape}")
        print(f"数据列: {df.columns.tolist()}")
    else:
        # 使用 gym_anytrading 的示例数据
        df = STOCKS_GOOGL.copy()
        print("使用 gym_anytrading 示例数据 (STOCKS_GOOGL)")
        print(f"数据形状: {df.shape}")
    
    try:
        # 创建环境
        env = StockTradingEnv3(df, window_size=10)
        print(f"环境创建成功!")
        print(f"动作空间: {env.action_space}")
        print(f"观察空间: {env.observation_space}")
        
        # 重置环境
        obs, info = env.reset()
        print(f"初始观察形状: {obs.shape}")
        print(f"初始观察: {obs}")
        
        # 执行几步随机动作
        print("\n执行随机动作测试:")
        for step in range(3):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            
            print(f"步骤 {step + 1}:")
            print(f"  动作: {action}")
            print(f"  奖励: {reward:.4f}")
            print(f"  完成: {done}")
            print(f"  信息: {info}")
            
            if done:
                print("环境已终止")
                break
        
        print("\n测试完成!")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
