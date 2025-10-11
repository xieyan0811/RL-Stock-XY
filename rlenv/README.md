# rlenv 目录说明

本目录包含四个股票交易强化学习环境的实现，分别为 **Env0**、**Env1**、**Env2** 和 **Env3**。它们的主要区别如下：

---

## Env0（StockTradingEnv0）

- **完全自定义实现**，不依赖任何第三方交易环境库。
- 所有交易逻辑、状态空间、奖励函数等均手动编写，灵活性最高。
- 适合需要高度定制化的场景，但代码量较大，维护成本较高。

---

## Env1（StockTradingEnv1）

- 基于 [gym_anytrading](https://github.com/AminHP/gym-anytrading) 库实现。
- 只重写了必要的部分（如 `_process_data`），大部分功能直接复用 gym_anytrading 的默认实现。
- 代码简洁，易于与主流强化学习算法库集成，适合快速实验和原型开发。

---

## Env2（StockTradingEnv2）

- 也是基于 gym_anytrading 实现。
- 在 Env1 的基础上，**增加了更多自定义特征、奖励函数和交易逻辑**，如扩展的状态空间、复杂的奖励设计等。
- 兼顾了 gym_anytrading 的便利性和自定义需求，适合需要更多实验性功能的场景。

---

## Env3（StockTradingEnv3）

- 依然基于 gym_anytrading 实现。
- **只实现了必须的函数**（如 `_process_data`、`_calculate_reward`、`_update_profit`），其余全部采用默认逻辑。
- 不添加任何自定义特征、奖励或交易逻辑，是最简化的 RL 股票交易环境实现。
- 适合需要极简 baseline 或教学演示的场景。

---

## 总结

- **Env0**：完全自定义，最灵活，代码量最大。
- **Env1**：最简洁，主要依赖 gym_anytrading，适合基础实验。
- **Env2**：在 Env1 基础上扩展，功能更丰富，适合复杂需求。
- **Env3**：只实现必须函数，极简 baseline，适合教学和快速测试。

如需详细了解每个环境的实现细节，请查阅对应的 Python 源码文件。