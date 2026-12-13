# 引擎和扩展

[English](../../en/guide/engine_and_plugins.md) | 中文

每个哈密顿量和自旋扇区创建一个引擎。缓存存在时保持源数组不变。使用 `engine_summary(eng)` 查看历史，`engine_clear_cache!(eng)` 重置缓存。

`engine_diagnose!(eng)` 给出档位建议。复现实验时显式指定档位，保存实际的 `result.tier` 和求解参数。`target_tol` 影响路由，自适应采样容差用 `tol` 单独配置。

`engine_tiers().registered` 列出当前进程注册的扩展。处理函数接收引擎、缓存命中记录和包括 `beta` 的关键字参数，返回 `OpathTierResult`。为扩展选择唯一名称，在 `finally` 中注销。独立包不含外部求解器。
