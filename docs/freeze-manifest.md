# 冻结状态

原 P11 冻结不适用于 V8。2026-12-28 重新核对实际评测源码本地 a1454cd4b6e146885b9543bfe18f4dfd52dead08 与远端 fd3e66ff6b7f62614cdaafc43d216dd702ff2549（仅 Docker/CI 文件不同），冻结候选、输入哈希、验收器、评分时点及输出范围。独立验收已完成，不等于所有业务指标通过。

- [历史留出冻结](experiments/acceptance-20261228/holdout-freeze.json)
- [官方回放冻结](experiments/acceptance-20261228/official-freeze.json)
- [V8 两轮汇总与题集哈希](experiments/acceptance-20261228/v8-summary.json)
- [汇总及限制](experiments/acceptance-20261228/README.md)
- 历史 P11 冻结清单及哈希（历史归档提交 79c7b65）

封存及留出数据不得进入开发/RAG/训练；已曝光评测仅保留作为回归，不得继续称为新盲测。
