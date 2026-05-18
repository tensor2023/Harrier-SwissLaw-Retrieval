# 环境检查日志
时间: 2026-05-14

## 硬件
- GPU: 8x RTX 5090, 每卡32607MB, 总计256GB显存
- CUDA Driver: 580.95.05, CUDA Version: 13.0

## 数据规模
- train.csv: 1139条，**德文query**（非英文！）
- val.csv:   10条，英文query
- test.csv:  40条，英文query（最终评测）
- laws_de.csv: 272,433条法条
- court_considerations.csv: 2,476,315条判例

## 关键发现
训练集是德文query，val/test是英文query。
微调embedding时需要同时覆盖DE→DE和EN→DE两种检索场景。
策略：
  1. train.csv (DE query, DE doc) 直接用于领域适配
  2. 对法条生成合成英文query扩增EN→DE训练对
  3. val.csv (10条EN query + gold citations) 也加入训练

## 已安装包
- Python 3.10.20
- datasets 4.8.4
- pandas 2.3.3
- torch: 待安装
- transformers: 待安装
- sentence-transformers: 待安装
- accelerate: 待安装
- peft: 待安装
- faiss: 待安装

## 下一步
安装torch (CUDA 12.8 build，兼容CUDA 13.0 driver)
