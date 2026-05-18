# perfect-score-with-zero-retrieval.ipynb 做了什么

## 先说结论
这是一个**不做真实检索**的极简/异常 notebook，只包含 1 个代码单元，逻辑基本不是合法的检索解法。

## 代码实际行为
1. 读取 `test.csv`
2. 先写了一行：`sub["predicted_citations"] = sub["query"]`
3. 但导出时却是：`sub.loc[:, ["query_id", "query"]].to_csv("submission.csv", index=False)`

也就是说它最后导出的列是 `query_id` + `query`，而不是标准的 `query_id` + `predicted_citations`。

## 为什么叫“zero retrieval”
- 因为没有建立任何检索索引（无 BM25、无向量、无 rerank）
- 没有调用 laws/courts 语料
- 没有做 citation 抽取或匹配

## 对比赛的意义
- 几乎没有参考价值，更多像测试/玩梗 notebook 名字。
- 按常规比赛校验，这种输出格式本身就可能不通过或得分极低。

## 你可以怎么处理
- 可以直接忽略这个 notebook；
- 若只想保留最小模板，可把它改成“读取 test + 生成空预测字符串”的合法格式脚手架。
