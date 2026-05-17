# RAG 企業知識系統（智慧搜尋 / 文件問答）

> 專案：RAGFlow — 基於深度文件理解的開源 RAG 引擎

---

## 一、系統架構與設計

### Q1：請介紹一下這個 RAG 系統的整體架構？

**口頭回答：**

這個系統的整體架構可以分成幾個層次。

前端是用 React + TypeScript 搭配 Vite 建置的 SPA，使用者可以在上面管理知識庫、上傳文件、設定對話 Agent，以及透過視覺化 Canvas 來編排工作流程。

後端是 Python 的 Flask 應用，採用 Blueprint 做模組化設計，對應不同功能各有一隻 App，例如 `kb_app` 負責知識庫管理，`document_app` 負責文件處理，`dialog_app` 負責對話流程。

底層依賴多個資料存儲：MySQL 存業務資料和 metadata，Elasticsearch 或 Infinity 做向量搜尋和全文搜尋，Redis 做快取，MinIO 存原始檔案。

整個系統用 Docker Compose 部署，各服務之間透過 API 溝通，方便水平擴展。

---

### Q2：RAG 的核心流程是什麼？從文件上傳到最終回答，中間發生了什麼事？

**口頭回答：**

RAG 有兩個主要階段：**索引階段**和**查詢階段**。

**索引階段（離線）：**
1. 使用者上傳文件（PDF、Word、HTML 等），檔案存到 MinIO
2. `deepdoc` 模組做深度解析，包括 OCR、版面分析、表格識別
3. 把文件切成 chunk，每個 chunk 做向量 embedding
4. embedding 向量和原文存入 Elasticsearch 或 Infinity

**查詢階段（線上）：**
1. 使用者輸入問題，先做 query embedding
2. 在向量庫做相似度搜尋，找出最相關的 chunk（hybrid search：向量 + 全文）
3. 可選做 reranking，用 cross-encoder 重新排序
4. 把 top-k chunk 組成 context，拼入 prompt 送給 LLM
5. LLM 生成答案，附上來源引用

---

### Q3：你們怎麼做文件切分（chunking）？有什麼策略？RAGFlow 的設定參數有哪些？

**口頭回答：**

RAGFlow 支援 15 種 chunk method，針對不同文件類型有專屬解析器：

| Chunk Method | 適用場景 |
|---|---|
| `naive` | 通用，預設值，適合大多數文件 |
| `paper` | 學術論文 |
| `book` | 書籍、長篇文件 |
| `laws` | 法律文件 |
| `presentation` | 簡報 |
| `table` | 結構化表格 |
| `qa` | 問答格式文件 |
| `knowledge_graph` | 知識圖譜抽取 |
| `resume` / `email` / `picture` / `audio` | 其他特殊格式 |

**核心 Parser 設定參數**（`api/utils/validation_utils.py`）：

| 參數 | 預設值 | 說明 |
|---|---|---|
| `chunk_token_num` | 512（1-2048） | 每個 chunk 的 token 上限 |
| `delimiter` | `\n` | 切分的分隔符號 |
| `layout_recognize` | DeepDOC | PDF 版面分析引擎（DeepDOC / MinerU / PaddleOCR） |
| `auto_keywords` | 0（0-32） | 自動產生關鍵字數量，0 為關閉 |
| `auto_questions` | 0（0-10） | 自動產生 Q&A 數量，0 為關閉 |
| `filename_embd_weight` | 0.1 | 檔名在 embedding 中的權重 |
| `pages` | null | 指定只處理哪幾頁，格式 `[[1,5],[10,15]]` |

**RAPTOR 設定**（進階分層摘要，`naive` 預設開啟）：

| 參數 | 預設值 | 說明 |
|---|---|---|
| `use_raptor` | false | 是否開啟 RAPTOR 分層摘要 |
| `threshold` | 0.1（0.0-1.0） | **聚類相似度門檻**，越高越嚴格，類似 LLM 的 temperature 概念 |
| `max_token` | 256 | 每份摘要的最大 token 數 |
| `max_cluster` | 64 | 最多建立幾個摘要聚類 |
| `random_seed` | 0 | 聚類的隨機種子，確保可重現 |
| `scope` | `file` | `file`（單檔）或 `dataset`（整個知識庫） |

> **RAPTOR 是什麼？** 把 chunk 做分層聚類，每個聚類產生一份摘要 chunk，再對摘要做聚類，形成樹狀結構。搜尋時可以從高層摘要找到相關區域，再深入細節 chunk，對需要全局理解的問題效果很好。

**Parent-Child Chunking**（分層切分）：

| 參數 | 預設值 | 說明 |
|---|---|---|
| `use_parent_child` | false | 開啟後會建立大 chunk（parent）和小 chunk（child）兩層 |
| `children_delimiter` | `\n` | child chunk 的切分符號 |

> 搜尋用小 chunk 提高精準度，送給 LLM 時用大 chunk 保留上下文。

另外 `deepdoc` 對 PDF 的版面分析做得很深，能識別多欄排版、表格、圖片說明，這是一般 RAG 框架做不到的地方。版面分析引擎可選 DeepDOC（預設）、MinerU 或 PaddleOCR。

---

### Q3-補充：模型選定後，對話系統可以調整哪些 LLM 參數？

**口頭回答：**

在 RAGFlow 的對話助手（Chat Assistant）設定裡，選完模型後有五個可調參數，定義在 `api/db/db_models.py` 的 `llm_setting` 欄位：

| 參數 | 預設值 | 範圍 | 說明 |
|---|---|---|---|
| **temperature** | 0.1 | 0.0 – 1.0 | 控制回答的隨機性。越低越保守、越確定；越高越有創意但可能亂答。知識問答建議 0.1–0.3，創意寫作可到 0.8+ |
| **top_p** | 0.3 | 0.0 – 1.0 | Nucleus sampling。從累積機率前 p% 的 token 中取樣。跟 temperature 二擇一調，不建議兩個同時改 |
| **frequency_penalty** | 0.7 | 0.0 – 2.0 | 抑制**已出現過的詞**再次出現，越高越不重複。預設 0.7 是較高值，讓回答不會重複用字 |
| **presence_penalty** | 0.4 | 0.0 – 2.0 | 抑制**已出現過的主題**再出現，鼓勵提到新話題。比 frequency_penalty 作用範圍更廣 |
| **max_tokens** | 512 | 1 – 模型上限 | 單次回答最多產生幾個 token，超過就截斷 |

**口試重點：temperature vs top_p 的區別**

- `temperature` 是把整個機率分布「拉平」（高）或「集中」（低）
- `top_p` 是直接把尾巴的低機率 token 截掉，只從前面高機率的 token 中選
- 兩者效果相似，OpenAI 官方建議只調其中一個，另一個保持預設

**企業知識問答的建議設定：**
```json
{
  "temperature": 0.1,
  "top_p": 0.3,
  "frequency_penalty": 0.7,
  "presence_penalty": 0.4,
  "max_tokens": 512
}
```
> 這也是 RAGFlow 的硬碼預設值（`db_models.py:972`），低 temperature + 低 top_p = 回答保守準確，高 frequency_penalty = 避免囉嗦重複，符合企業知識問答的需求。

---

## 二、技術深度問題

### Q4：向量搜尋和全文搜尋的差異是什麼？你們怎麼做 hybrid search？

**口頭回答：**

向量搜尋的優點是能理解**語意相似**，就算關鍵字不同，只要意思近似就能找到。缺點是對精確名詞（品牌名、型號、編號）不準確。

全文搜尋（BM25）的優點是對關鍵字匹配非常精準，但無法理解同義詞或語意。

Hybrid search 是把兩者結合，常見做法是用 **RRF（Reciprocal Rank Fusion）** 把兩邊的排序結果融合：對每筆結果計算 `1/(rank + k)`，再加總排序，這樣能兼顧語意理解和關鍵字精準度。

在實務上，hybrid search 通常比單純向量搜尋的 recall 高 10-20%，是企業知識系統的標準做法。

---

### Q5：Reranking 是什麼？什麼時候需要用它？

**口頭回答：**

第一階段的向量搜尋是用 **bi-encoder**，把 query 和 document 分別 encode 成向量，再算 cosine similarity，速度很快但精度有限。

Reranking 用的是 **cross-encoder**，把 query 和每個 candidate document 拼在一起輸入模型，讓模型直接評分兩者的相關性，精度比 bi-encoder 高很多，但速度慢。

所以標準流程是：先用 bi-encoder 從百萬筆文件中快速篩出 top-100，再用 cross-encoder 對這 100 筆做精確排序，取 top-5 送給 LLM。這叫做 **two-stage retrieval**，在精度和效能之間取得平衡。

RAGFlow 的 `rag/llm/` 有對 reranker 做抽象，可以接不同的 reranking 模型。

---

### Q6：你們怎麼評估 RAG 系統的品質？

**口頭回答：**

RAG 的評估分幾個維度：

**Retrieval 品質：**
- **Recall@k**：正確答案有沒有出現在 top-k 結果裡
- **MRR（Mean Reciprocal Rank）**：正確結果排在第幾名

**生成品質：**
- **Faithfulness**：答案是否忠於 context，有沒有幻覺
- **Answer Relevance**：答案有沒有回答到問題
- **Context Precision**：送給 LLM 的 context 有多少是真正有用的

工具上常用 **RAGAS** 框架來做自動化評估，它用 LLM 當評分者，對 faithfulness 和 relevance 打分。

在企業場景，最直接的評估是準備一組**人工標注的 QA 對**，定期跑回歸測試，看系統升級後分數有沒有下降。

---

### Q7：Graph RAG 是什麼？跟一般的 RAG 有什麼不同？

**口頭回答：**

一般 RAG 是把文件切成 chunk，搜尋相似 chunk。問題是它對**跨文件的關係**和**全局性問題**回答得不好，例如「A 公司的所有合作夥伴有哪些？」這種需要聚合多個文件資訊的問題。

Graph RAG（微軟提出的方向）是在索引時，先從文件中抽取**實體**（人、組織、地點、概念）和**關係**，建成知識圖譜。查詢時，可以走圖的邊來找相關節點，對需要推理的問題效果更好。

RAGFlow 在 `rag/graphrag/` 有實作這個功能，包括實體抽取、關係建構、圖查詢。

代價是建索引的成本更高，需要多跑一次 LLM 來做抽取，而且對文件品質要求比較高。

---

## 三、Agent 系統

### Q8：這個系統的 Agent 架構是怎麼設計的？

**口頭回答：**

RAGFlow 的 Agent 系統是**模組化的工作流引擎**。

每個 Agent 由多個 component 串連而成，component 包括：LLM 呼叫、知識庫檢索、分類判斷、條件分支、外部工具呼叫等。

前端有一個視覺化的 Canvas，使用者可以用拖拉的方式組合這些 component，不需要寫程式就能建立複雜的對話流程，例如「先判斷問題類型 → 如果是技術問題就查知識庫 → 如果是訂單問題就查 ERP API → 最後組合答案」。

`agent/components/` 裡面是各種 component 的實作，`agent/templates/` 有預建的工作流模板，方便快速部署。

---

### Q9：企業導入 RAG 系統時，最常遇到的挑戰是什麼？你怎麼解決？

**口頭回答：**

實務上最常遇到以下問題：

**文件品質問題：**
很多企業的文件是掃描版 PDF 或格式很亂的 Word，OCR 品質差、表格跑版，導致 chunk 內容破碎。解法是在 `deepdoc` 這層做深度版面分析，用視覺模型識別版面結構，而不只是純文字抽取。

**答案幻覺：**
LLM 在 context 不夠用的時候會自己發明答案。解法是在 prompt 明確告訴 LLM「只能根據以下資料回答，如果資料中找不到答案請說不知道」，並且把來源 chunk 一起回傳給使用者做驗證。

**多語言和專業術語：**
企業內部常有大量專有名詞，一般的 embedding model 對這些詞的語意空間分布不好。解法是 fine-tune embedding model，或是在搜尋時加入關鍵字匹配作為補充。

**回應速度：**
LLM 生成慢，使用者體驗差。解法是用 streaming response，讓答案逐字顯示；另外把常見問題的結果做快取，存在 Redis 裡。

---

## 四、系統設計與部署

### Q10：如果知識庫有幾百萬份文件，系統要怎麼設計才能撐得住？

**口頭回答：**

幾個關鍵設計：

**向量索引：** Elasticsearch 或 Infinity 的向量索引用 HNSW 演算法，查詢複雜度是 O(log N)，可以撐到億級別的向量。

**分散式部署：** document processing 是 CPU/GPU 密集的工作，可以拆成獨立的 worker service，用 task queue（例如 Celery + Redis）來分散負載，多台 worker 平行處理。

**知識庫隔離：** 不同部門或客戶的文件做邏輯隔離，搜尋時加上 tenant filter，避免越權存取也能提升查詢效率。

**快取策略：** 相同或相似的問題快取搜尋結果；embedding 計算結果也可以快取，避免重複計算。

**非同步索引：** 文件上傳後立即回應使用者，索引工作非同步進行，不阻塞主流程。

---

### Q11：這個系統的安全性怎麼設計？

**口頭回答：**

企業知識系統的安全很重要，主要考慮幾個面向：

**存取控制：** 知識庫和文件要有 RBAC 權限控制，確保員工只能查詢自己有權限的知識庫。搜尋時的 filter 必須在後端強制執行，不能只靠前端。

**資料隔離：** 不同客戶的資料要做 tenant 隔離，向量庫的查詢要帶上 tenant ID 做過濾。

**LLM Prompt 安全：** 要防範 prompt injection，使用者不能透過惡意輸入來操控系統行為或洩漏 system prompt。

**傳輸加密：** 所有 API 走 HTTPS，內部服務通訊也要加密。

**敏感資料：** 如果文件包含個資或機密，要在索引時做脫敏處理，或是限制只有特定角色能查詢相關知識庫。

---

## 五、加分題

### Q12：RAGFlow 跟 LangChain、LlamaIndex 這些框架相比，有什麼不同？

**口頭回答：**

LangChain 和 LlamaIndex 是 RAG **工具箱**，提供各種積木讓開發者自己組裝系統，靈活但需要大量開發工作。

RAGFlow 是一個完整的 RAG **平台**，開箱即用，有 UI 介面、有 API、有 Agent 編排，適合企業直接部署使用，不需要太多客製開發。

RAGFlow 的核心競爭力是 `deepdoc` 的深度文件解析能力，對 PDF 版面分析和表格識別做得比一般框架好，這對企業場景的非結構化文件很重要。

如果是需要高度客製的研究項目，LangChain/LlamaIndex 更合適；如果是要快速在企業落地一套知識問答系統，RAGFlow 這種 platform 更實用。

---

### Q13：你覺得 RAG 現在最大的技術瓶頸是什麼？

**口頭回答：**

我認為目前最大的瓶頸有兩個：

第一是**長上下文的處理**。現在的 LLM 雖然支援 128K 甚至更長的 context window，但把幾十萬字的文件全塞進去，一來成本極高，二來 LLM 在超長 context 中的注意力會分散，反而找不到關鍵資訊。所以 RAG 的 chunk 策略和 reranking 仍然很重要。

第二是**評估和調優的自動化**。RAG 的效果受很多參數影響：chunk size、overlap、embedding model、top-k、reranker 等，但目前調這些參數大多靠人工經驗，缺乏自動化的調優框架。這是工程上還有很大改善空間的地方。

---

*最後更新：2026-04-30*
