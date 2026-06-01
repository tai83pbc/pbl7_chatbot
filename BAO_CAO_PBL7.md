# BÁO CÁO HỆ THỐNG AGENTIC RAG VỚI CONTINUOUS LEARNING
## Cho môn PBL7 - Y Tế

---

## 1. TỔNG QUAN HỆ THỐNG

### 1.1 Giới thiệu

Hệ thống **Agentic RAG with Continuous Learning** là một ứng dụng RAG (Retrieval-Augmented Generation) cho lĩnh vực y tế, được thiết kế để:

- Trả lời câu hỏi y khoa dựa trên cơ sở tri thức (Knowledge Base)
- Tự động học hỏi từ các truy vấn và tìm kiếm web
- Cải thiện chất lượng câu trả lời theo thời gian thông qua continuous learning

### 1.2 Kiến trúc tổng thể

```
┌─────────────────────────────────────────────────────────────────┐
│                        FRONTEND (React)                         │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │ QueryInterface  │  │ LearningPanel   │  │ EvaluationPanel│  │
│  └────────┬────────┘  └────────┬────────┘  └────────┬────────┘  │
└───────────┼───────────────────┼───────────────────┼────────────┘
            │                   │                   │
            ▼                   ▼                   ▼
┌─────────────────────────────────────────────────────────────────┐
│                     BACKEND API (FastAPI)                       │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                    /query endpoint                        │   │
│  │  1. Check Knowledge Base (FAISS)                         │   │
│  │  2. Hybrid Retrieval (BM25 + FAISS)                      │   │
│  │  3. Web Search Fallback (if confidence < 0.35)          │   │
│  │  4. Generate Answer (LLM - Groq API)                    │   │
│  │  5. Refine & Evaluate Quality                             │   │
│  │  6. Continuous Learning (save if quality >= 0.5)       │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────────┐
│                      AGENTS SYSTEM                               │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐            │
│  │  Retriever  │  │  Generator  │  │   Refiner   │            │
│  │   Agent     │  │   Agent     │  │   Agent     │            │
│  └─────────────┘  └─────────────┘  └─────────────┘            │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐            │
│  │   Search    │  │   Storage   │  │  Learning   │            │
│  │   Agent     │  │   Agent     │  │   Agent     │            │
│  └─────────────┘  └─────────────┘  └─────────────┘            │
└─────────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────────┐
│                      DATA STORAGE                                │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────┐  │
│  │  Main Knowledge  │  │ Learned FAISS    │  │   SQLite     │  │
│  │  Base (FAISS)    │  │ Index (New)       │  │   Database   │  │
│  └──────────────────┘  └──────────────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. CÁC THÀNH PHẦN HỆ THỐNG

### 2.1 Frontend (React)

| Component | Mô tả |
|-----------|-------|
| `QueryInterface.jsx` | Giao diện nhập câu hỏi, hiển thị câu trả lời |
| `LearningPanel.jsx` | Hiển thị stats học tập và learned knowledge |
| `EvaluationPanel.jsx` | Hiển thị đánh giá chất lượng câu trả lời |

### 2.2 Backend Agents

| Agent | Chức năng |
|-------|-----------|
| **RetrieverAgent** | Hybrid retrieval (BM25 + FAISS) để tìm documents liên quan |
| **GeneratorAgent** | Tạo câu trả lời sử dụng LLM (Groq API) |
| **RefinerAgent** | Cải thiện câu trả lời, đánh giá chất lượng |
| **SearchAgent** | Tìm kiếm web khi confidence thấp |
| **StorageAgent** | Lưu trữ query history, evaluation results |
| **ContinuousLearningAgent** | Học từ queries, web searches, và user feedback |

---

## IV. AGENT SEARCH

### 1. Tổng Quan Hệ Thống

Hệ thống Agent Search được xây dựng như một lớp mở rộng động cho pipeline RAG truyền thống, sử dụng kiến trúc Agentic RAG nhằm tăng khả năng tự động suy luận, tìm kiếm và cập nhật tri thức.

Khác với RAG tĩnh, hệ thống này có khả năng:

- Tự đánh giá chất lượng tài liệu truy xuất
- Quyết định có cần tìm kiếm web hay không
- Thu thập và cập nhật tri thức mới vào vector database
- Tự kiểm tra hallucination của câu trả lời

### 2. Kiến Trúc Pipeline

Pipeline được triển khai theo dạng graph có điều kiện:

```
┌──────────────────────────────────────────────────────────────────┐
│                       AGENT SEARCH PIPELINE                       │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  User Query ──► [1. RETRIEVE] ──► [2. GRADE DOCS]               │
│                                          │                        │
│                    ┌─────────────────────┼─────────────────────┐ │
│                    │                     │                     │ │
│                   YES                   NO                      │ │
│                    ▼                     ▼                      │ │
│              [3. GENERATE]    [4. WEB SEARCH] ──► [3. GENERATE] │
│                    │                     │                     │ │
│                    └─────────┬───────────┘                     │ │
│                              ▼                                   │ │
│                    [5. SELF-CHECK]                               │ │
│                              │                                   │ │
│                    ┌─────────┴─────────┐                         │ │
│                    │                   │                        │ │
│                   PASS               FAIL                       │ │
│                    ▼                   ▼                        │ │
│             Return Answer     Return + Medical Disclaimer       │ │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### 3. Chi Tiết Các Node

| Node | Tên | Công cụ | Mô tả | Điều kiện |
|------|-----|---------|-------|------------|
| 1 | **Retrieve** | FAISS, BM25, FlashRank, bge-base-en-v1.5 | Dense retrieval (MMR, fetch_k=30, k=5) + Sparse BM25 (k=5) → Ensemble (0.4/0.6) → Rerank top-3 | Luôn chạy đầu tiên. Output: List[Document] |
| 2 | **Grade docs** | LLM structured output, Pydantic GradeDocuments | LLM chấm điểm từng doc: binary "yes/no". Lọc docs không liên quan. Đếm số docs còn lại. | Nếu docs=0: → Web search. Nếu docs>0: → Generate |
| 3 | **Web search** | Tavily API, Crawl4AI, FAISS.add_documents() | Tìm kiếm Tavily (max 3 kết quả, domain: who.int, nih.gov, cdc.gov, mayoclinic). Snippet → Document. Cập nhật FAISS incremental. | Kích hoạt khi docs=0 sau grade |
| 4 | **Generate** | llama-3.1-8b-instant, ChatPromptTemplate, StrOutputParser | Format context với source ID/URL. LLM sinh câu trả lời chỉ dựa trên context. Trích dẫn [ID: xxx] hoặc [Source: URL]. | Luôn chạy sau grade/web |
| 5 | **Self-check** | LLM structured output, Pydantic HallucinationCheck | LLM kiểm tra: câu trả lời có được hỗ trợ bởi context không? Trả về binary_score + reason. Kiểm tra medical disclaimer. | Pass: trả về answer. Fail: flag hallucination risk |

### 4. Các Thành Phần Chính

#### 4.1 Internal Knowledge Retrieval (Hybrid RAG)

Hệ thống sử dụng Hybrid Retrieval kết hợp:
- **FAISS** (Dense Retrieval – semantic search)
- **BM25** (Sparse Retrieval – keyword search)
- **FlashRank** (Reranker)

**Cấu hình:**
```
FAISS: MMR (k=5, fetch_k=30, lambda=0.5)
BM25: k=5
Ensemble weights: 0.6 (FAISS) – 0.4 (BM25)
Reranker: top 3 documents
```

**Đảm bảo:**
- Hiểu ngữ nghĩa tốt
- Không bỏ sót từ khóa y khoa quan trọng
- Loại bỏ nhiễu

#### 4.2 Document Grading (LLM-based Filtering)

Sau khi retrieve, hệ thống sử dụng LLM để đánh giá từng document:

**Cơ chế:**
- Duyệt từng document
- LLM quyết định relevance
- Chỉ giữ lại docs thực sự phù hợp

**Giảm:**
- Noise trong context
- Sai lệch khi generate

#### 4.3 Conditional Decision (Agent Reasoning)

Hệ thống sử dụng logic điều kiện (conditional edge):
- Nếu không có document phù hợp → Web Search
- Nếu có document tốt → Generate luôn
- Nếu đã search web nhưng vẫn thiếu → Generate với cảnh báo

→ **Core "agent behavior":** biết khi nào cần tìm thêm thông tin.

#### 4.4 Web Search (Tavily API)

**Đặc điểm:**
- Tối ưu cho AI (không phải search thông thường)
- Chỉ lấy nguồn y tế uy tín: WHO, CDC, NIH, Mayo Clinic, MedlinePlus

**Query được mở rộng:**
```
"{query} medical health information"
```

#### 4.5 Web Crawling & Cleaning (Crawl4AI)

Sau khi tìm được URL:
- Crawl nội dung bằng Crawl4AI
- Chuyển HTML → Markdown sạch

**Cấu hình:**
- Headless browser
- Bỏ đoạn < 50 từ
- Loại bỏ nội dung không cần thiết

#### 4.6 Incremental Knowledge Update (FAISS)

Hệ thống không chỉ dùng web → mà còn học từ web:

**Quy trình:**
1. Chunk nội dung (500 tokens, overlap 100)
2. Convert → embedding
3. Thêm vào FAISS: `vector_db.add_documents(new_docs)`

**Lợi ích:**
- Không cần rebuild toàn bộ DB
- Học liên tục theo thời gian
- Tăng hiệu quả cho các query sau

#### 4.7 Answer Generation (LLM – Groq Llama 3.1)

**Model:** llama-3.1-8b-instant (Groq)

**Prompt yêu cầu:**
- Chỉ dùng context
- Không hallucinate
- Trích dẫn nguồn:
  - Internal: [ID: xxx]
  - Web: [Source: URL]

#### 4.8 Self-Check (Hallucination Detection)

Sau khi generate, hệ thống kiểm tra:
> "Câu trả lời có được hỗ trợ bởi context không?"

LLM đánh giá:
- Có hallucination không
- Có mâu thuẫn không

Nếu FAIL: Thêm cảnh báo ⚠️ Medical Disclaimer

### 5. Ưu Điểm Của Agentic Search

| Ưu Điểm | Mô Tả | Tác Động Thực Tế |
|---------|-------|-------------------|
| Dữ liệu real-time | Truy cập CDC, WHO, PubMed không giới hạn thời gian | Trả lời được các phác đồ điều trị cập nhật nhất |
| Giảm hallucination | LLM chỉ dùng context thực từ web, không tự bịa | Tăng độ tin cậy câu trả lời lâm sàng |
| Tự học liên tục | KB tự cập nhật sau mỗi lần search thành công | Câu hỏi lặp lại không cần search lại |
| Linh hoạt với rare disease | Xử lý tốt bệnh hiếm gặp không có trong KB | Naegleria, LCM, các bệnh nhiệt đới... |

### 6. Hạn Chế và Hướng Phát Triển

#### 6.1 Hạn Chế Hiện Tại
- Phụ thuộc API (Tavily, Groq)
- Crawl có thể fail với một số website
- FAISS chưa tối ưu incremental hoàn toàn
- LLM grading tốn thời gian

#### 6.2 Hướng Phát Triển
- Thay FAISS → Qdrant / Weaviate
- Cache kết quả web search
- Multi-agent (planner + executor)
- Fine-tune medical LLM
- Improve self-check bằng RAGAS

---

## 3. CƠ SỞ DỮ LIỆU

### 3.1 Main Knowledge Base
- **Định dạng**: FAISS vector index
- **Nguồn dữ liệu**:
  - HealthCareMagicQA (100k medical Q&A)
  - MedQuAD (Medical Q&A dataset)
  - Medical Textbooks (17 textbooks)

### 3.2 Learned Knowledge Base (SQLite)
- **File**: `data/agentic_rag.db`
- **Bảng chính**:
  - `learned_knowledge`: High-quality Q&A pairs có quality >= 0.5
  - `query_history`: Lịch sử truy vấn
  - `learning_log`: Learning activities log
  - `web_search_cache`: Cache kết quả tìm kiếm web

### 3.3 Database Schema

```
LearnedKnowledge Table:
- id: Integer (Primary Key)
- query: Text
- answer: Text
- quality_score: Float
- source: String (web_search/feedback/auto)
- learned_from_search: Boolean
- times_used: Integer (default 0)
- last_used: DateTime
- created_at: DateTime

QueryHistory Table:
- id: Integer (Primary Key)
- query: Text
- query_type: String
- success: Boolean
- response_time: Float
- confidence_score: Float
- documents_retrieved: Integer
- used_web_search: Boolean
- created_at: DateTime

LearningLog Table:
- id: Integer (Primary Key)
- learning_type: String
- source_query: Text
- documents_added: Integer
- documents_updated: Integer
- confidence_improvement: Float
- status: String
- created_at: DateTime
```

---

## 4. CHẤT LƯỢNG ĐÁNH GIÁ (QUALITY METRICS)

### 4.1 Quality Score Calculation

Quality score được tính theo công thức **weighted average**:

```python
Quality Score = (Base Quality * 0.3 + Keyword Overlap * 0.2 +
                  Embedding Similarity * 0.3 + Cross-Encoder * Weight)
               / Total Weight Used
```

Trong đó:

| Thành phần | Trọng số | Nguồn tính |
|------------|----------|------------|
| **Base Quality** | 0.3 | Từ `RefinerAgent.analyze_answer_quality()` - dựa trên số lượng issues phát hiện được |
| **Keyword Overlap** | 0.2 | Từ `extract_medical_keywords()` - so sánh entities giữa answer và context |
| **Embedding Similarity** | 0.3 | Từ `SentenceTransformer` - cosine similarity giữa answer và context embeddings |
| **Cross-Encoder** | 0.2 (optional) | Từ `MedCPT-Cross-Encoder` - relevance score (có thể None) |

### 4.2 Chi tiết từng thành phần

#### Base Quality (refiner.py:251, 266)
```python
quality_score = 1.0 - (len(issues) * 0.1)
quality_score = max(0.0, quality_score)
```
- Issues bao gồm: hallucination, contradiction, insufficient detail, poor structure, missing citations, low overlap

#### Keyword Overlap (refiner.py:161-162)
```python
answer_entities = set(extract_medical_keywords(answer_str, spacy_nlp)['entities'])
context_entities = set(extract_medical_keywords(context_str, spacy_nlp)['entities'])
keyword_overlap = len(answer_entities.intersection(context_entities))
keyword_overlap_score = keyword_overlap / len(answer_entities) if answer_entities else 0.0
```
- Sử dụng `extract_medical_keywords()` từ `utils/text_processing.py`
- Trích xuất Named Entities từ answer và context bằng spaCy (model `en_ner_bc5cdr_md`)
- Medical nouns/adjectives cũng được trích xuất dựa trên whitelist trong `config.py`

#### Embedding Similarity (refiner.py:172-177)
```python
answer_embedding = embedding_model.encode(answer)
context_embeddings = embedding_model.encode(doc_contents)
cosine_scores = util.cos_sim(answer_embedding, context_embeddings)
embedding_similarity_score = mean(cosine_scores)
```
- Sử dụng model `BAAI/bge-base-en-v1.5`
- Tính cosine similarity giữa answer embedding và context embeddings

#### Cross-Encoder Relevance (optional)
- Model: `ncats/MedCPT-Cross-Encoder` (hoặc fallback `ms-marco-MiniLM-L-12-v2`)
- Tính relevance score giữa answer và từng document
- Có thể None nếu model không load được

### 4.3 Check Knowledge Base

Trước khi tìm kiếm, hệ thống kiểm tra **LearnedKnowledge** table trong SQLite:

```sql
SELECT * FROM learned_knowledge 
WHERE query LIKE '%{user_query}%' 
ORDER BY quality_score DESC 
LIMIT 1
```

Nếu tìm thấy với similarity >= 0.85 → Trả về cached answer ngay (không cần retrieval/generation)

### 4.4 Threshold
- **Learning Threshold**: 0.5 (câu trả lời có quality >= 0.5 sẽ được lưu)
- **Similarity Threshold**: 0.85 (query tương tự sẽ dùng cached answer)
- **Confidence Threshold**: 0.35 (thấp hơn sẽ trigger web search)

---

## 5. CÁCH CHẠY HỆ THỐNG

### 5.1 Backend

```bash
cd D:\pbl 7\PBL7

# Chạy server chính (sử dụng backend/main.py)
python run_system.py

# Hoặc chạy trực tiếp
python backend/main.py
```

Server sẽ khởi động tại: `http://localhost:8000`
API Documentation: `http://localhost:8000/docs`

### 5.2 Frontend

```bash
cd D:\pbl 7\PBL7\frontend
npm start
```

Frontend sẽ khởi động tại: `http://localhost:3000`

### 5.3 Import Embeddings (nếu cần)

```bash
python scripts/import_embeddings.py
```

---

## 6. CÁC ENDPOINTS CHÍNH

| Endpoint | Method | Mô tả |
|----------|--------|-------|
| `/health` | GET | Health check |
| `/query` | POST | Xử lý truy vấn chính |
| `/search` | POST | Tìm kiếm web |
| `/statistics` | GET | Thống kê hệ thống |
| `/learning/recent` | GET | Hoạt động học gần đây |
| `/learning/stats` | GET | Chi tiết statistics |
| `/learning/knowledge` | GET | Danh sách learned knowledge |
| `/queries/history` | GET | Lịch sử truy vấn |
| `/documents` | GET/POST/DELETE | Quản lý documents |

---

## 7. CÁC FILE CHÍNH

### 7.1 Backend

| File | Mô tả |
|------|-------|
| `run_system.py` | Entry point chính để chạy hệ thống |
| `backend/main.py` | FastAPI app với tất cả endpoints |
| `agents/retriever.py` | Hybrid retrieval agent |
| `agents/generator.py` | LLM generation agent |
| `agents/refiner.py` | Answer refinement & quality evaluation |
| `agents/search_agent.py` | Web search với DuckDuckGo |
| `agents/storage_agent.py` | Database storage operations |
| `agents/learning_agent.py` | Continuous learning logic |
| `config.py` | Cấu hình hệ thống |

### 7.2 Frontend

| File | Mô tả |
|------|-------|
| `src/components/QueryInterface.jsx` | Giao diện truy vấn |
| `src/components/LearningPanel.jsx` | Panel học tập |
| `src/components/EvaluationPanel.jsx` | Panel đánh giá |

### 7.3 Database

| File | Mô tả |
|------|-------|
| `database/manager.py` | Database manager singleton |
| `database/schema.py` | SQLAlchemy schema definitions |
| `data/agentic_rag.db` | SQLite database file |

---

## 8. QUY TRÌNH XỬ LÝ TRUY VẤN

### Bước 1: Nhận truy vấn
```
User POST /query {"question": "What are diabetes symptoms?"}
```

### Bước 2: Kiểm tra Learned Knowledge
- Tìm kiếm trong LearnedKnowledge table
- Nếu tìm thấy với similarity >= 0.85 → Trả về cached answer

### Bước 3: Hybrid Retrieval
- BM25: Tìm kiếm keyword-based
- FAISS: Tìm kiếm semantic similarity
- RRF Fusion: Kết hợp kết quả từ cả hai

### Bước 4: Confidence Check
- Nếu confidence < 0.35 → Gọi Web Search (SearchAgent)

### Bước 5: Generate Answer
- Sử dụng GeneratorAgent với Groq API (Llama 3.1)
- Truyền context từ retrieval và web search

### Bước 6: Refine & Evaluate
- RefinerAgent đánh giá quality
- Tính toán quality score

### Bước 7: Continuous Learning
- Nếu quality >= 0.5 → Lưu vào LearnedKnowledge
- Log learning activity

### Bước 8: Trả về kết quả
```json
{
  "answer": "...",
  "sources": [...],
  "confidence_score": 0.85,
  "used_web_search": false,
  "quality_score": 0.72,
  "learning": {
    "saved": true,
    "quality_score": 0.72
  }
}
```

---

## 9. CẤU HÌNH QUAN TRỌNG

### config.py

```python
# Model configurations
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
CROSS_ENCODER_MODEL = "ncats/MedCPT-Cross-Encoder"

# Retrieval parameters
BM25_K = 15
FAISS_K = 15
TOP_K_FINAL = 5

# Confidence threshold for web search fallback
CONFIDENCE_THETA = 0.35

# Continuous Learning threshold
LEARNING_QUALITY_THRESHOLD = 0.5

# LLM Configuration
LLM_MODEL = "llama-3.1-8b-instant"
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 1024
```

---

## 10. KẾT QUẢ ĐẠT ĐƯỢC

### Performance
- **Hybrid Retrieval**: Kết hợp BM25 + FAISS cho kết quả tốt nhất
- **Web Search Fallback**: Tự động kích hoạt khi confidence thấp
- **Continuous Learning**: Lưu high-quality answers để tái sử dụng

### Chất lượng
- Quality threshold 0.5 đảm bảo chỉ lưu câu trả lời tốt
- Semantic analysis với embedding similarity
- Medical keyword overlap detection

---

## 11. HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN

### 11.1 Hạn chế hiện tại
- Cross-encoder model cần HuggingFace token
- Chưa hỗ trợ user feedback loop
- Chưa tự động điều chỉnh threshold

### 11.2 Hướng phát triển
1. **User Feedback Loop**: Cho phép user đánh giá câu trả lời
2. **Auto-tune Threshold**: Tự động điều chỉnh quality threshold
3. **Multi-language Support**: Hỗ trợ tiếng Việt
4. **RAG Evaluation**: Tích hợp RAGAS cho evaluation
5. **Redis Caching**: Thêm cache layer cho performance

---

## 12. KẾT LUẬN

Hệ thống Agentic RAG với Continuous Learning đã được triển khai thành công với các tính năng:

- Hybrid retrieval (BM25 + FAISS)
- Web search fallback khi confidence thấp
- Automatic learning và lưu vào database
- Semantic quality evaluation
- Fast retrieval từ learned knowledge

Hệ thống hoạt động tốt và có thể mở rộng trong tương lai.

---

## 13. THAM KHẢO

- FastAPI: https://fastapi.tiangolo.com/
- FAISS: https://github.com/facebookresearch/faiss
- LangChain: https://langchain.com/
- Sentence Transformers: https://www.sbert.net/
- Groq API: https://console.groq.com/

---

**Ngày báo cáo**: 2026-05-07
**Môn học**: PBL7 - Y Tế
**Nhóm**: PBL7