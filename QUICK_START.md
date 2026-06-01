# 🚀 Quick Start Guide - Medical RAG System

Hệ thống RAG y tế với khả năng học liên tục - Hướng dẫn khởi động nhanh

## 📋 Yêu cầu hệ thống

- **Python**: 3.8+
- **Node.js**: 16+
- **RAM**: Tối thiểu 8GB (khuyến nghị 16GB)
- **Disk**: 5GB free space

## ⚡ Khởi động nhanh (3 bước)

### Bước 1: Cài đặt dependencies

**Windows:**
```bash
# Tạo virtual environment
python -m venv venv

# Kích hoạt virtual environment
venv\Scripts\activate

# Cài đặt Python dependencies
pip install -r requirements_full_stack.txt

# Cài đặt Node.js dependencies
cd frontend
npm install
cd ..
```

**Linux/Mac:**
```bash
# Tạo virtual environment
python3 -m venv venv

# Kích hoạt virtual environment
source venv/bin/activate

# Cài đặt Python dependencies
pip install -r requirements_full_stack.txt

# Cài đặt Node.js dependencies
cd frontend
npm install
cd ..
```

### Bước 2: Khởi tạo database và import embeddings

```bash
# Khởi tạo database
python -c "from database.manager import get_database_manager; get_database_manager().initialize()"

# Import embeddings từ hệ thống cũ
python scripts/import_embeddings.py
```

### Bước 3: Khởi động hệ thống

**Windows:**
```bash
# Chạy batch file
start.bat
```

**Linux/Mac:**
```bash
# Chạy shell script
chmod +x start.sh
./start.sh
```

Hoặc khởi động từng phần:

```bash
# Terminal 1: Backend
python run_system.py

# Terminal 2: Frontend
cd frontend
npm run dev
```

## 🌐 Truy cập hệ thống

- **Frontend UI**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs

## 🧪 Test hệ thống

```bash
# Chạy automated tests
python scripts/test_system.py
```

## 📊 Sử dụng hệ thống

### 1. Query Interface

1. Mở http://localhost:3000
2. Nhập câu hỏi y tế vào ô query
3. Chọn số lượng kết quả (top_k)
4. Bật/tắt web search fallback
5. Click "Get Answer"
6. Xem kết quả với answer, refined answer, sources, và quality metrics

### 2. Document Management

1. Chuyển sang tab "Documents"
2. Xem danh sách documents trong knowledge base
3. Thêm documents mới bằng nút "+ Add Document"
4. Xóa documents không cần thiết
5. Filter theo document type

### 3. Statistics & Learning

1. **Statistics Tab**: Xem system performance metrics
   - Total documents và embeddings
   - Query success rate
   - Average response time

2. **Learning Tab**: Xem continuous learning activities
   - Recent learning activities
   - Learning by type (web search, user feedback, etc.)
   - Knowledge base growth

## 🔧 Cấu hình

### File cấu hình chính: `config.py`

```python
# Model configurations
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
CONFIDENCE_THETA = 0.35  # Threshold cho web search fallback

# Database
DB_PATH = "sqlite:///data/medical_rag_learning.db"

# API Server
HOST = "0.0.0.0"
PORT = 8000
```

### Frontend configuration: `frontend/src/App.jsx`

```javascript
const [apiUrl, setApiUrl] = useState('http://localhost:8000');
```

## 🐛 Troubleshooting

### Backend không khởi động

**Problem**: Port 8000 đã được sử dụng
```bash
# Tìm process đang dùng port 8000
netstat -ano | findstr :8000  # Windows
lsof -i :8000                 # Linux/Mac

# Kill process
taskkill /PID <PID> /F        # Windows
kill -9 <PID>                 # Linux/Mac
```

**Problem**: Database locked
```bash
# Đóng các database connections khác
# Xóa file lock (nếu cần)
rm data/medical_rag_learning.db-shm
rm data/medical_rag_learning.db-wal
```

### Frontend không kết nối được

**Problem**: CORS error
- Kiểm tra backend CORS configuration trong `backend/main.py`
- Đảm bảo backend đang chạy trên port 8000

**Problem**: API connection failed
- Kiểm tra backend health: http://localhost:8000/health
- Xem backend logs để tìm error messages

### Memory issues

**Problem**: RAM不足
```bash
# Giảm batch size trong config.py
# Sử dụng model nhỏ hơn
# Xử lý documents theo batches
```

### Embedding import failed

**Problem**: Không tìm thấy existing embeddings
```bash
# Kiểm tra đường dẫn trong config.py
# Đảm bảo files tồn tại trong đúng thư mục
# Run import script với verbose output
python scripts/import_embeddings.py
```

## 📈 Monitoring

### Health check
```bash
curl http://localhost:8000/health
```

### System statistics
```bash
curl http://localhost:8000/statistics
```

### Learning activities
```bash
curl http://localhost:8000/learning/recent?limit=10
```

## 🔄 Continuous Learning

Hệ thống tự động học qua:

1. **Web Search**: Khi confidence < 0.35, tự động search và thêm kết quả vào KB
2. **User Feedback**: Học từ user interactions và corrections
3. **Pattern Learning**: Phân tích successful queries để cải thiện retrieval
4. **Quality Improvement**: Cập nhật confidence scores dựa trên answer quality

### Tắt continuous learning

Trong `backend/main.py`, comment out learning agent integration:

```python
# Comment out dòng này trong query processing
# if learning_agent:
#     background_tasks.add_task(run_learning)
```

## 📝 Development

### Thêm feature mới

1. **Backend**: Thêm endpoint vào `backend/main.py`
2. **Frontend**: Thêm component vào `frontend/src/components/`
3. **Database**: Thêm table vào `database/schema.py`
4. **Agent**: Thêm agent mới vào `agents/`

### Testing

```bash
# Run all tests
python scripts/test_system.py

# Test specific endpoint
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is diabetes?", "top_k": 5}'
```

## 🛑 Shutdown

### Stop tất cả services

**Windows**: Ctrl+C trong các terminal windows hoặc đóng chúng

**Linux/Mac**: Ctrl+C hoặc `kill` processes

```bash
# Find and kill processes
ps aux | grep "python run_system.py"
ps aux | grep "npm run dev"
kill <PIDs>
```

## 📚 Tài liệu bổ sung

- [Full Documentation](README_FULL_STACK.md)
- [API Documentation](http://localhost:8000/docs)
- [Database Schema](database/schema.py)
- [Configuration Guide](config.py)

## 🆘 Support

Nếu gặp issues:

1. Check logs trong `logs/` directory
2. Review error messages trong terminal
3. Test với `scripts/test_system.py`
4. Check health endpoint: http://localhost:8000/health

## 🎯 Next Steps

1. ✅ Import existing embeddings
2. ✅ Test query processing
3. ✅ Explore continuous learning
4. ✅ Add custom documents
5. ✅ Monitor system performance
6. ✅ Customize configuration

---

**Chúc bạn sử dụng hệ thống thành công! 🎉**

Nếu cần hỗ trợ, hãy mở issue hoặc liên hệ development team.