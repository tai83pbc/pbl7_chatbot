"""
Kiem tra ca 2 file DB
Dat vao D:\\pbl 7\\PBL7\\ va chay: python check_both_db.py
"""
import sqlite3
from pathlib import Path

def check_one_db(db_path, label):
    print(f"\n{'='*60}")
    print(f"📂 {label}: {db_path}")
    print('='*60)

    if not Path(db_path).exists():
        print("❌ Khong ton tai")
        return

    size_kb = Path(db_path).stat().st_size / 1024
    print(f"   Kich thuoc: {size_kb:.1f} KB")

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in cursor.fetchall()]
    print(f"   Cac bang: {tables}")

    for table in tables:
        if table.startswith('sqlite_'):
            continue
        try:
            cursor.execute(f"SELECT COUNT(*) as cnt FROM {table}")
            cnt = cursor.fetchone()["cnt"]
            status = "✅" if cnt > 0 else "⬜"
            print(f"   {status} {table}: {cnt} ban ghi")

            if cnt > 0:
                cursor.execute(f"SELECT * FROM {table} ORDER BY rowid DESC LIMIT 1")
                row = dict(cursor.fetchone())
                for k, v in row.items():
                    if isinstance(v, str) and len(v) > 80:
                        row[k] = v[:80] + "..."
                print(f"      Moi nhat: {row}")
        except Exception as e:
            print(f"   ⚠️  {table}: loi - {e}")

    conn.close()

check_one_db(r"data\agentic_rag.db",        "DB 1 - StorageAgent (AgenticRAGPipeline)")
check_one_db(r"data\medical_rag_learning.db","DB 2 - DatabaseManager (FastAPI backend)")
