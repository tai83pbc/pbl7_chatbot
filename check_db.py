"""
Script kiem tra du lieu co duoc luu vao DB khi search khong
Dat file nay vao thu muc goc project: D:\pbl 7\PBL7\
Chay: python check_db.py
"""
import sqlite3
import json
from pathlib import Path

DB_PATH = Path("data") / "agentic_rag.db"

def check_db():
    if not DB_PATH.exists():
        print(f"❌ DB khong ton tai tai: {DB_PATH}")
        print("   → He thong chua duoc chay lan nao, hoac db_path khac")
        return

    print(f"✅ DB tim thay: {DB_PATH}")
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # Lay danh sach bang
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in cursor.fetchall()]
    print(f"\n📋 Cac bang trong DB: {tables}\n")

    # Kiem tra tung bang
    checks = {
        "query_history": "Lich su truy van",
        "search_results": "Ket qua web search",
        "retrieved_documents": "Tai lieu duoc retrieve",
        "generated_answers": "Cau tra loi duoc sinh",
        "refined_answers": "Cau tra loi sau refinement",
        "evaluation_results": "Ket qua danh gia KPI",
        "learned_knowledge": "Kien thuc hoc duoc",
        "cache": "Cache",
    }

    for table, label in checks.items():
        if table not in tables:
            print(f"  ⚠️  [{label}] Bang '{table}' KHONG ton tai")
            continue

        cursor.execute(f"SELECT COUNT(*) as cnt FROM {table}")
        cnt = cursor.fetchone()["cnt"]
        status = "✅" if cnt > 0 else "⬜"
        print(f"  {status} [{label}] {table}: {cnt} ban ghi")

        if cnt > 0:
            cursor.execute(f"SELECT * FROM {table} ORDER BY rowid DESC LIMIT 2")
            rows = cursor.fetchall()
            for row in rows:
                d = dict(row)
                for k, v in d.items():
                    if isinstance(v, str) and len(v) > 80:
                        d[k] = v[:80] + "..."
                print(f"       → {d}")
            print()

    # Kiem tra flow: query → search_results
    print("\n🔗 Kiem tra lien ket query <-> search_results:")
    if "query_history" in tables and "search_results" in tables:
        cursor.execute("""
            SELECT q.id, q.query, COUNT(s.id) as search_count
            FROM query_history q
            LEFT JOIN search_results s ON s.query_id = q.id
            GROUP BY q.id
            ORDER BY q.id DESC LIMIT 5
        """)
        rows = cursor.fetchall()
        if rows:
            for r in rows:
                icon = "✅" if r["search_count"] > 0 else "⬜"
                print(f"  {icon} Query #{r['id']}: '{str(r['query'])[:60]}' → {r['search_count']} search results")
        else:
            print("  ⬜ Chua co query nao")

    # Kiem tra flow: query → retrieved_documents
    print("\n🔗 Kiem tra lien ket query <-> retrieved_documents:")
    if "query_history" in tables and "retrieved_documents" in tables:
        cursor.execute("""
            SELECT q.id, q.query, COUNT(d.id) as doc_count
            FROM query_history q
            LEFT JOIN retrieved_documents d ON d.query_id = q.id
            GROUP BY q.id
            ORDER BY q.id DESC LIMIT 5
        """)
        rows = cursor.fetchall()
        if rows:
            for r in rows:
                icon = "✅" if r["doc_count"] > 0 else "⬜"
                print(f"  {icon} Query #{r['id']}: '{str(r['query'])[:60]}' → {r['doc_count']} docs")
        else:
            print("  ⬜ Chua co query nao")

    # Kiem tra learned_knowledge chi tiet
    if "learned_knowledge" in tables:
        print("\n📚 Chi tiet learned_knowledge:")
        cursor.execute("SELECT COUNT(*) as cnt FROM learned_knowledge WHERE learned_from_search = 1")
        from_search = cursor.fetchone()["cnt"]
        cursor.execute("SELECT AVG(quality_score) as avg FROM learned_knowledge")
        avg_q = cursor.fetchone()["avg"] or 0
        print(f"  → Tu web search: {from_search} ban ghi")
        print(f"  → Chat luong trung binh: {avg_q:.2f}")

    conn.close()
    print("\n✅ Kiem tra hoan tat.")

if __name__ == "__main__":
    check_db()
