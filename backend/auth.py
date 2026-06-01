"""
JWT authentication for Medical RAG System - Database backed
"""

import os
import secrets
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
import hashlib
import jwt
from sqlalchemy.orm import Session

from database.schema import User
from database.manager import get_database_manager

# JWT Configuration
JWT_SECRET = os.getenv("JWT_SECRET", secrets.token_hex(32))
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_HOURS = 24

# Active sessions cache (token -> user_id)
ACTIVE_SESSIONS: Dict[str, int] = {}


def hash_password(password: str) -> str:
    """Hash password using SHA256"""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password: str, password_hash: str) -> bool:
    """Verify password against hash"""
    return hash_password(password) == password_hash


def create_token(username: str, user_id: int) -> str:
    """Create JWT token"""
    expiration = datetime.utcnow() + timedelta(hours=JWT_EXPIRATION_HOURS)
    payload = {
        "username": username,
        "user_id": user_id,
        "exp": expiration,
        "iat": datetime.utcnow()
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def verify_token(token: str) -> Optional[Dict[str, Any]]:
    """Verify JWT token"""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload
    except (jwt.ExpiredSignatureError, jwt.InvalidTokenError):
        return None


def get_user_from_db(username: str) -> Optional[Dict[str, Any]]:
    """Get user from database"""
    try:
        db_manager = get_database_manager()
        engine = db_manager.engine
        from sqlalchemy.orm import sessionmaker
        SessionLocal = sessionmaker(bind=engine)
        session = SessionLocal()

        user = session.query(User).filter(User.username == username).first()
        if user:
            user_data = {
                "id": user.id,
                "username": user.username,
                "password_hash": user.password_hash,
                "role": user.role,
                "created_at": user.created_at.isoformat() if user.created_at else None
            }
            session.close()
            return user_data
        session.close()
        return None
    except Exception as e:
        print(f"Error getting user: {e}")
        return None


def create_default_admin():
    """Create default admin user if not exists"""
    try:
        db_manager = get_database_manager()
        engine = db_manager.engine
        from sqlalchemy.orm import sessionmaker
        SessionLocal = sessionmaker(bind=engine)
        session = SessionLocal()

        existing = session.query(User).filter(User.username == "admin").first()
        if not existing:
            admin = User(
                username="admin",
                password_hash=hash_password("admin123"),
                role="admin",
                is_active=True
            )
            session.add(admin)
            session.commit()
            print("Default admin user created: admin/admin123")
        session.close()
    except Exception as e:
        print(f"Error creating default admin: {e}")


def login(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Authenticate user and return token"""
    user = get_user_from_db(username)
    if not user:
        return None

    if not verify_password(password, user["password_hash"]):
        return None

    # Create token
    token = create_token(username, user["id"])

    # Update last login
    try:
        db_manager = get_database_manager()
        engine = db_manager.engine
        from sqlalchemy.orm import sessionmaker
        SessionLocal = sessionmaker(bind=engine)
        session = SessionLocal()
        db_user = session.query(User).filter(User.username == username).first()
        if db_user:
            db_user.last_login = datetime.utcnow()
            session.commit()
        session.close()
    except Exception as e:
        print(f"Error updating last login: {e}")

    # Store session
    ACTIVE_SESSIONS[token] = user["id"]

    return {
        "token": token,
        "username": username,
        "role": user["role"]
    }


def logout(token: str) -> bool:
    """Invalidate token"""
    if token in ACTIVE_SESSIONS:
        del ACTIVE_SESSIONS[token]
        return True
    return False


def is_authenticated(token: Optional[str]) -> bool:
    """Check if token is valid"""
    if not token:
        return False
    if token not in ACTIVE_SESSIONS:
        # Verify token is valid but not in active sessions
        payload = verify_token(token)
        return payload is not None
    return True


def get_current_user(token: str) -> Optional[Dict[str, Any]]:
    """Get current user info from token"""
    payload = verify_token(token)
    if payload:
        return {
            "username": payload.get("username"),
            "user_id": payload.get("user_id")
        }
    return None


def register_user(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Register new user"""
    try:
        db_manager = get_database_manager()
        engine = db_manager.engine
        from sqlalchemy.orm import sessionmaker
        SessionLocal = sessionmaker(bind=engine)
        session = SessionLocal()

        # Check if user exists
        existing = session.query(User).filter(User.username == username).first()
        if existing:
            session.close()
            return {"success": False, "message": "Username already exists"}

        # Create new user
        new_user = User(
            username=username,
            password_hash=hash_password(password),
            role="user",
            is_active=True
        )
        session.add(new_user)
        session.commit()
        session.close()
        return {"success": True, "message": "User registered successfully"}
    except Exception as e:
        print(f"Error registering user: {e}")
        return {"success": False, "message": str(e)}