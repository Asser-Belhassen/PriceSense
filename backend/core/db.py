"""SQLite persistence for auth + admin.

Volontairement minimaliste :
  * SQLite fichier (pas de service à faire tourner)
  * SQLAlchemy 2.0 ORM (déjà dans le venv, on n'ajoute rien)
  * Bootstrap idempotent — création automatique des tables au démarrage
  * Seed d'un compte demo + admin si la table est vide (compat tests)

Pour Postgres/MySQL en prod : change juste `DB_URL` via env. Le schéma est
générique (pas de types SQLite-spécifiques).
"""
from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from sqlalchemy import DateTime, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

logger = logging.getLogger(__name__)


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
# Fichier SQLite par défaut sous data/ (persisté via volume Docker).
DEFAULT_DB_PATH = REPO_ROOT / "data" / "brainexe.db"
DB_URL = os.environ.get(
    "DB_URL",
    f"sqlite:///{DEFAULT_DB_PATH}",
)


class Base(DeclarativeBase):
    pass


class User(Base):
    """Compte utilisateur.

    `password_hash` stocke un bcrypt (via `passlib` ou `bcrypt`). Ne jamais
    stocker le mot de passe en clair.
    """
    __tablename__ = "users"

    id:            Mapped[str]       = mapped_column(String(32), primary_key=True)
    email:         Mapped[str]       = mapped_column(String(255), unique=True, nullable=False, index=True)
    name:          Mapped[str]       = mapped_column(String(120), nullable=False)
    role:          Mapped[str]       = mapped_column(String(20), nullable=False, default="user")
    password_hash: Mapped[str]       = mapped_column(String(120), nullable=False)
    created_at:    Mapped[datetime]  = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at:    Mapped[datetime]  = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    def to_public(self) -> dict:
        """Représentation publique (sans password_hash)."""
        return {
            "id": self.id,
            "email": self.email,
            "name": self.name,
            "role": self.role,
        }


# `check_same_thread=False` requis parce que FastAPI utilise plusieurs threads
# (via anyio) pour les endpoints. SQLAlchemy gère le locking par-dessus SQLite.
_engine = create_engine(
    DB_URL,
    echo=False,
    connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {},
    future=True,
)
SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_session() -> Session:
    """Créer une session (à utiliser dans un context manager :
    `with get_session() as s: ...`)."""
    return SessionLocal()


def init_db() -> None:
    """Créer les tables si elles n'existent pas + seed initial.

    Idempotent : ré-exécuter au démarrage ne modifie pas les données
    existantes (email est unique).
    """
    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=_engine)
    logger.info(f"DB ready : {DB_URL}")

    # Seed demo/admin uniquement si la table users est vide (fresh DB).
    from api.auth_router import _hash_password  # évite duplication crypto

    with get_session() as s:
        n = s.scalar(select(User).order_by(User.created_at).limit(1))
        if n is not None:
            logger.info("Users already present, skipping seed")
            return
        s.add_all([
            User(
                id="user_demo",
                email="demo@example.com",
                name="Demo User",
                role="user",
                password_hash=_hash_password("demopass123"),
            ),
            User(
                id="user_admin",
                email="admin@example.com",
                name="Admin",
                role="admin",
                password_hash=_hash_password("adminpass123"),
            ),
        ])
        s.commit()
        logger.info("Seeded demo + admin users")


def get_user_by_email(email: str) -> Optional[User]:
    with get_session() as s:
        return s.scalar(select(User).where(User.email == email.lower()))


def get_user_by_id(user_id: str) -> Optional[User]:
    with get_session() as s:
        return s.scalar(select(User).where(User.id == user_id))


def create_user(email: str, password_hash: str, name: str, role: str = "user") -> User:
    """Insère un utilisateur ; lève IntegrityError si l'email existe déjà."""
    import uuid

    with get_session() as s:
        u = User(
            id=f"user_{uuid.uuid4().hex[:12]}",
            email=email.lower(),
            name=name,
            role=role,
            password_hash=password_hash,
        )
        s.add(u)
        s.commit()
        s.refresh(u)
        return u


def set_role(user_id: str, role: str) -> Optional[User]:
    with get_session() as s:
        u = s.scalar(select(User).where(User.id == user_id))
        if u is None:
            return None
        u.role = role
        s.commit()
        s.refresh(u)
        return u


def list_users(limit: int = 100) -> list[User]:
    with get_session() as s:
        return list(s.scalars(select(User).limit(limit)))


def count_users() -> int:
    from sqlalchemy import func
    with get_session() as s:
        return s.scalar(select(func.count()).select_from(User)) or 0
