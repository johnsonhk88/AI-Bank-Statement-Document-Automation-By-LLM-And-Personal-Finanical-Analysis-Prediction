from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.deps import get_db, get_current_user
from app.models import User, AgentRun, AgentRunItem
from app.models.statement import Statement, StatementTxn
from app.schemas.agent_run import AgentRunOut
from app.schemas.statement import (
    StatementListResponse,
    StatementOut,
    TransactionListResponse,
    TransactionOut,
)

router = APIRouter(prefix="/api/statements", tags=["statements"])


@router.get("", response_model=StatementListResponse)
async def list_statements(
    limit: int = 50,
    offset: int = 0,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    where = [Statement.owner_id == current_user.id, Statement.deleted_at.is_(None)]
    total = (await db.execute(select(func.count(Statement.id)).where(*where))).scalar() or 0
    result = await db.execute(
        select(Statement).where(*where).order_by(Statement.created_at.desc()).offset(offset).limit(limit)
    )
    rows = result.scalars().all()
    return StatementListResponse(items=[StatementOut.model_validate(r) for r in rows], total=total)


@router.get("/{statement_id}", response_model=StatementOut)
async def get_statement(
    statement_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    result = await db.execute(
        select(Statement).where(
            Statement.id == statement_id,
            Statement.owner_id == current_user.id,
            Statement.deleted_at.is_(None),
        )
    )
    stmt = result.scalar_one_or_none()
    if not stmt:
        raise HTTPException(404, detail={"error": {"code": "NOT_FOUND", "message": "Statement not found"}})
    return StatementOut.model_validate(stmt)


@router.get("/{statement_id}/transactions", response_model=TransactionListResponse)
async def list_statement_transactions(
    statement_id: UUID,
    limit: int = 200,
    offset: int = 0,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    stmt = await db.execute(
        select(Statement).where(
            Statement.id == statement_id,
            Statement.owner_id == current_user.id,
            Statement.deleted_at.is_(None),
        )
    )
    if not stmt.scalar_one_or_none():
        raise HTTPException(404, detail={"error": {"code": "NOT_FOUND", "message": "Statement not found"}})
    where = [StatementTxn.statement_id == statement_id, StatementTxn.deleted_at.is_(None)]
    total = (await db.execute(select(func.count(StatementTxn.id)).where(*where))).scalar() or 0
    result = await db.execute(
        select(StatementTxn)
        .where(*where)
        .order_by(StatementTxn.tx_date.asc().nulls_last(), StatementTxn.created_at.asc())
        .offset(offset)
        .limit(min(limit, 500))
    )
    rows = result.scalars().all()
    return TransactionListResponse(items=[TransactionOut.model_validate(r) for r in rows], total=total)


@router.get("/by-document/{document_id}/analyses", response_model=list[AgentRunOut])
async def list_document_analyses(
    document_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    result = await db.execute(
        select(AgentRun)
        .options(selectinload(AgentRun.items))
        .join(AgentRunItem, AgentRunItem.run_id == AgentRun.id)
        .where(
            AgentRun.owner_id == current_user.id,
            AgentRun.deleted_at.is_(None),
            AgentRunItem.document_id == document_id,
        )
        .order_by(AgentRun.created_at.desc())
    )
    runs = result.scalars().unique().all()
    return [AgentRunOut.model_validate(r) for r in runs]
