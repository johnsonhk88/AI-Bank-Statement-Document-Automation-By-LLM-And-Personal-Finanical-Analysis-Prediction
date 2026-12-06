import datetime

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import Response
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.hashing import sha256_bytes
from app.core.storage import get_store, read_upload_bytes
from app.deps import get_db, get_current_user
from app.models import Document, AgentRunItem, User
from app.schemas.document import DocumentOut, DocumentListResponse

router = APIRouter(prefix="/api/documents", tags=["documents"])


def _to_out(doc: Document, *, deduplicated: bool) -> DocumentOut:
    return DocumentOut(
        id=str(doc.id),
        original_filename=doc.original_filename,
        mime_type=doc.mime_type,
        size_bytes=doc.size_bytes,
        page_count=doc.page_count,
        deduplicated=deduplicated,
        created_at=doc.created_at,
    )


@router.post("", response_model=DocumentOut, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(422, detail={"error": {"code": "VALIDATION", "message": "Only PDF files are accepted"}})

    try:
        data = read_upload_bytes(file.file, settings.MAX_UPLOAD_BYTES)
    except ValueError:
        raise HTTPException(
            413,
            detail={
                "error": {
                    "code": "PAYLOAD_TOO_LARGE",
                    "message": f"File exceeds {settings.MAX_UPLOAD_BYTES} bytes",
                }
            },
        )
    if not data:
        raise HTTPException(422, detail={"error": {"code": "VALIDATION", "message": "Empty file"}})
    if not data.startswith(b"%PDF"):
        raise HTTPException(422, detail={"error": {"code": "VALIDATION", "message": "File is not a PDF"}})

    sha256 = sha256_bytes(data)
    existing = await db.execute(
        select(Document).where(Document.content_sha256 == sha256, Document.deleted_at.is_(None))
    )
    dup = existing.scalar_one_or_none()
    if dup:
        return _to_out(dup, deduplicated=True)

    key = f"documents/{sha256}.pdf"
    get_store().put_pdf(key, data, content_type=file.content_type or "application/pdf")

    doc = Document(
        owner_id=current_user.id,
        original_filename=file.filename,
        storage_path=key,
        content_sha256=sha256,
        mime_type=file.content_type or "application/pdf",
        size_bytes=len(data),
    )
    db.add(doc)
    await db.commit()
    await db.refresh(doc)
    return _to_out(doc, deduplicated=False)


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    limit: int = 50,
    offset: int = 0,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    where = [Document.owner_id == current_user.id, Document.deleted_at.is_(None)]
    total = (await db.execute(select(func.count(Document.id)).where(*where))).scalar() or 0
    result = await db.execute(
        select(Document).where(*where).order_by(Document.created_at.desc()).offset(offset).limit(limit)
    )
    rows = result.scalars().all()
    return DocumentListResponse(items=[_to_out(r, deduplicated=False) for r in rows], total=total)


@router.get("/{id}", response_model=DocumentOut)
async def get_document(
    id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    result = await db.execute(
        select(Document).where(Document.id == id, Document.deleted_at.is_(None), Document.owner_id == current_user.id)
    )
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(404, detail={"error": {"code": "NOT_FOUND", "message": "Document not found"}})
    return _to_out(doc, deduplicated=False)


@router.get("/{id}/content")
async def get_document_content(
    id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    result = await db.execute(
        select(Document).where(Document.id == id, Document.deleted_at.is_(None), Document.owner_id == current_user.id)
    )
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(404, detail={"error": {"code": "NOT_FOUND", "message": "Document not found"}})
    try:
        body = get_store().get_bytes(doc.storage_path)
    except FileNotFoundError:
        raise HTTPException(404, detail={"error": {"code": "NOT_FOUND", "message": "File not found in object store"}})
    return Response(
        content=body,
        media_type=doc.mime_type,
        headers={"Content-Disposition": f'attachment; filename="{doc.original_filename}"'},
    )


@router.delete("/{id}", status_code=204)
async def delete_document(
    id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    result = await db.execute(
        select(Document).where(Document.id == id, Document.deleted_at.is_(None), Document.owner_id == current_user.id)
    )
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(404, detail={"error": {"code": "NOT_FOUND", "message": "Document not found"}})

    ref = await db.execute(
        select(AgentRunItem).where(
            AgentRunItem.document_id == doc.id,
            AgentRunItem.status.in_(["pending", "running"]),
        )
    )
    if ref.scalars().first():
        raise HTTPException(
            409,
            detail={
                "error": {
                    "code": "CONFLICT",
                    "message": "Document is referenced by a pending or running agent run",
                }
            },
        )

    doc.deleted_at = datetime.datetime.now(datetime.UTC)
    await db.commit()
