import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_session
from app.repositories import document_repo
from app.schemas.document import DocumentOut
from app.services.ingestion.pipeline import ingest_file

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...), session: AsyncSession = Depends(get_session)):
    data = await file.read()
    return await ingest_file(
        session, filename=file.filename or "unnamed", content_type=file.content_type, data=data
    )


@router.get("", response_model=list[DocumentOut])
async def list_documents(session: AsyncSession = Depends(get_session)):
    return await document_repo.list_documents(session)


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(doc_id: uuid.UUID, session: AsyncSession = Depends(get_session)):
    if not await document_repo.delete_document(session, doc_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
