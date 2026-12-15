"""REST endpoints for saved chart layouts."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from backend.api.db import AppStateDB
from backend.api.schemas import (
    ChartLayout,
    LayoutCreateRequest,
    LayoutDeleteResponse,
    LayoutListResponse,
    LayoutUpdateRequest,
)

router = APIRouter(prefix="/api/layouts", tags=["layouts"])


def _get_db(request: Request) -> AppStateDB:
    return request.app.state.db


@router.get("", response_model=LayoutListResponse)
def list_layouts(request: Request) -> LayoutListResponse:
    """List all saved chart layouts with the default layout first."""
    db = _get_db(request)
    return LayoutListResponse(items=db.list_layouts())


@router.post("", response_model=ChartLayout, status_code=status.HTTP_201_CREATED)
def create_layout(payload: LayoutCreateRequest, request: Request) -> ChartLayout:
    """Create and persist a new saved chart layout."""
    db = _get_db(request)
    return db.create_layout(payload)


@router.put("/{layout_id}", response_model=ChartLayout)
def update_layout(
    layout_id: str,
    payload: LayoutUpdateRequest,
    request: Request,
) -> ChartLayout:
    """Update an existing saved chart layout."""
    db = _get_db(request)
    updated = db.update_layout(layout_id, payload)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Layout '{layout_id}' not found")
    return updated


@router.delete("/{layout_id}", response_model=LayoutDeleteResponse)
def delete_layout(layout_id: str, request: Request) -> LayoutDeleteResponse:
    """Delete a saved chart layout by id."""
    db = _get_db(request)
    deleted = db.delete_layout(layout_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Layout '{layout_id}' not found")
    return LayoutDeleteResponse(deleted=True, id=layout_id)
