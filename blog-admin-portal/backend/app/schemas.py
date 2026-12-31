from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["draft", "published"]


class PostBase(BaseModel):
    title: str = Field(default="", max_length=255)
    body: str = Field(default="", max_length=200_000)
    tags: str = Field(default="", max_length=500)
    status: Status = "draft"


class PostCreate(PostBase):
    pass


class PostUpdate(PostBase):
    pass


class PostOut(PostBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    updated_at: datetime


class SuggestRequest(BaseModel):
    # Caps what one request can send to the paid model.
    body: str = Field(max_length=50_000)
