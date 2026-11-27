import uuid

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    # Plain str: EmailStr/email-validator rejects .local and .test (documented default).
    email: str = Field(min_length=3, max_length=320)
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: "UserOut"


class UserOut(BaseModel):
    id: uuid.UUID
    email: str
    is_admin: bool
    model_config = {"from_attributes": True}
