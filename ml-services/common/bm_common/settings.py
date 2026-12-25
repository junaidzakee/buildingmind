"""Settings shared by every Python service, read from BM_* environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServiceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BM_", extra="ignore")

    # PostgreSQL connection of this service's own login (least privilege).
    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "buildingmind"
    db_user: str = "bm_ingestion"
    db_password: str = ""

    # Files: repository-relative paths in mappings resolve against data_root's parent
    # convention (see resolve_data_path); derived artefacts go to artefact_root.
    repo_root: Path = Path(__file__).resolve().parents[3]
    artefact_root: Path = Path(__file__).resolve().parents[3] / "data" / "derived"

    # Service-to-service auth (ARCHITECTURE section 10). auth_enabled=False only for
    # local development and tests.
    auth_enabled: bool = True
    jwt_issuer: str = "http://localhost:8081/realms/buildingmind"
    jwt_jwks_url: str = "http://localhost:8081/realms/buildingmind/protocol/openid-connect/certs"
    jwt_audience: str | None = None
    # This service's own Keycloak client, for calls to other services (bm_common.service_token).
    # Unset means the service makes no authenticated calls.
    token_url: str = "http://localhost:8081/realms/buildingmind/protocol/openid-connect/token"
    client_id: str | None = None
    client_secret: str | None = None

    # Job worker (bm_common.jobs): how often a running job shows it is alive, and after how long
    # without a sign of life its worker is presumed dead and the job recovered.
    job_heartbeat_seconds: float = Field(default=30, gt=0)
    job_stale_after_seconds: float = Field(default=900, gt=0)

    @model_validator(mode="after")
    def _one_late_heartbeat_is_not_a_crash(self) -> ServiceSettings:
        if self.job_stale_after_seconds < 3 * self.job_heartbeat_seconds:
            raise ValueError("job_stale_after_seconds must be at least 3 times job_heartbeat_seconds, "
                             "or healthy jobs would be restarted")
        return self

    @property
    def dsn(self) -> str:
        return (f"host={self.db_host} port={self.db_port} dbname={self.db_name} "
                f"user={self.db_user} password={self.db_password} application_name=bm-{self.db_user}")

    def resolve_data_path(self, relative: str) -> Path:
        """Resolves a repository-relative path from a mapping and refuses anything outside the repo."""
        path = (self.repo_root / relative).resolve()
        if self.repo_root.resolve() not in path.parents and path != self.repo_root.resolve():
            raise ValueError(f"path escapes the repository: {relative}")
        return path


@lru_cache
def get_settings() -> ServiceSettings:
    return ServiceSettings()
