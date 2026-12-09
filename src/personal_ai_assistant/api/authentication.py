"""Validate access tokens issued by a trusted issuer; no login endpoint."""
from dataclasses import dataclass
import jwt


@dataclass(frozen=True)
class JWTVerifier:
    secret: str
    issuer: str
    audience: str

    def __post_init__(self):
        if len(self.secret.encode()) < 32 or not self.issuer or not self.audience:
            raise ValueError('JWT configuration requires a 32-byte minimum secret, issuer and audience')

    def verify(self, token: str) -> str:
        claims = jwt.decode(token, self.secret, algorithms=['HS256'],
                            issuer=self.issuer, audience=self.audience,
                            options={'require': ['exp', 'sub', 'iss', 'aud', 'iat']})
        subject = claims['sub']
        if not isinstance(subject, str) or not subject.strip():
            raise jwt.InvalidTokenError('Invalid subject')
        return subject
