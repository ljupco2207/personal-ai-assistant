"""Issue a local development token; never deploy as an identity provider."""
import argparse
import os
import time
import jwt
from personal_ai_assistant.api.authentication import JWTVerifier

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('subject')
    args = parser.parse_args()
    config = JWTVerifier(os.environ['ASSISTANT_JWT_SECRET'], 'assistant-dev', 'assistant-api')
    now = int(time.time())
    print(jwt.encode({'sub': args.subject, 'iss': config.issuer, 'aud': config.audience,
                      'iat': now, 'exp': now + 900}, config.secret, algorithm='HS256'))
