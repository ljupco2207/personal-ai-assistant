import asyncio
import pytest
from personal_ai_assistant.security.security_gateway import SecurityContext, ToolRule, SecurityGateway, SecurityDenied
from personal_ai_assistant.security.guardrails import validate_input, redact_output
from personal_ai_assistant.capstone.tool_permissions import ToolPermission, ToolPermissionPolicy

class Backend:
    def __init__(self): self.calls = []
    async def execute(self, name, arguments):
        self.calls.append((name, arguments))
        return 'ok'

def setup(permission=ToolPermission.AUTO, validator=lambda a: set(a)=={'id'} and isinstance(a['id'], str)):
    backend, events = Backend(), []
    gateway = SecurityGateway(backend, ToolPermissionPolicy({'read': permission}), {'read': ToolRule(frozenset({'research'}), validator, lambda a:a['id'])}, events.append)
    return gateway, backend, events

@pytest.mark.parametrize('principal,agent,resources,name,args,permission', [
    ('','research',{'a'},'read',{'id':'a'},ToolPermission.AUTO),
    ('u','other',{'a'},'read',{'id':'a'},ToolPermission.AUTO),
    ('u','research',{'b'},'read',{'id':'a'},ToolPermission.AUTO),
    ('u','research',{'a'},'delete',{'id':'a'},ToolPermission.AUTO),
    ('u','research',{'a'},'read',{},ToolPermission.AUTO),
    ('u','research',{'a'},'read',{'id':1},ToolPermission.AUTO),
    ('u','research',{'a'},'read',{'id':'a'},ToolPermission.DENY),
    ('u','research',{'a'},'read',{'id':'a'},ToolPermission.APPROVAL),
    ('u','research',{'a'},'read',{'id':float('nan')},ToolPermission.AUTO),
])
def test_denied(principal,agent,resources,name,args,permission):
    gateway, backend, events = setup(permission)
    with pytest.raises(SecurityDenied):
        asyncio.run(gateway.execute(SecurityContext(principal,agent,frozenset(resources)),name,args))
    assert not backend.calls and len(events)==1 and not events[0].allowed

def test_allowed():
    gateway, backend, events = setup()
    assert asyncio.run(gateway.execute(SecurityContext('u','research',frozenset({'a'})),'read',{'id':'a'}))=='ok'
    assert len(backend.calls)==1 and events[0].allowed

def test_validator_failure():
    def broken(a): raise RuntimeError('secret')
    gateway, backend, events = setup(validator=broken)
    with pytest.raises(SecurityDenied, match='validation_failed'):
        asyncio.run(gateway.execute(SecurityContext('u','research',frozenset({'a'})),'read',{'id':'a'}))
    assert not backend.calls and 'secret' not in repr(events)

@pytest.mark.parametrize('value', ['', ' ', 'abcd', None])
def test_input(value):
    with pytest.raises(ValueError): validate_input(value,3)

def test_valid_input(): assert validate_input('abc',3)=='abc'
def test_redaction(): assert redact_output('token abc',('abc',))=='token [REDACTED]'
def test_invalid_secret():
    with pytest.raises(ValueError): redact_output('abc',('',))
