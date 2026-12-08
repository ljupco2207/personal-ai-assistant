import asyncio
from personal_ai_assistant.security.security_gateway import SecurityGateway, SecurityContext, ToolRule, SecurityDenied
from personal_ai_assistant.capstone.tool_permissions import ToolPermissionPolicy, ToolPermission

class DemoBackend:
    async def execute(self, name, arguments):
        return 'simulated read'

async def main():
    gateway = SecurityGateway(DemoBackend(), ToolPermissionPolicy({'read':ToolPermission.AUTO}), {'read':ToolRule(frozenset({'research'}),lambda a:set(a)=={'id'},lambda a:a['id'])}, print)
    context = SecurityContext('demo','research',frozenset({'document-a'}))
    for name, resource in [('read','document-a'),('read','document-b'),('delete','document-a')]:
        try: print(await gateway.execute(context,name,{'id':resource}))
        except SecurityDenied as exc: print('Blocked:',exc)

if __name__=='__main__': asyncio.run(main())
