from datetime import datetime
from pydantic import BaseModel, ConfigDict

class GetCurrentTimeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


async def get_current_time(
    args: GetCurrentTimeArgs,
) -> dict[str, str]:
    now = datetime.now().astimezone()

    return {
        "current_time": now.isoformat(),
        "timezone": str(now.tzinfo),
    }