from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkConfig:
    model: str = 'llama3.1:8b'
    base_url: str = 'http://localhost:11434'
    context: int = 4096
    max_tokens: int = 128
    temperature: float = 0.2
    seed: int = 42
    timeout: float = 120
    keep_alive: str = '5m'

    def __post_init__(self):
        if not self.model.strip() or self.context < 1 or not 0 < self.max_tokens < self.context or not 0 < self.timeout <= 600 or not 0 <= self.temperature <= 2:
            raise ValueError('Invalid benchmark configuration')

    def payload(self, prompt: str) -> dict:
        return dict(model=self.model, prompt=prompt, stream=True,
                    keep_alive=self.keep_alive, options=dict(num_ctx=self.context,
                    num_predict=self.max_tokens, temperature=self.temperature, seed=self.seed))
