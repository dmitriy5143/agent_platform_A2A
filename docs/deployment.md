# Deployment Notes

## Local Docker Compose

Стек поднимается одной командой:

```bash
docker compose up --build
```

Сервисы:

- `gateway`
- `mock-openai-a`
- `mock-openai-b`
- `mock-anthropic-a`
- `prometheus`
- `grafana`

## Real providers profile

Для smoke-тестов с реальными API:

```bash
OPENAI_API_KEY=... ANTHROPIC_API_KEY=... docker compose --profile real up --build gateway-real
```

Этот профиль использует `config/providers.real.yaml`.

## OpenRouter profile

Если есть `OPENROUTER_API_KEY`, можно поднять OpenAI-compatible gateway поверх OpenRouter:

```bash
OPENROUTER_API_KEY=... docker compose --profile openrouter up --build gateway-openrouter
```

Профиль использует `config/providers.openrouter.yaml` и слушает `localhost:8006`.

## Операционные детали

- gateway использует один Python-образ и разные `uvicorn` команды для gateway и mock-сервисов;
- Prometheus скрейпит `gateway:8000/metrics`;
- Grafana провижинится двумя dashboard-ами из репозитория;
- базовый healthcheck gateway идёт через `/health/live`.
