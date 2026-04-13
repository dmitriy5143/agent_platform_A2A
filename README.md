# Agent Platform Level 1

Level 1 прототип агентной платформы с LLM-провайдерами, модельным роутингом, балансировкой, streaming-проксированием и базовой телеметрией.

## Что внутри

- `FastAPI` gateway с OpenAI-compatible `POST /v1/chat/completions`
- адаптеры для `OpenAI` и `Anthropic`
- балансировка `round_robin` и `smooth_weighted_round_robin`
- failover до первого байта стрима
- `Prometheus` метрики и `Grafana` dashboard
- OpenTelemetry-correlated request logging with trace/span IDs
- mock upstream providers для локального запуска и автотестов

## Быстрый старт

```bash
docker compose up --build
```

После старта будут доступны:

- gateway: [http://localhost:8000](http://localhost:8000)
- metrics: [http://localhost:8000/metrics](http://localhost:8000/metrics)
- Prometheus: [http://localhost:9090](http://localhost:9090)
- Grafana: [http://localhost:3000](http://localhost:3000)

Пример обычного запроса:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "hello"}]
  }'
```

Пример streaming-запроса:

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "gpt-4o-mini",
    "stream": true,
    "messages": [{"role": "user", "content": "hello"}]
  }'
```

## API

- `POST /v1/chat/completions`
- `GET /health/live`
- `GET /health/ready`
- `GET /metrics`

Дополнительные заголовки ответа gateway:

- `x-provider-name`
- `x-replica-group`
- `x-balancing-strategy`
- `x-request-id`

## Архитектура

```mermaid
flowchart LR
    Client["Client / SDK"] --> Gateway["FastAPI Gateway"]
    Gateway --> Router["Router<br/>model -> replica group"]
    Router --> Balancer["Balancer<br/>RR / SWRR"]
    Balancer --> OpenAI["OpenAI adapter"]
    Balancer --> Anthropic["Anthropic adapter"]
    OpenAI --> MockOAI["Mock OpenAI replicas"]
    Anthropic --> MockAnth["Mock Anthropic replica"]
    Gateway --> Metrics["Prometheus metrics"]
    Metrics --> Prom["Prometheus"]
    Prom --> Grafana["Grafana dashboard"]
```

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant R as Router/Balancer
    participant P as Provider
    C->>G: POST /v1/chat/completions (stream=true)
    G->>R: resolve model + choose replica
    R-->>G: provider selection
    G->>P: upstream streaming request
    P-->>G: first chunk
    G-->>C: first SSE chunk
    P-->>G: more chunks
    G-->>C: passthrough chunks
    P-->>G: finish / error
    G-->>C: [DONE] or close stream
```

## Тесты

```bash
python3 -m pip install -e '.[dev]'
pytest
```

Опционально:

- `pytest -m e2e`
- `pytest -m real_providers`

Ручная проверка через ноутбук:

- откройте [tests.ipynb](/Users/dmitrijabovskij/Desktop/agent_platform/tests.ipynb)
- первая ячейка прогоняет локальную детерминированную диагностику gateway, включая health, routing, failover, stream, metrics и JSON-логи с `trace_id`/`span_id`
- вторая ячейка делает optional smoke через OpenRouter, если заполнен `.env.openrouter`

## OpenRouter

Можно протестировать gateway через OpenRouter, не меняя код адаптера: OpenRouter работает как OpenAI-compatible upstream.

1. Заполните `.env.openrouter`:

```bash
cp .env.openrouter.example .env.openrouter
# затем вставьте ваш OPENROUTER_API_KEY в .env.openrouter
```

2. Поднимите отдельный профиль:

```bash
docker compose --profile openrouter up --build gateway-openrouter
```

3. Отправьте запрос в gateway:

```bash
curl -s http://localhost:8006/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "openai/gpt-4o-mini",
    "messages": [{"role": "user", "content": "hello from OpenRouter"}]
  }'
```

Пример конфигурации лежит в [config/providers.openrouter.yaml](/Users/dmitrijabovskij/Desktop/agent_platform/config/providers.openrouter.yaml). Теперь он поддерживает env-подстановки, поэтому модель и заголовки можно менять прямо через `.env.openrouter`:

- `OPENROUTER_MODEL`
- `OPENROUTER_BASE_URL`
- `OPENROUTER_HTTP_REFERER`
- `OPENROUTER_APP_TITLE`

## Benchmark

```bash
python3 scripts/benchmark_balancing.py --output docs/load_balancing_report.md
```

## Документация

- [Architecture and API](docs/architecture_and_api.md)
- [Deployment Notes](docs/deployment.md)
- [Testing Report](docs/testing_report.md)
- [Load Balancing Report](docs/load_balancing_report.md)
