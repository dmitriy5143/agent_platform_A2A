# Agent Platform Level 3

Level 3 прототип агентной платформы с A2A Agent Registry, динамической регистрацией LLM-провайдеров, умной маршрутизацией, guardrails, token-based authorization, streaming-проксированием и расширенной наблюдаемостью.

## Что внутри

- `FastAPI` gateway с OpenAI-compatible `POST /v1/chat/completions`
- `A2A Agent Registry` с Agent Cards и API получения карточек
- runtime-регистрация LLM-провайдеров с `URL`, `priority`, лимитами и ценой токенов
- адаптеры для `OpenAI` и `Anthropic`
- балансировка `round_robin`, `smooth_weighted_round_robin`, `latency_based`, `health_aware`
- failover до первого байта стрима
- `Prometheus` метрики, `Grafana` dashboards и `MLflow` tracing
- OpenTelemetry-correlated request logging with trace/span IDs
- guardrails против prompt-injection и утечки секретов
- token-based auth для agent/llm/admin scopes
- встроенные load-test scenarios для throughput/latency/resilience проверки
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
- MLflow: [http://localhost:5001](http://localhost:5001)

Пример обычного запроса:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'authorization: Bearer agent-demo-token' \
  -H 'content-type: application/json' \
  -d '{
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "hello"}]
  }'
```

Пример streaming-запроса:

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H 'authorization: Bearer agent-demo-token' \
  -H 'content-type: application/json' \
  -d '{
    "model": "gpt-4o-mini",
    "stream": true,
    "messages": [{"role": "user", "content": "hello"}]
  }'
```

## API

- `POST /v1/chat/completions`
- `POST /v1/agents`
- `GET /v1/agents`
- `GET /v1/agents/{name}`
- `POST /v1/providers`
- `GET /v1/providers`
- `GET /v1/providers/{name}`
- `GET /health/live`
- `GET /health/ready`
- `GET /metrics`

## Security

- `agent` token нужен для `POST /v1/chat/completions` и `/v1/agents*`
- `llm` token нужен для `/v1/providers*`
- `admin` token может вызывать оба набора API
- `health` и `metrics` остаются без авторизации для мониторинга

По умолчанию локальный demo-режим использует:

- `agent-demo-token`
- `llm-demo-token`
- `admin-demo-token`

Для переопределения можно экспортировать переменные окружения или подготовить env-файл по шаблону [`.env.security.example`](/Users/dmitrijabovskij/Desktop/agent_platform/.env.security.example).

Guardrails блокируют:

- prompt-injection попытки (`ignore previous instructions`, `reveal system prompt`, `disable guardrails`)
- запросы на эксфильтрацию `.env`, API keys, токенов и других секретов
- явные secret-looking payloads (`sk-...`, `AKIA...`, private keys)

Дополнительные заголовки ответа gateway:

- `x-provider-name`
- `x-replica-group`
- `x-balancing-strategy`
- `x-request-id`

## Архитектура

```mermaid
flowchart LR
    Client["Client / SDK"] --> Gateway["FastAPI Gateway"]
    Gateway --> AgentRegistry["A2A Agent Registry"]
    Gateway --> ProviderRegistry["Provider Registry"]
    Gateway --> Router["Router<br/>model -> replica group"]
    Router --> Balancer["Balancer<br/>RR / SWRR / latency / health"]
    Balancer --> OpenAI["OpenAI adapter"]
    Balancer --> Anthropic["Anthropic adapter"]
    OpenAI --> MockOAI["Mock OpenAI replicas"]
    Anthropic --> MockAnth["Mock Anthropic replica"]
    Gateway --> Metrics["Prometheus metrics"]
    Gateway --> MLflow["MLflow traces"]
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
- первая ячейка подготавливает окружение notebook
- вторая ячейка прогоняет локальную детерминированную Stage 3 диагностику: auth, guardrails, registries, smart routing, failover, stream и security metrics
- третья ячейка проверяет локальное `MLflow` tracing
- четвёртая ячейка проверяет живой `Compose` observability stack, включая auth/guardrail paths
- пятая ячейка отдельно валидирует Grafana dashboards и provisioning
- шестая ячейка запускает live load-test suite и собирает throughput/p50/p95/provider distribution
- седьмая ячейка проверяет `OpenTelemetry` console exporter
- восьмая ячейка делает optional smoke через OpenRouter, если заполнен `.env.openrouter`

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
  -H 'authorization: Bearer agent-demo-token' \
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

```bash
python3 scripts/load_test_gateway.py --base-url http://127.0.0.1:8000 --output docs/load_testing_report.md
```

## Документация

- [Architecture and API](docs/architecture_and_api.md)
- [Deployment Notes](docs/deployment.md)
- [Testing Report](docs/testing_report.md)
- [Load Balancing Report](docs/load_balancing_report.md)
