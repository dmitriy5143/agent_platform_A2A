# Architecture and API

## Компоненты

- `gateway`: принимает OpenAI-compatible chat completion requests, выбирает replica group и конкретного upstream-провайдера.
- `router`: сначала резолвит `model -> replica_group`, затем отдаёт группу балансировщику.
- `balancer`: поддерживает `round_robin` и `smooth_weighted_round_robin`.
- `provider adapters`: переводят gateway-запрос в формат upstream API.
- `telemetry`: собирает latency/error/selection/in-flight/CPU метрики и структурированные JSON-логи.
- `observability`: OpenTelemetry span correlation для входящих запросов и response timing.
- `agent registry`: зарезервированный seam под следующие уровни платформы.

## Публичные API

### `POST /v1/chat/completions`

Вход: OpenAI-compatible payload.

Минимальный пример:

```json
{
  "model": "gpt-4o-mini",
  "messages": [
    { "role": "user", "content": "hello" }
  ],
  "stream": false
}
```

Особенности:

- при `stream=false` gateway возвращает обычный JSON-ответ;
- при `stream=true` gateway возвращает `text/event-stream`;
- для Anthropic upstream поток нормализуется в OpenAI-style SSE chunks;
- если upstream падает до первого байта, gateway делает один retry на другую реплику той же группы;
- если поток уже начался, reroute больше не выполняется.

### `GET /health/live`

Возвращает `{"status": "ok"}`.

### `GET /health/ready`

Возвращает `{"status": "ready"}`.

### `GET /metrics`

Prometheus exposition format.

## Конфигурация

Файл `config/providers.yaml`:

- `routes`: отображение `model/alias -> replica_group`
- `replica_groups`: стратегия балансировки по имени группы
- `providers`: список провайдеров

Поля провайдера:

- `name`
- `type`: `openai` или `anthropic`
- `base_url`
- `api_key_env`
- `headers`
- `models`
- `replica_group`
- `weight`
- `timeout`
- `enabled`

## Метрики

- `gateway_requests_total`
- `gateway_in_flight_requests`
- `gateway_request_latency_seconds`
- `gateway_time_to_first_byte_seconds`
- `gateway_stream_duration_seconds`
- `gateway_upstream_errors_total`
- `gateway_provider_selected_total`
- `gateway_cpu_usage_percent`

## Логи

Все логи сериализуются в JSON, коррелируются через OpenTelemetry span context и включают request context:

- `request_id`
- `path`
- `method`
- `trace_id`
- `span_id`
- `model`
- `provider`
- `replica_group`
- `strategy`
