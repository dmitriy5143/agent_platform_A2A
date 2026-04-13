# Testing Report

## Покрываемые сценарии

### Unit

- валидация конфигурации;
- `round_robin`;
- `smooth_weighted_round_robin`;
- model routing;
- нормализация Anthropic response;
- JSON logging context;
- OpenTelemetry trace/span correlation в JSON-логах;
- Prometheus metrics rendering.

### Integration

- маршрутизация OpenAI и Anthropic запросов;
- round-robin между равными репликами;
- weighted routing по статическим весам;
- non-stream passthrough;
- streaming passthrough и сохранение порядка чанков;
- failover до первого байта;
- отсутствие reroute после начала стрима;
- `/metrics` содержит ожидаемые счётчики и гистограммы.
- CPU метрика экспортируется в Prometheus.
- failover не раздувает client-side request counters.

### E2E / Optional

- `docker compose up --build` поднимает стек;
- gateway health endpoint доступен;
- запрос к `/v1/chat/completions` успешен;
- Prometheus и Grafana доступны;
- Prometheus health endpoint доступен;
- real provider smoke tests запускаются только при наличии секретов.

## Как запускать

```bash
pytest
pytest -m e2e
pytest -m real_providers
```
