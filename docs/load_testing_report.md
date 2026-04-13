# Load Testing Report

Base URL: `http://127.0.0.1:8000`

## baseline_round_robin

- Throughput: `15.652 req/s`
- Success rate: `1.0`
- p50 latency: `1149.455 ms`
- p95 latency: `1877.297 ms`
- Max latency: `2229.726 ms`
- Status counts: `{"200": 80}`
- Provider distribution: `{"openai-a": 40, "openai-b": 40}`

## latency_burst

- Throughput: `15.65 req/s`
- Success rate: `1.0`
- p50 latency: `1410.237 ms`
- p95 latency: `2200.785 ms`
- Max latency: `2700.69 ms`
- Status counts: `{"200": 96}`
- Provider distribution: `{"latency-b": 53, "latency-a": 43}`

## provider_failure_pressure

- Throughput: `14.881 req/s`
- Success rate: `1.0`
- p50 latency: `1417.215 ms`
- p95 latency: `2195.319 ms`
- Max latency: `3128.106 ms`
- Status counts: `{"200": 96}`
- Provider distribution: `{"health-aware-healthy": 96}`

## streaming_spike

- Throughput: `13.757 req/s`
- Success rate: `1.0`
- p50 latency: `656.692 ms`
- p95 latency: `1002.083 ms`
- Max latency: `1009.586 ms`
- Status counts: `{"200": 30}`
- Provider distribution: `{"openai-a": 15, "openai-b": 15}`
