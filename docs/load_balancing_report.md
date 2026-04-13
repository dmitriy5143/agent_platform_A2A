# Load Balancing Comparison

| Strategy | Requests | Avg latency (ms) | p95 latency (ms) | Provider utilization |
| --- | ---: | ---: | ---: | --- |
| round_robin | 40 | 39.98 | 63.66 | `{"rr-fast": 20, "rr-slow": 20}` |
| smooth_weighted_round_robin | 40 | 29.83 | 63.75 | `{"weighted-fast": 30, "weighted-slow": 10}` |

Weighted routing sends more traffic to the faster replica, which lowers both average and p95 latency in this synthetic benchmark.