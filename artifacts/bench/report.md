# EdgeMem Benchmark Report (512MB-IoT, seed=101)

## Comparative Results

| Scenario | Policy | OOMs | p50 (ms) | p95 (ms) | p99 (ms) | SLA Viol % | Peak RSS (MiB) | Switches | Thrash | Faults | Throughput (rps) | Acc Loss | Energy (J) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| steady | static | 0 | 62.5 | 112.8 | 115.3 | 0.0% | 240.0 | 0 | 0.000 | 1772 | 5.7 | 0.0028 | 73.2 |
| steady | rule_based | 0 | 21.2 | 48.7 | 57.5 | 0.0% | 164.0 | 13 | 0.615 | 134 | 5.7 | 0.0591 | 25.5 |
| steady | learned | 0 | 60.9 | 112.7 | 115.2 | 0.0% | 240.0 | 4 | 0.786 | 1538 | 5.7 | 0.0090 | 67.7 |
| bursty | static | 64 | 83.4 | 139.7 | 141.1 | 18.3% | 240.0 | 0 | 0.000 | 1944 | 9.3 | 0.0026 | 148.6 |
| bursty | rule_based | 0 | 16.5 | 48.6 | 63.3 | 0.0% | 154.0 | 20 | 0.500 | 198 | 9.3 | 0.0712 | 37.8 |
| bursty | learned | 0 | 15.2 | 39.3 | 87.3 | 0.0% | 230.0 | 2 | 0.786 | 162 | 9.3 | 0.0795 | 36.2 |
| leaking_neighbour | static | 122 | 81.5 | 139.6 | 141.6 | 19.8% | 240.0 | 0 | 0.000 | 1908 | 6.5 | 0.0028 | 103.7 |
| leaking_neighbour | rule_based | 0 | 16.1 | 44.6 | 63.3 | 0.0% | 225.0 | 10 | 0.800 | 144 | 6.5 | 0.0763 | 26.2 |
| leaking_neighbour | learned | 0 | 36.6 | 103.0 | 114.8 | 0.0% | 216.0 | 2 | 0.786 | 738 | 6.5 | 0.0506 | 46.2 |
| thermal_throttling | static | 0 | 78.0 | 146.3 | 149.2 | 17.2% | 240.0 | 0 | 0.000 | 2160 | 8.3 | 0.0025 | 132.4 |
| thermal_throttling | rule_based | 0 | 18.8 | 48.8 | 53.5 | 0.0% | 153.0 | 5 | 0.000 | 62 | 8.3 | 0.0750 | 36.3 |
| thermal_throttling | learned | 0 | 19.2 | 70.6 | 113.0 | 0.0% | 240.0 | 2 | 0.786 | 368 | 8.3 | 0.0704 | 47.2 |
| low_battery | static | 0 | 68.7 | 114.7 | 116.6 | 0.0% | 240.0 | 0 | 0.000 | 1772 | 5.7 | 0.0028 | 78.7 |
| low_battery | rule_based | 0 | 15.7 | 38.7 | 54.3 | 0.0% | 153.0 | 5 | 0.000 | 62 | 5.7 | 0.0754 | 22.2 |
| low_battery | learned | 0 | 21.9 | 99.9 | 114.0 | 0.0% | 206.0 | 5 | 0.786 | 430 | 5.7 | 0.0552 | 32.8 |
| multi_model_contention | static | 135 | 92.0 | 154.5 | 155.9 | 23.0% | 240.0 | 0 | 0.000 | 2610 | 12.3 | 0.0027 | 222.7 |
| multi_model_contention | rule_based | 0 | 16.2 | 41.8 | 43.4 | 0.0% | 77.0 | 2 | 0.000 | 40 | 12.3 | 0.0827 | 47.6 |
| multi_model_contention | learned | 0 | 16.2 | 41.8 | 43.4 | 0.0% | 77.0 | 2 | 0.786 | 36 | 12.3 | 0.0827 | 47.5 |

## Plots

- `artifacts/bench/plots/oom_and_peak_rss.png`
- `artifacts/bench/plots/p99_latency_and_accuracy.png`
- `artifacts/bench/plots/leaking_neighbour_timeline.png`
