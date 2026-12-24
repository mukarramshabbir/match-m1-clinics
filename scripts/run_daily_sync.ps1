$ErrorActionPreference = "Stop"
Set-Location "E:\Work\Upwork\usama ahmad\match-m1-clinics"

docker compose exec -T api python -m scripts.daily_vector_sync
docker compose exec -T redis redis-cli FLUSHALL