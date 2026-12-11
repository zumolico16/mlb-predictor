# mlb-predictor

Previsão da probabilidade de vitória em jogos da MLB, com app Streamlit. Spec: [`docs/SPEC.md`](docs/SPEC.md).

## Como correr

É preciso ter o [`uv`](https://docs.astral.sh/uv/). O `uv` instala o Python 3.12 (fixado em `.python-version`) se ainda não existir.

```sh
uv sync                    # cria o .venv com as dependências do uv.lock
uv run pytest              # testes (não usam rede)
uv run ruff check          # lint
uv run ruff format         # formata (a CI corre `ruff format --check`)
```

A CI (`.github/workflows/ci.yml`) corre `uv sync --locked`, lint, formatação e testes em cada push para `main` e em cada PR. Ao mudar dependências, use `uv add` / `uv remove` e faça commit do `uv.lock`.

## Relógio

Todo o código que depende da hora atual recebe um `Clock` (`mlb_predictor.clock`) em vez de chamar `datetime.now()`. `SystemClock` dá a hora real; `FixedClock(instante)` fica parado num instante (simulação e testes). `now()` devolve sempre um `datetime` UTC com fuso; `to_et()` e `today_et()` convertem para a hora de Nova Iorque (o "dia de jogo" da MLB).

## Dados e ingestão

A fonte de dados MLB (`mlb_predictor.source`) esconde a MLB Stats API atrás de `MlbDataSource`. O transporte (`mlb_predictor.statsapi`) é real (`HttpTransport`, com limite de pedidos e repetições), de gravação ou de replay (respostas gravadas em `tests/fixtures/statsapi`). O armazenamento (`mlb_predictor.store`) são ficheiros Parquet em `data/` (uma pasta por tabela; `games/season=AAAA.parquet`, `teams/all.parquet`), consultados com DuckDB, com escrita idempotente por chave.

```sh
uv run mlb-predictor ingest --date 2026-07-04                  # API real -> data/
uv run mlb-predictor ingest --date 2026-07-04 --replay DIR     # respostas gravadas
uv run mlb-predictor ingest --date 2026-07-04 --record tests/fixtures/statsapi --data-dir /tmp/x  # grava fixtures
```

Só entram jogos da época regular (R) e do pós-época (F, D, L, W); Spring Training (S), exibições (E) e o All-Star Game (A) ficam de fora.
