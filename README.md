# mlb-predictor

Previsão da probabilidade de vitória em jogos da MLB, com app Streamlit. Spec: [`docs/SPEC.md`](docs/SPEC.md).

**App:** https://mlb-predictor-ett8sdec9t89bgxwancwco.streamlit.app/ (Streamlit Community Cloud, ramo `main`, ficheiro `app/streamlit_app.py`, Python 3.12). Até ao Opening Day de 2027 mostra a época de 2026 simulada; os crons ligam-se com a variável `PIPELINE_ENABLED=true` (ver abaixo).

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
uv run mlb-predictor load-history --first 2015 --last 2026     # carga histórica: 1 pedido por época
uv run mlb-predictor update                                    # atualização diária (de onde o armazenamento parou até hoje, ET)
uv run mlb-predictor update --now 2026-07-18T04:00:00-04:00    # o mesmo, numa hora simulada
uv run mlb-predictor ingest --date 2026-07-04                  # um dia (ou --from D --to D)
uv run mlb-predictor ingest --date 2026-07-04 --replay DIR     # respostas gravadas
uv run mlb-predictor ingest --date 2026-07-04 --record tests/fixtures/statsapi --data-dir /tmp/x  # grava fixtures
uv run mlb-predictor stats --date 2026-07-04                   # boxscores dos jogos já ingeridos e terminados
uv run mlb-predictor stats --first 2015 --last 2026 --workers 8 --min-interval 0.1  # carga histórica (retomável)
```

Só entram jogos da época regular (R) e do pós-época (F, D, L, W); Spring Training (S), exibições (E) e o All-Star Game (A) ficam de fora.

Tabelas: `games` (estado, resultado, estádio, doubleheader, lançadores titulares, `rescheduled_from_date` dos jogos de compensação, `resumed_on` dos jogos suspensos, indicadores `season_2020` e `rules_2023`), `teams`, `players`, `lineups` (lineups publicados: uma linha por lugar no batting order; sem linhas = lineup ainda não confirmado), `pitcher_appearances` e `batter_games` (linhas de cada lançador e batedor por jogo, do boxscore; `sequence` 1 = titular) e `odds` (definida, vazia). O uso do bullpen por dia sai de `pitcher_appearances` (`mlb_predictor.bullpen`: `bullpen_usage`, `reliever_usage`).

Os jogos e lineups vêm de um pedido ao calendário por intervalo; as estatísticas por jogo exigem um pedido de boxscore por jogo (`stats`, depois de `ingest`/`update`), que salta os jogos já carregados. Os dados de 2015 a 2026 estão em `data/`, no repositório.

Notas sobre a API:

- Um jogo adiado fica na data em que foi realmente jogado (`official_date`), com estado Final; os cancelados e (presumivelmente) os adiados ainda sem nova data (`status_code` D / C) ficam com o seu estado e motivo (`status_reason`).
- Um jogo suspenso fica no dia em que começou (`official_date`, `start_time`), com `resumed_on` = dia em que acabou; ingerir o dia da retoma atualiza o resultado.
- Os titulares vêm do `probablePitcher` do calendário: antes do jogo são os prováveis; depois do jogo a API mostra quem realmente começou (incluindo openers). Faltam em ~0,1% dos jogos jogados.

## Workflows agendados (GitHub Actions)

Três workflows chamam o pipeline (`mlb-predictor run`) e um quarto o retreino (`mlb-predictor retrain`); todos fazem commit do que mudou em `data/` (a app lê os dados do repositório). O trabalho comum está em `.github/workflows/pipeline.yml`.

| Workflow | Modo | Hora ET | Cron (UTC) | Guarda |
|---|---|---|---|---|
| `morning.yml` | `morning` | 10:05 | `5 14,15 * * *` | `--expect-et-hour 10` |
| `lineup.yml` | `lineup` | 11:05–22:05, de hora a hora | `5 15-23,0-3 * * *` | `--expect-et-hour 11-22` |
| `night.yml` | `night` | 04:05 | `5 8,9 * * *` | `--expect-et-hour 4` |
| `retrain.yml` | `retrain` | 05:05 | `5 9,10 * * *` | `--expect-et-hour 5` |

O retreino corre todos os dias depois da noite, mas só treina uma versão nova quando a cadência escolhida pelo backtest o pede (com a cadência `season`, uma vez por ano, na primeira execução de janeiro); nos outros dias diz "nothing to do" e não há commit.

As execuções de lineup atualizam o estado dos jogos de hora a hora (agendado, a decorrer, ...), mas só fazem commit quando escreveram previsões finais novas: o estado dos jogos fica para a execução da noite, que regista os resultados. Assim o histórico do git não cresce ~8 commits por dia só com mudanças de estado.

O cron do GitHub é em UTC e não conhece a hora de verão, por isso dispara nos dois desvios de Nova Iorque (EDT, UTC−4, e EST, UTC−5); a execução que cai fora da hora ET pretendida sai logo, sem tocar em nada. O minuto 5 dá margem aos atrasos do agendador do GitHub (a guarda só olha para a hora). Os quatro workflows partilham um grupo de `concurrency` (`pipeline-data`), para que nunca corram dois ao mesmo tempo nem façam push em conflito; o commit é feito mesmo que um jogo falhe (`if: always()`), só se `data/` mudou, com `git pull --rebase` antes do push. Fora da época o pipeline não escreve nada e não há commit.

### Disparo manual (simulação)

Em Actions › (workflow) › Run workflow:

- `now`: instante simulado em ISO 8601 (por exemplo `2026-07-18T04:00:00-04:00`); vazio = hora real.
- `dry_run` (ligado por defeito): mostra as alterações em `data/` sem fazer commit. Desligue-o para fazer commit (por exemplo, para recuperar uma execução falhada).
- `check_hour` (ligado por defeito): aplica a guarda da hora ET como a execução agendada; desligue-o para correr a qualquer hora.
- `force` (só `retrain.yml`, desligado por defeito): treina uma versão nova mesmo que a cadência não a peça.

O mesmo, localmente: `uv run mlb-predictor run --mode night --expect-et-hour 4 --now 2026-07-18T04:00:00-04:00 --data-dir /tmp/copia-de-data`.

### Ativar os crons no Opening Day

Os `schedule:` estão nos ficheiros, mas o job só corre em execuções agendadas quando a variável do repositório `PIPELINE_ENABLED` é `true` (até lá, o GitHub mostra-as como *skipped*, sem gastar minutos). Para ativar:

1. Settings › Secrets and variables › Actions › Variables › New repository variable: nome `PIPELINE_ENABLED`, valor `true` (ou `gh variable set PIPELINE_ENABLED --body true`).
2. Confirmar em Settings › Actions › General › Workflow permissions que o `GITHUB_TOKEN` pode escrever ("Read and write permissions"), ou que a política da organização permite o `permissions: contents: write` dos workflows; se `main` tiver proteção de ramo, permitir o push do `github-actions[bot]`.
3. No dia, verificar a primeira execução de `morning.yml` em Actions (ou disparar à mão com `dry_run` desligado).

Para desligar, apagar a variável ou pô-la a `false`. Notas: o GitHub só corre `schedule` no ramo por defeito, e desativa os agendamentos de repositórios públicos sem atividade durante 60 dias (se isso acontecer fora da época, reativar em Actions › workflow › Enable workflow).
## Simulação da época de 2026

```sh
uv run mlb-predictor simulate --from 2026-03-25 --to 2026-11-01 --retrain-days 7   # como a de 2026
uv run mlb-predictor simulate --from 2026-07-18 --to 2026-07-19 --model elo --retrain-days 1
```

`simulate` (`mlb_predictor.simulation`) corre o pipeline dia a dia como se fosse ao vivo: noite às 04:00 ET, retreino às 05:00 ET (no primeiro dia e depois de `--retrain-days` em `--retrain-days` dias; sem `--retrain-days`, no início de cada período da cadência escolhida pelo backtest, como em produção; a versão fica com `trained_at` = esse instante), manhã às 10:00 ET e lineup de hora a hora entre as 11:00 e as 22:00 ET, sempre com um `FixedClock`. A fonte de dados é um replay do próprio armazenamento (`StoreReplaySource`) que só mostra o que se sabia nesse instante: antes do primeiro lançamento o jogo está agendado, sem resultado; depois está a decorrer; o resultado só aparece às 04:00 ET do dia seguinte. Aproximações: os titulares prováveis são os titulares guardados (os que realmente começaram, ~0,3% diferem do anunciado); o lineup conta como publicado 3 h antes do jogo; um jogo adiado e depois jogado só aparece no dia em que foi jogado. Os runs escrevem numa cópia do armazenamento (`--work-dir`, por defeito temporária); no fim só as previsões e as versões novas são acrescentadas a `data/` (nunca se reescreve uma previsão existente).

Resultado em `data/` (LightGBM, retreino semanal: 32 versões; a simulação de 2026 foi corrida com `--retrain-days 7`, antes de o backtest de cadência estar feito, enquanto a produção usa a cadência que o backtest escolheu, `season`, um retreino por ano; no backtest a diferença é pequena, semanal −0,0007 de log-loss por jogo): 207 dias, 2469 jogos, 4938 previsões (manhã + final), taxa de acerto 56,0% (manhã; log-loss 0,6827, Brier 0,2448) e 55,9% (final; 0,6830). As previsões de 2026 em `data/predictions` vêm desta simulação (`made_at` = instante simulado, versões `lightgbm-2026MMDDT090000Z`); as execuções reais começam em 2027 e não colidem com elas (chave = jogo + tipo).

## App

```sh
uv run streamlit run app/streamlit_app.py      # http://localhost:8501 ; ?data=2026-07-18 mostra um dia de 2026
```

A app (`app/`, páginas em `app/views/`) só lê o armazenamento (`data/`, ou `MLB_PREDICTOR_DATA_DIR`) através de `mlb_predictor.app_data`; nunca calcula previsões. Página Hoje: jogos do dia (ET), probabilidades, titulares, previsão da manhã ou final, hora no fuso escolhido (por defeito Europe/Lisbon), baixa confiança, adiados/cancelados, resultados de ontem com acerto, e fora da época a data de abertura da próxima época.
