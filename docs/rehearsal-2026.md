# Ensaio geral dos workflows com a época de 2026 (issue #23)

Quatro semanas de 2026 (1 a 28 de junho, mais a madrugada de 29 de junho, que regista os resultados do dia 28) corridas pelos quatro workflows agendados, como se fossem ao vivo, e a app verificada no fim. Resultado: **sem nenhuma falha nem regra violada**.

## Como foi feito

O GitHub só dispara workflows a partir do ramo por defeito e o ensaio não podia tocar no GitHub, por isso os workflows foram tocados localmente pelo `scripts/rehearse.py`, tal como um runner os correria:

- **Agenda.** Cada entrada `cron` de `morning.yml`, `lineup.yml`, `night.yml` e `retrain.yml` (lidas do YAML) dispara nos seus instantes UTC, por ordem cronológica. Em junho (EDT) isso dá, por dia: manhã 2 disparos, lineup 13, noite 2, retreino 2.
- **Passos do job.** Cada disparo corre os passos do job comum (`.github/workflows/pipeline.yml`) com `bash --noprofile --norc -eo pipefail`, como no runner: "Run the pipeline" (o próprio script do YAML, com os inputs que o workflow chamador passa: `mode`, `expect-et-hour`, `check-hour`, `force`), "Show data changes" e "Commit data" (`git add`/`commit`, `git pull --rebase && git push` para um repositório bare local). O `now` de cada execução é o instante do cron (o equivalente a um disparo manual com `now` e `check_hour` ligado), e a guarda `--expect-et-hour` decide se a execução corre.
- **Fonte de dados.** O `uv` é substituído por um script que chama o `mlb-predictor` deste checkout e acrescenta `--replay-store data/` aos comandos `run` (opção nova): os jogos de `data/` são servidos como eram conhecidos nesse instante (`simulation.StoreReplaySource`): agendados antes do primeiro lançamento, lineups 3 h antes, resultado e box score (agora também servido pela fonte de replay) só às 04:00 ET do dia seguinte. Nenhum pedido à API ao vivo.
- **Repositório de dados.** Os workflows fazem commit numa cópia de `data/` cortada ao que se sabia antes de 1 de junho: jogos, lineups e box scores até 31 de maio; previsões, versões do modelo e vetores de features feitos antes disso. Os relatórios de backtest ficam (são o backtest que a página Modelo mostra). A cópia vive fora do repositório (`/tmp/rehearsal-2026-06`) e não é commitada.
- **Disparos manuais.** `retrain.yml` com `force` em 8 de junho às 05:30 ET (`check_hour` desligado, com commit); `morning.yml` em `dry_run` em 10 de junho às 09:30 ET (mostra as alterações e não faz commit; o workspace é deitado fora, como num runner).
- **Re-execuções.** Em 14, 28 e 29 de junho cada execução correu duas vezes seguidas (como um "Re-run" no GitHub).

Comando:

```
uv run python scripts/rehearse.py --from 2026-06-01 --to 2026-06-28 \
    --work-dir /tmp/rehearsal-2026-06 --force-retrain 2026-06-08T05:30:00-04:00 \
    --dry-run-morning 2026-06-10T09:30:00-04:00 --rerun-days 2026-06-14,2026-06-28,2026-06-29
```

Demorou 45 minutos (4 núcleos). O resumo completo fica em `summary.json` na pasta de trabalho e cada execução numa linha de `<pasta>-runs.jsonl`. `act` não foi usado: não há daemon Docker neste ambiente.

## Resultados

### Execuções

| Workflow | Disparos agendados | Parados pela guarda | Re-execuções | Manuais | Commits | Falhas | Duração média de uma execução |
|---|---:|---:|---:|---:|---:|---:|---:|
| `night.yml` | 58 | 29 (+3 em re-execuções) | 6 | – | 28 | 0 | 4,2 s |
| `retrain.yml` | 58 | 29 (+3) | 6 | 1 (`force`) | 1 | 0 | 2,9 s (11,6 s a treinar) |
| `morning.yml` | 56 | 28 (+2) | 4 | 1 (`dry_run`) | 28 | 0 | 23,4 s (máx. 41 s) |
| `lineup.yml` | 364 | 28 (+2) | 26 | – | 231 | 0 | 4,3 s (máx. 15 s) |

- **Guarda da hora ET:** em cada um dos 28 dias, cada workflow correu exatamente nas horas ET pretendidas (noite 04:05, retreino 05:05, manhã 10:05, lineup 11:05–22:05, 12 execuções) e o disparo do outro desvio (05:05, 06:05, 11:05 e 23:05 ET em EDT) saiu logo ("not the expected hour"), em 1,6 s, sem tocar em nada e sem commit.
- **288 commits** no total, todos de execuções que mudaram `data/`. Não houve commit nas execuções paradas pela guarda, no retreino "nothing to do", no `dry_run`, na noite de 1 de junho (os resultados de 31 de maio já estavam na cópia) nem em nenhuma das 42 re-execuções.
- **Retreino:** cadência escolhida pelo backtest = `season`, por isso o retreino agendado disse "nothing to do" todos os dias (a versão ativa em 1 de junho era `lightgbm-20260527T090000Z`, da simulação). O disparo manual com `force` treinou `lightgbm-20260608T093000Z` (2015–2026, com os resultados conhecidos às 05:30 ET de 8 de junho) em 11,6 s, fez commit de `data/models` e `data/features`, e passou a ser a versão ativa das previsões seguintes.
- **`dry_run`:** a execução escreveu 15 previsões da manhã no workspace, o passo "Show data changes" mostrou `data/games` e `data/predictions` alterados, e não houve commit; a execução agendada das 10:05 escreveu-as depois.

### Previsões e resultados

| | Valor |
|---|---:|
| Jogos de 1 a 28 de junho | 366 (todos elegíveis, nenhum adiado ou cancelado) |
| Previsões da manhã | 366: uma por jogo, todas às 10:05 ET do dia do jogo |
| Previsões finais | 366: uma por jogo, todas antes do primeiro lançamento, entre as 11:05 e as 22:05 ET |
| Jogos sem previsão final | 0 |
| Previsões de baixa confiança | 0 |
| Versões usadas | `lightgbm-20260527T090000Z` (184 previsões, até 8 de junho), `lightgbm-20260608T093000Z` (548) |
| Resultados registados pela noite | 366 de 366, iguais aos de `data/` (estado, resultado, vencedor) |
| Box scores carregados pela noite | 366 de 366 |
| Linhas de jogos diferentes de `data/` no fim | 0 |

Verificações, todas cumpridas:

- **Previsões só acrescentadas:** depois de cada uma das 580 execuções, nenhuma previsão (jogo, tipo) já gravada mudou nem desapareceu.
- **Uma previsão da manhã e no máximo uma final por jogo elegível**, sem previsões de outros jogos; sem chaves duplicadas.
- **Re-execuções sem duplicados:** nenhuma das 42 re-execuções mudou dados nem fez commit.
- **Reprodutível:** um primeiro ensaio igual (antes de uma correção na verificação da app) deu exatamente as mesmas 2506 previsões (instante, versão e probabilidade).

Comparação com a simulação da época (`mlb-predictor simulate`, que já está em `data/`): diferença absoluta média na probabilidade de 0,0038 nas previsões da manhã (máx. 0,033) e 0,0031 nas finais (máx. 0,012). As diferenças vêm de o ensaio prever às hh:05 em vez de hh:00 e de usar, a partir de 8 de junho, a versão treinada pelo disparo manual em vez das versões semanais da simulação (a simulação de 2026 retreinou todas as semanas, com `--retrain-days 7`; a produção, e o ensaio, seguem a cadência escolhida pelo backtest, `season`, e o `simulate` passou a usá-la por defeito); 24 previsões são idênticas às da simulação.

Qualidade em junho (366 jogos, amostra pequena; os visitados ganharam 48%): manhã log-loss 0,6970, Brier 0,2519, acerto 51,4%; final 0,6974, 0,2521, 51,1%. A simulação, nos mesmos jogos: manhã 0,6975 / 0,2521 / 52,5%, final 0,6978 / 0,2523 / 51,1%. Junho de 2026 foi um mês mau para o modelo nos dois casos (na época toda, a simulação tem 0,6827).

### A app sobre os dados do ensaio

Com `MLB_PREDICTOR_DATA_DIR` a apontar para os dados do ensaio, cada página foi renderizada com o `AppTest` do Streamlit, sem exceções nem erros:

- **Hoje** em 28 de junho: os 15 jogos, cada um com probabilidades, titulares e ligação "Detalhe do jogo".
- **Histórico:** manhã contra final em 1253 jogos com as duas previsões e resultado (as 887 de antes do ensaio, da simulação, mais as 366 do ensaio).
- **Modelo:** versão ativa `lightgbm-20260608T093000Z`, a treinada pelo ensaio.
- **Detalhe do jogo** (822795, Rangers–Blue Jays de 28 de junho): resultado final 3–2, as duas previsões, titulares e últimas saídas.

## Correções feitas pelo caminho

- **Navegação da app:** com as páginas numa pasta `app/pages/`, o Streamlit ativava o modo multipágina antigo: num servidor acabado de arrancar, abrir `/historico` diretamente mostrava os nomes dos ficheiros na barra lateral e o layout estreito. As páginas passaram para `app/views/`; agora qualquer URL mostra os títulos (Hoje, Detalhe do jogo, Histórico, Modelo) e o layout largo (verificado com Playwright num servidor novo).
- **Página Modelo:** falhava se a versão ativa tivesse sido treinada antes de haver resultados (sem épocas de treino); encontrado pelo teste do ensaio.
- **Fonte de replay:** passou a servir box scores a partir das linhas guardadas, só depois de o resultado ser conhecido, para que as noites do ensaio os carreguem como fariam da API.

## Observações

- O workflow de lineup faz muitos commits (231 em 4 semanas, ~8 por dia): além das previsões finais, cada execução atualiza o estado dos jogos do dia (agendado → a decorrer), o que muda `data/games`. É o comportamento pretendido (a app mostra o estado), mas aumenta o histórico do repositório: o repositório bare do ensaio tem 61 MB depois de 4 semanas (~15 MB são os dados iniciais), o que daria ~0,4 GB numa época inteira. Vale a pena reconsiderar antes do Opening Day (por exemplo, commit do lineup só quando há previsões novas, ou `data/` num ramo próprio).
- A previsão da manhã é a execução mais lenta (23 s em média, até 41 s: calcula as features dos jogos do dia). Tudo fica muito abaixo do `timeout-minutes` de 60.
- O ensaio corre os passos do job, mas não o `actions/checkout`, o `setup-uv` nem o `uv sync --locked`, nem as expressões `${{ }}` do GitHub (os inputs que os workflows passam ao job estão cobertos por `tests/test_workflows.py`, e o `actionlint` valida os ficheiros).
