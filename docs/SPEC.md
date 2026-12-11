# Spec: mlb-predictor

> Publicada como issue #1 (`ready-for-agent`): https://github.com/zumolico16/mlb-predictor/issues/1. O issue é a fonte de verdade; esta cópia é só de referência.

## Problem Statement

Quero saber, antes de cada jogo da MLB, qual a probabilidade honesta de cada equipa ganhar. As fontes que existem ou são opiniões sem números, ou modelos fechados que não consigo inspecionar, nem avaliar, nem aprender com eles. Quero um modelo meu, treinado com dados públicos, cujas previsões consiga ver numa app todos os dias. Quero também perceber porque é que o modelo prevê o que prevê e saber, com números, se está a acertar ao longo do tempo. No futuro quero poder comparar essas probabilidades com as odds das casas de apostas.

## Solution

Um sistema em Python que:

- Recolhe dados históricos e diários da MLB a partir de fontes gratuitas: MLB Stats API, Statcast via pybaseball e Retrosheet.
- Treina um modelo de probabilidade de vitória, primeiro uma baseline Elo e depois LightGBM calibrado. O modelo é validado walk-forward por época.
- Publica automaticamente, via GitHub Actions, duas previsões por jogo: uma de manhã, com os lançadores prováveis, e outra quando o lineup é confirmado. De noite regista os resultados.
- Mostra tudo numa app Streamlit pública, em português: os jogos de hoje, o detalhe de cada previsão, o histórico de acertos e as métricas do modelo.

O sistema tem de estar validado e pronto antes do Opening Day de 2027 (fim de março). Até lá é exercitado com os jogos de 2026 em modo de simulação.

## User Stories

### Previsões do dia

1. Como utilizador, quero ver a lista dos jogos de hoje com a probabilidade de vitória de cada equipa, para saber rapidamente quem é favorito.
2. Como utilizador, quero ver os lançadores titulares de cada jogo ao lado da previsão, para perceber o contexto principal do jogo.
3. Como utilizador, quero saber se uma previsão é a da manhã ou a final, com o lineup confirmado, para saber se é a versão definitiva.
4. Como utilizador, quero ver a hora de início de cada jogo no meu fuso horário, para saber quando acompanhar.
5. Como utilizador, quero que as previsões sem lançador titular anunciado venham marcadas como "baixa confiança", para não lhes dar o mesmo peso.
6. Como utilizador, quero que os jogos com opener tenham uma previsão que reflita isso, para que a previsão não assuma que o opener lança o jogo inteiro.
7. Como utilizador, quero ver os jogos adiados ou cancelados identificados como tal, para não os confundir com previsões válidas.
8. Como utilizador, quero que os doubleheaders apareçam como dois jogos distintos, cada um com a sua previsão.
9. Como utilizador, quero ver o resultado final dos jogos de ontem ao lado da previsão que foi feita, para ver logo se o modelo acertou.
10. Como utilizador, fora da época quero ver a data de abertura da próxima época e ser encaminhado para o Histórico e para o Modelo, para que a app não pareça avariada.
11. Como utilizador, quero que os jogos de postseason também tenham previsões, para acompanhar os playoffs.
12. Como utilizador, quero que os jogos de Spring Training e o All-Star Game não apareçam, porque não são representativos.

### Detalhe do jogo

13. Como utilizador, quero abrir o detalhe de um jogo e ver as principais features de cada equipa, para perceber em que se baseia a previsão.
14. Como utilizador, quero ver que fatores mais empurraram a probabilidade para cada lado (valores SHAP), para perceber o raciocínio do modelo.
15. Como utilizador, quero comparar a previsão da manhã com a final no mesmo jogo, para ver o efeito da confirmação do lineup.
16. Como utilizador, quero ver as estatísticas recentes do lançador titular, para avaliar a previsão com o meu próprio conhecimento.
17. Como utilizador, quero ver o estado do bullpen de cada equipa (uso nos últimos dias), para perceber o desgaste.
18. Como utilizador, quero ver o estádio e o seu efeito na produção ofensiva, para perceber o contexto do jogo.
19. Como utilizador, quero saber com que versão do modelo foi feita cada previsão, para poder comparar versões.

### Histórico e avaliação

20. Como utilizador, quero ver todas as previsões passadas lado a lado com os resultados reais, para avaliar o modelo fora da amostra.
21. Como utilizador, quero ver a taxa de acerto, o log-loss e o Brier score acumulados, para saber se o modelo é bom.
22. Como utilizador, quero ver a curva de calibração, para saber se "60%" significa mesmo que a equipa ganha cerca de 60% das vezes.
23. Como utilizador, quero filtrar o histórico por mês, por equipa e por versão do modelo, para encontrar pontos fortes e fracos.
24. Como utilizador, quero separar no histórico as previsões da manhã das finais, para medir o valor da informação do lineup.
25. Como utilizador, quero ver as previsões de baixa confiança avaliadas à parte, para saber se a marca é justificada.

### Modelo

26. Como utilizador, quero ver as métricas do backtest walk-forward por época, para saber o desempenho esperado.
27. Como utilizador, quero ver o LightGBM comparado com a baseline Elo, para saber se a complexidade compensa.
28. Como utilizador, quero ver o resultado do backtest da cadência de retreino, para perceber porque é que se escolheu essa cadência.
29. Como utilizador, quero ver a data do último treino e a versão ativa do modelo, para saber se o modelo está atualizado.

### Desenvolvedor: dados

30. Como desenvolvedor, quero ingerir os jogos, resultados, lançadores e estatísticas de 2015 a 2026 para um armazenamento local em Parquet/DuckDB, para treinar e consultar sem servidor.
31. Como desenvolvedor, quero que a ingestão seja idempotente e incremental, para poder voltar a corrê-la sem duplicar dados.
32. Como desenvolvedor, quero uma fonte de dados MLB substituível, para que os testes usem respostas gravadas e não dependam da rede.
33. Como desenvolvedor, quero que a época de 2020 (60 jogos) e a mudança de regras de 2023 fiquem identificadas nos dados, para que o modelo as possa tratar.
34. Como desenvolvedor, quero uma tabela de odds já definida no esquema mas vazia, para ativar a comparação com as odds no futuro sem migrações dolorosas.
35. Como desenvolvedor, quero respeitar os limites de pedidos das fontes gratuitas, para não ser bloqueado.

### Desenvolvedor: features e modelo

36. Como desenvolvedor, quero que cada feature seja calculada só com informação disponível antes da hora de referência, para garantir que não há fuga de dados.
37. Como desenvolvedor, quero que no início da época as features partam da época anterior e sejam substituídas gradualmente pelos números da época atual, para lidar com o arranque frio.
38. Como desenvolvedor, quero que os novatos sem histórico na MLB recebam a média da liga para a sua posição, para não haver valores em falta.
39. Como desenvolvedor, quero que, sem titular anunciado, a feature do lançador use as médias da rotação e do bullpen da equipa, e que a previsão fique marcada como baixa confiança.
40. Como desenvolvedor, quero que nos jogos com opener a feature do lançador seja uma média ponderada pelos innings esperados de cada um.
41. Como desenvolvedor, quero uma baseline Elo com vantagem de jogar em casa, para ter um número a bater.
42. Como desenvolvedor, quero um modelo LightGBM calibrado (isotonic ou Platt), para produzir probabilidades honestas.
43. Como desenvolvedor, quero dar mais peso às épocas recentes no treino e ter uma variável de época, para acompanhar a evolução da liga.
44. Como desenvolvedor, quero que cada modelo treinado fique versionado e com metadados (data, épocas de treino, métricas), para ser reprodutível.
45. Como desenvolvedor, quero calcular os valores SHAP de cada previsão e guardá-los, para que a app os mostre sem fazer cálculos.

### Desenvolvedor: avaliação

46. Como desenvolvedor, quero correr uma avaliação walk-forward (treinar até N-1, testar em N) para qualquer intervalo de épocas e configuração de modelo, e receber um relatório de métricas.
47. Como desenvolvedor, quero comparar no backtest a cadência de retreino diária, semanal, mensal e por época, para escolher a mais rápida que traga uma melhoria mensurável (semanal por defeito).
48. Como desenvolvedor, quero que os relatórios de avaliação sejam guardados, para que a página Modelo os mostre.

### Desenvolvedor: pipeline e operação

49. Como desenvolvedor, quero uma execução às 10:00 ET que publique as previsões da manhã para os jogos do dia.
50. Como desenvolvedor, quero uma execução de hora a hora, das 11:00 às 22:00 ET, que publique a previsão final dos jogos que já têm lineup confirmado e ainda não foram atualizados.
51. Como desenvolvedor, quero uma execução às 04:00 ET que registe os resultados e as estatísticas do dia anterior.
52. Como desenvolvedor, quero que fora da época as execuções saiam sem fazer nada, para não gastar recursos nem falhar.
53. Como desenvolvedor, quero um workflow de retreino com a cadência escolhida, que também possa ser disparado à mão.
54. Como desenvolvedor, quero correr o pipeline com uma data e hora simuladas, para testar de ponta a ponta com os jogos de 2026 antes do Opening Day.
55. Como desenvolvedor, quero que nenhuma previsão publicada seja alterada depois, só acrescentada, para que o histórico seja confiável.
56. Como desenvolvedor, quero que cada previsão registe a hora em que foi feita, a versão do modelo e o tipo (manhã ou final).
57. Como desenvolvedor, quero que repetir a mesma execução não duplique previsões nem resultados.
58. Como desenvolvedor, quero que uma falha de uma fonte de dados num jogo não impeça as previsões dos outros jogos.
59. Como desenvolvedor, quero que os workflows façam commit dos dados atualizados no repositório, para que a app no Streamlit Cloud os leia.
60. Como desenvolvedor, quero que o projeto use Python 3.12 com `uv`, `pytest` e `ruff`, para ter um ambiente reprodutível e consistente.

## Implementation Decisions

### Âmbito e plataforma
- Só MLB, época regular e postseason. Spring Training e All-Star Game ficam excluídos.
- O alvo é a probabilidade de vitória de cada equipa (moneyline).
- Tudo gratuito: fontes de dados públicas, GitHub Actions num repositório público (`zumolico16/mlb-predictor`) e Streamlit Community Cloud.
- Python 3.12 gerido com `uv`, mais `pytest` e `ruff`. Código e identificadores em inglês; interface da app em português, com os termos de baseball em inglês.

### Módulos
- **Fonte de dados MLB (interface substituível).** Esconde a MLB Stats API, a pybaseball/Statcast e a Retrosheet atrás de uma interface única: calendário e estado dos jogos, lançadores prováveis, lineups confirmados, resultados, estatísticas de lançadores e batedores, e uso do bullpen. Tem uma implementação real e uma implementação de replay que serve respostas gravadas. Trata dos limites de pedidos e das repetições.
- **Relógio.** Fornece a data e hora de referência. Em produção é o tempo real; em simulação e nos testes é fixado. Todas as decisões que dependem do tempo passam por aqui.
- **Armazenamento.** Ficheiros Parquet consultados com DuckDB. Entidades: jogos (com tipo de jogo, estado, estádio e indicadores de 2020 e de regras pós-2023), equipas, jogadores, aparições de lançadores, lineups, estatísticas por jogo, features calculadas, modelos (versão e metadados), previsões, resultados, relatórios de avaliação e odds (vazia). As previsões só são acrescentadas, nunca alteradas. A escrita é idempotente.
- **Ingestão.** Carga histórica de 2015 a 2026 e atualização incremental diária, sobre a fonte de dados e o armazenamento.
- **Features.** Recebe um jogo e uma hora de referência e devolve o vetor de features, usando só dados anteriores a essa hora. Inclui o lançador titular, o ataque da equipa, o bullpen e o seu desgaste, o fator do estádio, o descanso, a forma recente, a vantagem de jogar em casa e a época. Trata do arranque frio (substituição gradual da época anterior pela atual), dos novatos (média da liga por posição), dos titulares TBD (médias da equipa e baixa confiança) e dos openers (média ponderada pelos innings esperados).
- **Modelos.** Interface comum de treino e previsão. Duas implementações: Elo com vantagem de casa, e LightGBM com pesos por época e calibração final (isotonic ou Platt). Os modelos treinados são versionados com metadados, e o LightGBM produz valores SHAP por previsão.
- **Avaliação walk-forward.** Recebe um intervalo de épocas e uma configuração (modelo e cadência de retreino) e devolve um relatório com log-loss, Brier, taxa de acerto e calibração por época. É usada para comparar com a baseline e para escolher a cadência de retreino.
- **Pipeline de previsão.** Um ponto de entrada com três modos: manhã, lineup e noite. Depende do relógio, da fonte de dados e do armazenamento. Fora da época termina sem fazer nada. Isola falhas por jogo.
- **Treino.** Retreina com a cadência escolhida pelo backtest (semanal por defeito) e regista a nova versão como ativa.
- **App Streamlit.** Só lê o armazenamento, nunca calcula previsões. Quatro páginas: Hoje, Detalhe do jogo, Histórico e Modelo.
- **Workflows do GitHub Actions.** Manhã às 10:00 ET, lineup de hora a hora entre as 11:00 e as 22:00 ET, noite às 04:00 ET, e retreino (agendado e manual). Cada um chama o pipeline ou o treino e faz commit dos dados atualizados. Os horários em ET têm em conta a hora de verão: o cron em UTC cobre os dois desvios, e o pipeline confirma a hora local.

### Contrato de uma previsão
Cada previsão guarda: o identificador do jogo, o tipo (manhã ou final), a hora em que foi feita, a versão do modelo, a probabilidade de vitória de cada equipa, os lançadores considerados, a marca de baixa confiança e os valores SHAP principais. O resultado real liga-se depois, pelo identificador do jogo.

### Faseamento (marcos até ao Opening Day de 2027)
1. Ingestão de dados de 2015 a 2026, com testes
2. Baseline Elo e avaliação walk-forward
3. Features e LightGBM calibrado, a bater a baseline
4. Backtest da cadência de retreino
5. App Streamlit com os dados do backtest de 2026
6. Workflows do GitHub Actions testados em modo de simulação com os jogos de 2026
7. Criação do repositório público e deploy no Streamlit Cloud (com confirmação explícita do dono); no Opening Day só falta ativar o cron

## Testing Decisions

- **Um bom teste exercita comportamento externo através dos pontos de teste acordados, não detalhes de implementação.** Os testes não dependem da rede: usam a fonte de dados de replay com respostas gravadas de jogos reais de 2026, e um relógio fixado.
- **Ponto de teste 1: pipeline de previsão, de ponta a ponta.** A entrada é a hora simulada mais a fonte de replay; a saída é o que fica escrito no armazenamento. Cobre:
  - Ausência de fuga de dados: nenhuma feature usa informação posterior à hora de referência. Por exemplo, alterar os dados futuros não muda a previsão.
  - O modo manhã cria previsões para os jogos elegíveis do dia, e só para esses: sem Spring Training nem All-Star Game.
  - O modo lineup só cria a previsão final quando o lineup está confirmado, e só uma vez por jogo.
  - O modo noite regista os resultados e liga-os às previsões.
  - Titulares TBD dão previsões de baixa confiança; os openers são tratados.
  - Fora da época, nada é escrito.
  - Repetir uma execução não duplica nada, e as previsões existentes não são alteradas.
  - Uma falha num jogo não impede os outros.
  - Arranque frio no início da época e novatos sem histórico produzem features sem valores em falta.
- **Ponto de teste 2: avaliação walk-forward.** A entrada é um intervalo de épocas e uma configuração; a saída é o relatório de métricas. Cobre:
  - Os conjuntos de treino nunca incluem jogos da época de teste nem posteriores.
  - As métricas são calculadas corretamente em casos pequenos conhecidos.
  - A Elo e o LightGBM correm pela mesma interface.
  - A simulação das cadências de retreino respeita a cronologia.
- **App Streamlit:** só testes de fumo; cada página renderiza com um armazenamento de exemplo, incluindo o estado fora da época.
- **Prior art:** ainda não há código no repositório. Estes testes definem o padrão para os seguintes.

## Out of Scope

- Ligas que não a MLB (NPB, KBO, MiLB, universitário).
- Outros alvos: total de corridas, run line, resultado exato e estatísticas de jogadores (o total de corridas é candidato a v2).
- Previsões ao vivo durante o jogo.
- Recolha de odds e análise de valor de apostas (trabalho futuro; a tabela fica preparada).
- Modelos complexos como redes neuronais ou simulação jogada a jogada (a avaliar depois do LightGBM).
- Projeções externas como Steamer ou ZiPS.
- Spring Training e All-Star Game.
- Alojamento pago, base de dados alojada, autenticação e contas de utilizador.

## Further Notes

- Referências de desempenho esperadas: a Elo anda tipicamente pelos 56–57% de acerto e o mercado pelos 58–59%. O critério de sucesso é bater a baseline em log-loss com boa calibração; bater o mercado não é um objetivo.
- Hoje é 11 de dezembro de 2026, fora da época. Todo o desenvolvimento até março de 2027 usa dados históricos e simulação com os jogos de 2026.
- Ambiente atual: Python 3.10 instalado, `uv` por instalar, `git` e `gh` autenticados.
- Criar o repositório público no GitHub é uma ação externa e só acontece no marco 7, com confirmação explícita.
