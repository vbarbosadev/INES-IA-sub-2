# Algoritmo Java Para Identificar Repositorios C/C++ Sem Uso Aparente de IA

## Objetivo

Criar uma ferramenta CLI em Java que le uma lista de URLs Git em um arquivo `.txt`,
clona cada repositorio dentro da pasta `clonados/`, executa uma varredura estatica por
sinais de uso de IA/LLM/inferencia, ignora falsos positivos comuns de agentes de
codificacao e salva um relatorio CSV com a classificacao de cada projeto.

## Execucao

```bash
mvn package
java -jar target/detector-ia-1.0.0.jar repositorios.txt
java -jar target/detector-ia-1.0.0.jar repositorios.txt --threads 8
```

## Entrada

O arquivo de entrada deve conter uma URL Git por linha. Linhas vazias e linhas iniciadas
por `#` sao ignoradas.

```text
https://github.com/coturn/coturn.git
https://github.com/org/projeto.git
```

## Saida

```text
clonados/
  coturn/
  outro-repo/

relatorios/
  relatorio_ia.csv
```

O CSV contem:

```csv
repo_url,repo_name,language_hint,status_ia,score,strong_hits,medium_hits,model_files,false_positive_hits,evidence_files,error
```

## Classificacao

- `score >= 10`: `PROVAVEL_USA_IA`
- `score 1..9`: `INCONCLUSIVO`
- `score == 0`: `PROVAVEL_NAO_USA_IA`
- falha no clone: `ERRO_CLONE`
- falha geral de analise: `ERRO_ANALISE`

## Sinais

Sinais fortes e arquivos de modelo somam 10 pontos cada. Sinais medios somam 3 pontos
cada. Arquivos como `CLAUDE.md`, `AGENTS.md` e `.github/copilot*` sao registrados como
falsos positivos e nao aumentam o score.
