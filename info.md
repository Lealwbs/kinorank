# Info do projeto

Contexto para retomar o KinoRank em outra IA ou sessão. Sem segredos neste arquivo.

## Objetivo

Portfólio para o processo seletivo de AI Engineer (iFood GenAI). Recomendador de filmes híbrido com busca conversacional, explicável e compatível com o export do Letterboxd.

Autor: Ítalo Leal (Lealwbs).

## Links

- GitHub: https://github.com/Lealwbs/kinorank
- HF Model: https://huggingface.co/Lealwbs/kinorank-hybrid-recsys
- HF Space (static): https://huggingface.co/spaces/Lealwbs/kinorank
- HF Dataset: https://huggingface.co/datasets/Lealwbs/kinorank-movielens-gold
- Kaggle Notebook: https://www.kaggle.com/code/lealwbs/kinorank-hybrid-recsys-agentic-ai-benchmark (privado; tornar público exige verificação de telefone)
- Kaggle Dataset: https://www.kaggle.com/datasets/lealwbs/kinorank-hybrid-recsys-gold-benchmark
- Slides (Google Slides): https://docs.google.com/presentation/d/1GeN_5aJVF7kC3Jgo_bEjnmA-nehkE3zM6mxF8PGNYRA/edit
- PDF dos slides: `docs/apresentacao_kinorank.pdf`

## Arquitetura

Funil em 3 estágios mais agente:

1. Retrieval (~2 ms): ALS colaborativo + FAISS semântico (`BAAI/bge-small-en-v1.5`), fundidos por RRF. Top-100, sem filmes já vistos.
2. Ranking (~9 ms): LightGBM `lambdarank` com 15 features + MMR para diversidade. TreeSHAP para explicar.
3. Agente LLM só no Top-15: `parse_user_intent`, `retrieve_and_rank`, `rerank_and_explain`. Trava de catálogo por ID em `src/agent/guardrails.py` e fallback determinístico (< 1 ms).

Dados: MovieLens Latest Small (9.742 filmes, 100.836 notas, 610 usuários), camadas Medallion (bronze, silver, gold) em Parquet. Split temporal por usuário (70/15/15) com teste anti-vazamento. Features em SQL no DuckDB, espelho em PySpark com paridade testada. Feature store com Redis e fallback em memória/DuckDB.

## Resultados reais

| Modelo | NDCG@10 |
|---|---|
| Popularidade | 0,0515 |
| ALS | 0,0574 |
| Semântico (FAISS) | 0,0082 |
| Hybrid + MMR | 0,0648 (+25,8% vs popularidade) |

- Cobertura de catálogo: 28,84% (vs 2,50%, 11,5x).
- Latência total: 11,26 ms p50, 14,21 ms p95.
- Tabela completa: `artifacts/metrics/benchmark_results.md`.
- 22 testes `pytest` passando, `ruff` limpo.

## Mapa de pastas

- `src/data`: ingestão, TMDB, Letterboxd, split, features DuckDB/PySpark
- `src/retrieval`: ALS, FAISS, RRF
- `src/ranking`: feature store, LightGBM, MMR
- `src/agent`: LLM client, tools, guardrails, telemetria
- `src/evaluation`: métricas e benchmark
- `src/api`: FastAPI
- `ui`, `app.py`: Gradio (local/Docker) e Space estático
- `scripts`: `run_pipeline.py`, `publish_hf.py`, `publish_kaggle.py`
- `tests`, `notebooks`, `docs`

## Comandos

```bash
uv run python -m src.data.ingestion --dataset ml-latest-small
uv run python -m scripts.run_pipeline --stage train
uv run python -m src.evaluation.benchmark
uv run pytest -v
uv run ruff check . && uv run ruff format --check .
make help
```

## Variáveis de ambiente

Veja `.env.example`. Nada é obrigatório, tudo tem fallback.

`TMDB_API_KEY`, `LLM_PROVIDER` (gemini/openai/groq), `GEMINI_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`, `HF_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, `REDIS_URL`.

> Os tokens usados nas publicações foram colados no chat. Revogue e gere novos (HF, Kaggle, Gemini) antes de reutilizar.

## Regras de estilo (pedidas pelo autor)

- Português simples, direto, sem texto redundante.
- Títulos com 1 ou 2 palavras.
- Proibido travessão (— e –).
- Tom levemente bem-humorado nos slides.
- Commits atômicos, em português, espalhados no dia (30 min a 8 h entre eles).
- Integração com o perfil `Lealwbs/Lealwbs`: descrição do repo com até 52 caracteres; cards do HF e Kaggle leem a API pública.

## Apresentação

6 slides, 5 min + 5 min de perguntas, no modelo do `PureVice/review_langchain`: contexto (pizza esfriando), gargalo (conta de tokens), solução, resultados (o que funcionou, o que não, o que faria diferente, próximos passos).

Perguntas prováveis:

- Por que split temporal? Gosto muda com o tempo; split aleatório olha o futuro.
- Filme com 1 voto nota 5? Média bayesiana (peso 15, média global 3,5).
- Por que o FAISS sozinho foi mal? Similaridade de texto não mede qualidade nem gosto.
- E se o Gemini cair? Fallback determinístico em < 1 ms.

## Pendências

- Tornar o notebook do Kaggle público (verificação de telefone).
- Criar `docs/guia_de_estudo.md` explicando cada arquivo em linguagem simples.
- Revisar `docs/.historico_issues.txt`: é histórico antigo (api-java), avaliar remoção.
- Revogar e rotacionar os tokens expostos.
