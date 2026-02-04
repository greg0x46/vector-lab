# Vector Lab

Projeto para estudar **Embeddings + Vector Database (Qdrant)** com Docker, incluindo:
- API de embeddings e ingestão em **FastAPI**
- chunking automático
- busca por similaridade com filtro por metadata
- paginação via scroll
- ingestão de PDFs
- reranking open-source (opcional)

## Objetivo
Fornecer um ambiente completo para simular um pipeline de **RAG** com modelos open-source.

## Como rodar

```bash
cp .env.example .env

docker compose up --build
```

Acesse:
- Qdrant Dashboard: http://localhost:6333/dashboard
- Swagger Docs: http://localhost:8000/docs

## Endpoints

### Health
```bash
curl http://localhost:8000/health
```

### Embeddings
```bash
curl -X POST http://localhost:8000/embed \
  -H "Content-Type: application/json" \
  -d '{"texts": ["olá mundo", "texto 2"]}'
```

### Ingestão de texto
```bash
curl -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "doc-001",
    "text": "texto grande...",
    "metadata": {"source": "manual", "lang": "pt"}
  }'
```

### Ingestão de PDF
```bash
curl -X POST http://localhost:8000/ingest/pdf \
  -F "file=@demo/sample.pdf" \
  -F "doc_id=doc-pdf-001" \
  -F 'metadata={"source":"pdf","lang":"pt"}'
```

### Busca sem filtro
```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"texto consulta","top_k":5}'
```

### Busca com filtro (metadata/payload)
```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query":"texto consulta",
    "top_k":5,
    "filter": {"doc_id": "doc-001", "lang": "pt"}
  }'
```

### Scroll (paginação)
```bash
curl -X POST http://localhost:8000/scroll \
  -H "Content-Type: application/json" \
  -d '{"limit": 10, "scroll_id": null}'
```

### Delete pontos
```bash
curl -X DELETE http://localhost:8000/points \
  -H "Content-Type: application/json" \
  -d '{"ids": [1,2,3]}'
```

### Delete por documento
```bash
curl -X DELETE http://localhost:8000/documents/doc-001
```

### Reset da collection
```bash
curl -X POST http://localhost:8000/reset_collection
```

## Chunking
- O texto é dividido **preferindo parágrafos e sentenças**.
- Se uma sentença é grande demais, há um fallback para corte por tamanho.
- O chunking usa **overlap** em caracteres para manter contexto.

## Payload e Metadata
Cada chunk armazena:
- `doc_id`, `chunk_id`, `text`, `chunk_index`, offsets
- `metadata` (objeto com os metadados enviados)
- Além disso, cada chave de metadata é duplicada no payload para facilitar filtros.

Exemplo de payload:
```json
{
  "doc_id": "doc-001",
  "chunk_id": "doc-001-0",
  "text": "...",
  "chunk_index": 0,
  "metadata": {"source": "manual", "lang": "pt"},
  "source": "manual",
  "lang": "pt"
}
```

## Rerank
- Habilite com `RERANK_ENABLED=true` no `.env`.
- Modelo padrão: `BAAI/bge-reranker-base`.
- Quando habilitado e `rerank=true` na busca, os resultados são reordenados.

## Demo
Execute o script de demo localmente:

```bash
python3 demo/demo.py
```

Ele executa:
- health
- reset
- ingestão de texto com chunking
- ingestão de PDF
- buscas com e sem filtro
- rerank
- scroll
- delete por doc_id
