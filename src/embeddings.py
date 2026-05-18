"""
embeddings.py
-------------
Etapa 2: Geração de embeddings semânticos com sentence-transformers.

Modelo utilizado: paraphrase-multilingual-MiniLM-L12-v2
- Suporta múltiplos idiomas, incluindo português
- Tamanho compacto (~118 MB): adequado para ambientes com recursos limitados
- Boa qualidade semântica para tarefas de recuperação de informação
- Amplamente utilizado em benchmarks de similaridade de sentenças

Os embeddings são gerados concatenando título + texto limpo de cada artigo,
pois o título carrega informação semântica densa e relevante para a busca.
"""

import json
import logging
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def build_document(article: dict) -> str:
    """
    Constrói o texto de representação de um artigo para embedding.

    Combina título e texto limpo, priorizando o título (que é denso em
    informação) com o corpo do artigo. Artigos com conteúdo insuficiente
    usam apenas o título para não gerar vetores ruidosos.
    """
    titulo = article.get("titulo", "").strip()
    texto = article.get("texto_limpo", "").strip()

    if article.get("conteudo_suficiente", True) and texto:
        return f"{titulo}. {texto}"
    return titulo


def load_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """
    Carrega o modelo de embedding.
    O modelo é baixado automaticamente na primeira execução (~118 MB)
    e cacheado localmente pelo sentence-transformers.
    """
    logger.info(f"Carregando modelo: {model_name}")
    model = SentenceTransformer(model_name)
    logger.info("Modelo carregado com sucesso.")
    return model


def generate_embeddings(
    articles: list[dict],
    model: SentenceTransformer,
    batch_size: int = 16,
) -> np.ndarray:
    """
    Gera embeddings para todos os artigos.

    Parameters
    ----------
    articles : list[dict]
        Artigos com texto limpo (saída da Etapa 1).
    model : SentenceTransformer
        Modelo já carregado.
    batch_size : int
        Tamanho do lote para encoding. 16 é seguro para CPU.

    Returns
    -------
    np.ndarray
        Matriz de embeddings com shape (n_artigos, dimensão_embedding).
    """
    documents = [build_document(a) for a in articles]

    logger.info(f"Gerando embeddings para {len(documents)} artigos...")
    embeddings = model.encode(
        documents,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # Normaliza para facilitar cosine similarity via produto escalar
    )
    logger.info(f"Embeddings gerados — shape: {embeddings.shape}")
    return embeddings


def save_embeddings(embeddings: np.ndarray, articles: list[dict], path: str) -> None:
    """
    Salva os embeddings em formato .npz junto com os IDs dos artigos.

    Salvamos os IDs para garantir correspondência correta ao carregar,
    independente da ordem dos artigos.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ids = np.array([a["id"] for a in articles])
    np.savez_compressed(out_path, embeddings=embeddings, ids=ids)
    logger.info(f"Embeddings salvos em: {out_path}.npz")


def load_embeddings(path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Carrega embeddings e IDs salvos previamente.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (embeddings, ids) — matrizes numpy.
    """
    npz_path = Path(path) if str(path).endswith(".npz") else Path(str(path) + ".npz")
    if not npz_path.exists():
        raise FileNotFoundError(f"Arquivo de embeddings não encontrado: {npz_path}")

    data = np.load(npz_path)
    embeddings = data["embeddings"]
    ids = data["ids"]
    logger.info(f"Embeddings carregados — shape: {embeddings.shape}")
    return embeddings, ids
