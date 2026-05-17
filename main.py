"""
main.py
-------
Ponto de entrada do pipeline de busca semântica de notícias econômicas.

Modos de uso:
    # Rodar o pipeline completo (limpeza + embeddings) e buscar:
    python main.py --query "mudanças na taxa de juros"

    # Pular a geração de embeddings (se já foram gerados antes):
    python main.py --query "mercado de trabalho e desemprego" --skip-pipeline

    # Rodar apenas o pipeline (sem busca interativa):
    python main.py --only-pipeline

    # Rodar as queries de validação do desafio:
    python main.py --demo

    # Modo interativo (digitar queries no terminal):
    python main.py --interactive
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Configuração de logging legível
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Caminhos padrão do projeto
RAW_DATA_PATH = "data/noticias_brutas.json"
CLEAN_DATA_PATH = "outputs/noticias_limpas.json"
EMBEDDINGS_PATH = "outputs/embeddings"

# Queries de validação do desafio
DEMO_QUERIES = [
    "mudanças na taxa de juros",
    "mercado de trabalho e desemprego",
    "inflação e preços ao consumidor",
]


# ---------------------------------------------------------------------------
# Etapa 1: Limpeza
# ---------------------------------------------------------------------------

def run_cleaning() -> list[dict]:
    """Executa a limpeza dos textos brutos e salva o resultado."""
    from src.cleaner import load_raw_articles, clean_articles, save_cleaned_articles

    logger.info("=" * 60)
    logger.info("ETAPA 1 — Limpeza de Texto")
    logger.info("=" * 60)

    articles = load_raw_articles(RAW_DATA_PATH)
    logger.info(f"{len(articles)} artigos brutos carregados.")

    cleaned = clean_articles(articles)
    save_cleaned_articles(cleaned, CLEAN_DATA_PATH)

    return cleaned


def load_cleaned_articles() -> list[dict]:
    """Carrega artigos limpos já processados."""
    path = Path(CLEAN_DATA_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo '{CLEAN_DATA_PATH}' não encontrado. "
            "Execute sem --skip-pipeline para gerá-lo."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Etapa 2: Embeddings
# ---------------------------------------------------------------------------

def run_embeddings(articles: list[dict]):
    """Gera e salva os embeddings do corpus."""
    from src.embeddings import load_model, generate_embeddings, save_embeddings
    import numpy as np

    logger.info("=" * 60)
    logger.info("ETAPA 2 — Geração de Embeddings")
    logger.info("=" * 60)

    model = load_model()
    embeddings = generate_embeddings(articles, model)
    save_embeddings(embeddings, articles, EMBEDDINGS_PATH)

    return model, embeddings


def load_embeddings_and_model(articles: list[dict]):
    """Carrega o modelo e os embeddings já gerados."""
    from src.embeddings import load_model, load_embeddings
    import numpy as np

    model = load_model()
    embeddings, ids = load_embeddings(EMBEDDINGS_PATH)

    # Garante que a ordem dos embeddings corresponde à lista de artigos
    article_ids = [a["id"] for a in articles]
    if list(ids) != article_ids:
        logger.warning(
            "Ordem dos IDs nos embeddings difere da lista de artigos. "
            "Reordenando para garantir correspondência."
        )
        id_to_idx = {int(aid): i for i, aid in enumerate(ids)}
        embeddings = np.array([embeddings[id_to_idx[aid]] for aid in article_ids])

    return model, embeddings


# ---------------------------------------------------------------------------
# Etapa 3: Busca
# ---------------------------------------------------------------------------

def run_search(query: str, model, embeddings, articles: list[dict], top_k: int = 5):
    """Executa a busca semântica e imprime os resultados."""
    from src.search import search, format_results

    results = search(query, model, embeddings, articles, top_k=top_k)
    print(format_results(query, results))
    return results


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def build_pipeline(skip_pipeline: bool) -> tuple:
    """
    Monta o pipeline completo ou carrega artefatos já gerados.

    Returns
    -------
    tuple
        (model, embeddings, articles)
    """
    if skip_pipeline:
        logger.info("--skip-pipeline ativo: carregando artefatos existentes...")
        articles = load_cleaned_articles()
        model, embeddings = load_embeddings_and_model(articles)
    else:
        articles = run_cleaning()
        model, embeddings = run_embeddings(articles)

    return model, embeddings, articles


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Motor de Busca Semântico de Notícias Econômicas — FGV IBRE",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python main.py --demo
  python main.py --query "mudanças na taxa de juros"
  python main.py --query "inflação" --skip-pipeline
  python main.py --interactive
  python main.py --only-pipeline
        """,
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Consulta de busca semântica.",
    )
    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Pula limpeza e geração de embeddings (usa artefatos já existentes).",
    )
    parser.add_argument(
        "--only-pipeline",
        action="store_true",
        help="Executa apenas limpeza + embeddings, sem busca.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Roda as três queries de validação do desafio.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Modo interativo: digitar queries manualmente no terminal.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Número de resultados a retornar (padrão: 5).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Validação de argumentos
    if not any([args.query, args.demo, args.interactive, args.only_pipeline]):
        print(
            "\n⚠️  Nenhuma ação especificada. Use --demo para uma demonstração rápida.\n"
            "   Execute com --help para ver todas as opções.\n"
        )
        print("  Executando --demo automaticamente...\n")
        args.demo = True

    # Monta o pipeline
    try:
        model, embeddings, articles = build_pipeline(skip_pipeline=args.skip_pipeline)
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)

    if args.only_pipeline:
        logger.info("Pipeline concluído. Artefatos salvos em outputs/")
        return

    # Modo: query única
    if args.query:
        run_search(args.query, model, embeddings, articles, top_k=args.top_k)

    # Modo: demo com as queries do desafio
    if args.demo:
        logger.info("=" * 60)
        logger.info("ETAPA 3 — Demo: Queries de Validação do Desafio")
        logger.info("=" * 60)
        for query in DEMO_QUERIES:
            run_search(query, model, embeddings, articles, top_k=args.top_k)

    # Modo: interativo
    if args.interactive:
        print("\n" + "=" * 60)
        print("  Modo Interativo — Motor de Busca Semântico")
        print("  Digite 'sair' ou pressione Ctrl+C para encerrar.")
        print("=" * 60 + "\n")

        while True:
            try:
                query = input("🔍 Consulta: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n\nEncerrando. Até logo!")
                break

            if query.lower() in ("sair", "exit", "quit", "q"):
                print("Encerrando. Até logo!")
                break

            if not query:
                continue

            run_search(query, model, embeddings, articles, top_k=args.top_k)


if __name__ == "__main__":
    main()
