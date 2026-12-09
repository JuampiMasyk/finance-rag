import pytest

from finance_rag.embeddings import HashingEmbedder
from finance_rag.generator import ExtractiveGenerator
from finance_rag.pipeline import Pipeline
from finance_rag.seed import write


@pytest.fixture(scope="session")
def workdir(tmp_path_factory):
    root = tmp_path_factory.mktemp("finrag")
    write(root / "corpus", root / "golden.json")
    return root


@pytest.fixture(scope="session")
def pipeline(workdir):
    return Pipeline.from_paths(workdir / "corpus", workdir / "index.db", HashingEmbedder(), ExtractiveGenerator())
