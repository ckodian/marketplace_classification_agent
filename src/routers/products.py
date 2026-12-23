from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.pipeline import classify_product
from src.database import get_db
from src.models.products import ClassificationResult, ProductIn
from src.services.embedder import OllamaEmbedder
from src.services.llm import LLMError, make_llm

router = APIRouter(prefix="/products", tags=["products"])


@router.post("/classify", response_model=ClassificationResult)
async def classify(product: ProductIn, session: AsyncSession = Depends(get_db)):
    """Synchronous for the prototype: a few LLM calls, so expect 5-60 s.

    The classifier and critic models come from settings (CLASSIFIER_PROVIDER,
    CLASSIFIER_MODEL, CRITIC_PROVIDER, CRITIC_MODEL).
    """
    try:
        llm = make_llm("classifier")
    except LLMError as e:  # e.g. Anthropic selected but no API key
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)) from e
    try:
        critic_llm = make_llm("critic")
    except LLMError as e:
        await llm.aclose()
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)) from e

    try:
        async with OllamaEmbedder() as embedder:
            return await classify_product(session, embedder, llm, critic_llm, product)
    finally:
        await llm.aclose()
        await critic_llm.aclose()
