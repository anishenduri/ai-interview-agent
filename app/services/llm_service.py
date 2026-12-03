import logging
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.core.config import get_settings

logger = logging.getLogger("ai_interview_agent.llm")


def _build_structured_gemini(schema: type[BaseModel], temperature: float) -> Runnable | None:
    settings = get_settings()
    if not settings.google_api_key:
        return None
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=temperature,
        max_retries=2,
    )
    return llm.with_structured_output(schema)


def _build_structured_openai(schema: type[BaseModel], temperature: float) -> Runnable | None:
    settings = get_settings()
    if not settings.openai_api_key:
        return None
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=temperature,
        max_retries=2,
    )
    return llm.with_structured_output(schema)


def _build_structured_huggingface(schema: type[BaseModel], temperature: float) -> Runnable | None:
    """Wrap ChatHuggingFace with PydanticOutputParser since HF endpoints lack native tool-schema binding."""
    settings = get_settings()
    if not settings.huggingfacehub_api_token:
        return None

    parser = PydanticOutputParser(pydantic_object=schema)
    endpoint = HuggingFaceEndpoint(
        repo_id=settings.hf_model,
        huggingfacehub_api_token=settings.huggingfacehub_api_token,
        temperature=max(0.01, temperature),
        max_new_tokens=1024,
    )
    chat_hf = ChatHuggingFace(llm=endpoint)

    # Inject Pydantic format instructions into the prompt and parse the output
    format_prompt = ChatPromptTemplate.from_messages([
        ("system", "{format_instructions}"),
        ("placeholder", "{messages}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    return format_prompt | chat_hf | parser


async def invoke_structured(
    prompt_messages: list,
    schema: type[BaseModel],
    temperature: float = 0.5,
    preferred_provider: str | None = None,
) -> BaseModel:
    """
    Build a provider-aware structured runnable chain (Gemini -> Hugging Face -> OpenAI)
    with automatic fallbacks and invoke it asynchronously.
    """
    settings = get_settings()
    primary_name = (preferred_provider or settings.llm_provider).lower()

    builders = {
        "gemini": _build_structured_gemini,
        "huggingface": _build_structured_huggingface,
        "openai": _build_structured_openai,
    }

    ordered_names = [primary_name] + [name for name in builders if name != primary_name]

    structured_chains: list[Runnable] = []
    for name in ordered_names:
        builder = builders.get(name)
        if builder:
            chain = builder(schema, temperature)
            if chain is not None:
                structured_chains.append(chain)

    if not structured_chains:
        raise RuntimeError(
            "No LLM API keys configured. Set GOOGLE_API_KEY (or HUGGINGFACEHUB_API_TOKEN / OPENAI_API_KEY) in .env."
        )

    primary_chain = structured_chains[0]
    resilient_chain = (
        primary_chain.with_fallbacks(structured_chains[1:])
        if len(structured_chains) > 1
        else primary_chain
    )

    # Hugging Face parser chain expects {"messages": ...}, whereas native structured LLMs accept list directly.
    # Passing prompt_messages works directly for Gemini/OpenAI; if HF runs, wrap gracefully.
    try:
        return await resilient_chain.ainvoke(prompt_messages)
    except TypeError:
        return await resilient_chain.ainvoke({"messages": prompt_messages})