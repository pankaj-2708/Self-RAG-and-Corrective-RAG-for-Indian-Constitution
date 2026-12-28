from langchain_chroma import Chroma
from langchain_aws import ChatBedrockConverse, BedrockEmbeddings
from langchain_tavily import TavilySearch
from dotenv import load_dotenv
from importlib.resources import files
import os
import yaml
import boto3

load_dotenv()

# ── Load config ────────────────────────────────────────────────────────────────
_CONFIG_PATH = files("constitution_rag.workflow").joinpath("config.yaml")
with _CONFIG_PATH.open("r", encoding="utf-8") as _f:
    _cfg = yaml.safe_load(_f)

_models = _cfg["models"]
_emb = _cfg["embeddings"]
_vs = _cfg["vector_store"]
_ret = _cfg["retriever"]
_ws = _cfg["web_search"]
_guardrails = _cfg["guardrails"]

guardrail_identifier = _guardrails["identifier"]
guardrail_version = str(_guardrails["version"])
guardrail_region = _guardrails["region"]
guardrail_client = boto3.client("bedrock-runtime", region_name=guardrail_region)

# ── AWS auth ───────────────────────────────────────────────────────────────────
if not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
    raise ValueError("No AWS bearer token for Bedrock")
AWS_BEARER_TOKEN_BEDROCK = os.environ["AWS_BEARER_TOKEN_BEDROCK"]

# ── Embeddings ─────────────────────────────────────────────────────────────────
embeddings = BedrockEmbeddings(
    model_id=_emb["model_name"], region_name=_models["region"]
)

# ── Shared Bedrock kwargs ──────────────────────────────────────────────────────
_bedrock_kwargs = dict(
    model=_models["v3_model_id"],
    api_key=AWS_BEARER_TOKEN_BEDROCK,
    region_name=_models["region"],
)

# Kimi K2.5 (reasoning model, replaces DeepSeek R1)
_r1_kwargs = dict(
    model=_models["r1_model_id"],
    api_key=AWS_BEARER_TOKEN_BEDROCK,
    region_name=_models["region"],
    **({"provider": _models["r1_provider"]} if _models.get("r1_provider") else {}),
)

# ── Task-specific models ───────────────────────────────────────────────────────

# Routing: retrieval / web_search / None  — R1 chain-of-thought for tiebreaker rules
retrieval_decider_model = ChatBedrockConverse(
    **_r1_kwargs, temperature=_models["r1_temperature"]
)

# Binary relevance check per chunk — V3 sufficient and cheaper for simple entailment
decision_model = ChatBedrockConverse(
    **_bedrock_kwargs, temperature=_models["decision_temperature"]
)

# Sub-query & web-query generation — moderate temp for variety
query_gen_model = ChatBedrockConverse(
    **_bedrock_kwargs, temperature=_models["query_gen_temperature"]
)

# Open-ended direct generation — higher temp for fluency
generation_model = ChatBedrockConverse(
    **_bedrock_kwargs, temperature=_models["generation_temperature"]
)

# Answer from context — R1 chain-of-thought for grounded, well-reasoned answers
context_answer_model = ChatBedrockConverse(
    **_r1_kwargs, temperature=_models["r1_temperature"]
)

# Groundedness verification — zero temp for strict factual evaluation
grounding_model = ChatBedrockConverse(
    **_bedrock_kwargs, temperature=_models["grounding_temperature"]
)

# Answer rewriter — R1 for better targeted rewrites
answer_rewrite_model = ChatBedrockConverse(
    **_r1_kwargs, temperature=_models["r1_temperature"]
)

# Relevance judge — R1 to catch subtle relevance issues
judge_model = ChatBedrockConverse(**_r1_kwargs, temperature=_models["r1_temperature"])

# Grounding critic — R1 for accurate revisions of ungrounded answers
critic_model = ChatBedrockConverse(**_r1_kwargs, temperature=_models["r1_temperature"])

# ── Vector store ───────────────────────────────────────────────────────────────
_vs_path = os.getenv("VECTOR_STORE_DIR", _vs["persist_directory"])
vector_store = Chroma(
    collection_name=_vs["collection_name"],
    persist_directory=_vs_path,
    embedding_function=embeddings,
)
retriever = vector_store.as_retriever(
    search_type=_ret["search_type"],
    search_kwargs={"k": _ret["k"]},
)
max_retriever_queries = _ret.get("max_queries", 3)

# ── Web search ─────────────────────────────────────────────────────────────────
tavily_tool = TavilySearch(max_results=_ws["max_results"])
