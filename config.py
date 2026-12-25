"""Central configuration for the Vaidh Applied AI application."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = BASE_DIR.parent
PACK_ROOT = WORKSPACE_ROOT / "Applied_AI_Student_Pack"

DATA_DIR = PACK_ROOT / "data"
CORPUS_PATH = DATA_DIR / "clean_corpus" / "documents.jsonl"
SPLITS_PATH = DATA_DIR / "clean_corpus" / "splits.jsonl"
REQUIRED_INPUTS_PATH = DATA_DIR / "required_inputs.json"
DOCUMENT_MANIFEST_PATH = DATA_DIR / "document_manifest.json"
SCENARIO_CHECKS_PATH = DATA_DIR / "scenario_checks.json"

QUERIES_PATH = DATA_DIR / "evaluation" / "retrieval_queries.jsonl"
REF_PASSAGES_PATH = DATA_DIR / "evaluation" / "retrieval_reference_passages.jsonl"

OCR_GT_PATH = DATA_DIR / "references" / "ocr_ground_truth.jsonl"
REVIEW_EXAMPLE_PATH = DATA_DIR / "references" / "review_example.json"
CLAIM_CHECKS_PATH = DATA_DIR / "references" / "claim_checks.jsonl"

MEETINGS_DIR = DATA_DIR / "meetings"
MEETING_MANIFEST_PATH = MEETINGS_DIR / "meeting_manifest.jsonl"
MEETING_SCHEMA_PATH = MEETINGS_DIR / "label_schema.json"
MEETING_TRAIN_PATH = MEETINGS_DIR / "train.jsonl"
MEETING_DEV_PATH = MEETINGS_DIR / "dev.jsonl"
MEETING_EVAL_PATH = MEETINGS_DIR / "public_eval.jsonl"
CLIENT_A_MEETING_PATH = MEETINGS_DIR / "client_a_meeting.txt"

ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = BASE_DIR / "models"
INDEX_DIR = ARTIFACTS_DIR / "index"
RENDER_DIR = ARTIFACTS_DIR / "rendered_pages"

for _d in (ARTIFACTS_DIR, MODELS_DIR, INDEX_DIR, RENDER_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Pretrained local HuggingFace models (cached on machine)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
MEETING_BACKBONE_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Fixed 12 meeting role labels (must match data/meetings/label_schema.json)
MEETING_LABELS = [
    "OTHER",
    "FACT",
    "LEGAL_REFERENCE",
    "LEGAL_INTERPRETATION",
    "DOCUMENT_STATUS",
    "ACTION_ITEM",
    "DECISION",
    "RECOMMENDATION",
    "OPEN_QUESTION",
    "RISK",
    "SCHEDULED_EVENT",
    "DEADLINE",
]
LABEL2ID = {lbl: i for i, lbl in enumerate(MEETING_LABELS)}
ID2LABEL = {i: lbl for i, lbl in enumerate(MEETING_LABELS)}

# Matter definitions (ownership scopes)
MATTER_IDS = ["matter-a", "matter-b"]
MATTER_LABELS = {
    "matter-a": "Client A — Aster Components vs Horizon Assemblies",
    "matter-b": "Client B — Malabar Trading vs Coastal Devices",
}

# Chunking parameters (Task 1)
CHUNK_TARGET_WORDS = 180
CHUNK_OVERLAP_WORDS = 40

# Retrieval & reranking parameters (Tasks 2 & 3)
HYBRID_POOL_SIZE = 20
RRF_K = 60
EVAL_TOP_K = 5
PASSAGE_OVERLAP_THRESHOLD = 0.25  # fraction of reference span chars covered

# Seed for reproducibility
RANDOM_SEED = 42


def load_sentence_transformer(model_name: str = EMBEDDING_MODEL_NAME, device: str = "cpu"):
    """Load offline from local cache first; fall back to download on a fresh machine."""
    from sentence_transformers import SentenceTransformer
    try:
        return SentenceTransformer(model_name, device=device, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name, device=device)


def load_cross_encoder(model_name: str = NLI_MODEL_NAME, device: str = "cpu"):
    """Load CrossEncoder offline first; fall back to download on a fresh machine."""
    from sentence_transformers import CrossEncoder
    try:
        return CrossEncoder(model_name, device=device, local_files_only=True)
    except Exception:
        return CrossEncoder(model_name, device=device)
