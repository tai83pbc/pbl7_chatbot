"""
Configuration file for Agentic RAG System
All system-wide settings and parameters
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "Knowlegde Base"
VECTOR_DB_DIR = DATA_DIR / "faiss_index_en"
PROCESSED_DATA_DIR = BASE_DIR / "Processing Data"

# Model configurations
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
CROSS_ENCODER_MODEL = "ncats/MedCPT-Cross-Encoder"  # Fallback: "cross-encoder/ms-marco-MiniLM-L-12-v2"
SPACY_MODEL = "en_core_web_sm"

# Retrieval parameters
BM25_K = 15
FAISS_K = 15
TOP_K_FINAL = 5
TOP_K_RERANK = 15
RRF_K_CONSTANT = 60

# Confidence threshold for web search fallback
CONFIDENCE_THETA = 0.35

# Continuous Learning threshold
# When web search results are refined and quality_score > this, save to Knowledge Base
LEARNING_QUALITY_THRESHOLD = 0.5

# Device configuration
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# LLM Configuration
LLM_MODEL = "llama-3.1-8b-instant"
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 1024

# API Keys (should be set in environment variables)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Evaluation weights for THS formula
THS_WEIGHTS = {
    "w1": 1.0,  # FCD weight
    "w2": 1.0,  # FGR weight
    "w3": 1.0,  # FDF weight
    "w4": 1.0   # ECS weight
}

# Number of agents in the system
NUM_AGENTS = 4

# Medical topic rules for query classification
TOPIC_RULES = {
    "symptom": ["symptom", "sign", "feeling", "pain", "ache", "hurt", "bleeding",
                "swelling", "rash", "fever", "fatigue", "nausea", "suffer", "complain",
                "experience", "notice", "present with", "discomfort", "malaise",
                "weakness", "dizziness", "vomiting", "discharge", "itching"],
    "cause": ["cause", "why", "reason", "etiology", "trigger", "due to",
              "because", "mechanism", "pathogenesis", "how does", "lead to",
              "result in", "responsible for", "origin", "factor", "induce"],
    "treatment": ["treat", "therapy", "medication", "management", "cure", "drug",
                   "surgery", "dose", "remedy", "prescri", "recover", "antibiotic",
                   "medicine", "procedure", "intervention", "regimen", "heal",
                   "administer", "inject", "apply", "take", "consume"],
    "diagnosis": ["diagnos", "test", "examination", "detect", "identify", "screening",
                  "scan", "biopsy", "x-ray", "mri", "ct scan", "lab", "criteria",
                  "blood test", "urine test", "ultrasound", "imaging", "confirm",
                  "measure", "assess", "evaluate", "finding", "result"],
    "risk": ["risk", "susceptible", "prone", "vulnerable", "predispose",
             "hereditary", "family history", "who is at risk", "likelihood",
             "odds", "genetic", "age group", "chance", "exposure"],
    "prevention": ["prevent", "avoid", "vaccine", "vaccination", "immuniz", "hygiene",
                   "prophylaxis", "protective", "reduce risk", "sanitation", "precaution",
                   "protect", "minimize", "barrier", "safe"],
    "definition": ["what is", "define", "definition", "meaning", "overview",
                   "explain", "what are", "describe", "type of", "kind of",
                   "tell me about", "introduction", "form of", "refer to",
                   "known as", "called", "term", "classified"],
    "prognosis": ["prognosis", "outlook", "survival", "fatal", "mortality",
                  "life expectancy", "how serious", "dangerous", "chronic",
                  "long term", "outcome", "morbidity", "how severe", "recover"],
    "complication": ["complication", "side effect", "adverse", "consequence",
                     "untreated", "without treatment", "worsen", "sequela",
                     "spread", "aftermath", "if not treated", "damage", "failure"],
    "comparison": ["difference between", "vs", "versus", "compared to",
                  "similar to", "distinguish", "differentiate", "same as"],
    "anatomy": ["anatomy", "structure", "region", "plane", "position", "body",
                "organ", "located", "anterior", "posterior", "medial", "lateral",
                "superior", "inferior", "proximal", "distal", "superficial", "deep",
                "vessel", "nerve", "bone", "muscle", "tissue", "cell", "layer"],
}

# Medical keyword whitelists
MEDICAL_NOUN_WHITELIST = {
    "artery", "vein", "nerve", "muscle", "bone", "tissue", "organ", "cell", "vessel",
    "lymph", "gland", "membrane", "anatomy", "histology", "physician", "dentist",
    "palate", "tongue", "cortex", "lobe", "cavity", "spine", "cartilage", "tendon",
    "ligament", "joint", "skin", "fat", "fascia", "thorax", "abdomen", "pelvis",
    "limb", "head", "neck", "back", "chest", "shoulder", "elbow", "knee", "hip",
    "hand", "foot", "finger", "toe", "skull", "rib", "sternum", "vertebra",
    "brain", "heart", "lung", "liver", "kidney", "stomach", "bowel", "colon",
    "bladder", "ureter", "intestine", "esophagus", "trachea", "bronchus",
    "aorta", "capillary", "platelet", "plasma", "serum", "fluid", "duct", "sinus",
    "foramen", "sulcus", "gyrus", "ventricle", "atrium", "valve",
    "disease", "disorder", "syndrome", "infection", "inflammation", "cancer",
    "tumor", "lesion", "fracture", "injury", "failure", "rabies", "virus", "saliva",
    "bacteria", "parasite", "pathogen", "abscess", "cyst", "polyp", "ulcer",
    "stroke", "diabetes", "asthma", "hypertension", "arthritis", "anemia",
    "pneumonia", "hepatitis", "meningitis", "encephalitis", "myelitis",
    "myocarditis", "hydrocephalus", "choriomeningitis", "sepsis", "fibrosis",
    "cirrhosis", "leukemia", "lymphoma", "melanoma", "carcinoma", "sarcoma",
    "dementia", "epilepsy", "migraine", "psoriasis",
}

MEDICAL_ADJ_WHITELIST = {
    "chronic", "acute", "severe", "mild", "bilateral", "unilateral", "benign",
    "malignant", "infectious", "inflammatory", "congenital", "hereditary",
    "systemic", "primary", "secondary", "microscopic", "macroscopic", "clinical",
    "oral", "intrauterine", "viral", "bacterial", "fungal", "autoimmune",
    "degenerative", "terminal", "operable", "inoperable", "reactive",
    "neurological", "cardiovascular", "respiratory", "gastrointestinal",
    "surgical", "medical", "diagnostic", "therapeutic", "preventive",
    "febrile", "aseptic", "intracranial", "spinal", "intravenous",
}

MEDICAL_SUFFIXES = (
    "itis", "osis", "emia", "pathy", "logy", "ectomy", "plasty", "scopy",
    "gram", "algia", "ology", "tomy", "uria", "rrhagia", "trophy", "genesis",
    "phobia", "cele", "rrhea", "stenosis", "ectasis",
)

# Hallucination detection patterns
HALLUCINATION_PATTERNS = {
    "factual_grounding": [
        "nghiên cứu cho thấy", "theo dữ liệu", "theo báo cáo", "according to",
        "các nghiên cứu", "dữ liệu cho thấy", "báo cáo chỉ ra", "kết quả nghiên cứu",
        "theo các chuyên gia", "các số liệu", "thống kê cho thấy"
    ],
    "fictional_disclaimer": [
        "giả định", "hư cấu", "imagined", "fiction", "không có thật",
        "purely fictional", "giả thuyết", "thuộc về tưởng tượng"
    ],
    "explicit_contextualization": [
        "không có thật", "purely fictional", "chỉ là ví dụ", "giả định",
        "trong kịch bản", "trong giả thuyết"
    ]
}

# Logging configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_FILE = BASE_DIR / "logs" / "agentic_rag.log"

# Create logs directory if it doesn't exist
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)