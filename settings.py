from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
TARGET = "Qwen/Qwen3-4B"
DRAFT = "z-lab/Qwen3-4B-DFlash-b16"
TARGET_SHA = "1cfa9a7208912126459214e8b04321603b3df60c"
DRAFT_SHA = "b74e3a329c4d963783143b1e970d95b002be72bd"
SD_SHA = "fafd5cd362a49d58a40c5920495dfc898e5bd614"
ENGINE = "0.22.0"
K = 15
ENDPOINT = "http://127.0.0.1:" + str(int(os.environ.get("SDTRY_PORT", "8000")))
