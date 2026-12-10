PY ?= python
export PYTHONPATH := src:$(PYTHONPATH)
SUBSET ?= 500
DB ?= data/labellens.db
INDEX ?= data/index

.PHONY: install ingest history index api web eval eval-full golden test demo check-ollama pages

install:
	$(PY) -m pip install -e ".[dev]"
	cd web && npm ci

ingest:
	$(PY) -m labellens.ingest --subset $(SUBSET) --db $(DB)

history:  ## past SPL versions from DailyMed (G4)
	$(PY) -m labellens.ingest.dailymed --labels 60 --per-label 2 --db $(DB)

index:
	$(PY) -m labellens.index --db $(DB) --out $(INDEX)

api:
	$(PY) -m labellens.api

web:
	cd web && npm run dev

golden:
	$(PY) -m evals.generate --db $(DB) --out evals/golden.jsonl --total 60

eval:
	$(PY) -m evals.run --db $(DB) $(EVAL_ARGS)

eval-full:  ## 360-question answer run, qwen2.5:7b, low priority, resumable -> evals/answers_raw_full.jsonl
	taskpolicy -b $(PY) -m evals.tune collect --full --llm ollama:qwen2.5:7b-instruct

test:
	LABELLENS_MODELS=fake $(PY) -m pytest -q

OLLAMA_URL ?= http://localhost:11434
LLM_MODEL ?= qwen2.5:7b-instruct

check-ollama:  ## fail fast with a clear message if the local LLM is not reachable
	@[ "$$LABELLENS_LLM" = "stub" ] || { \
	  tags=$$(curl -sf -m 3 $(OLLAMA_URL)/api/tags) || { echo "ERROR: Ollama is not reachable at $(OLLAMA_URL). Start it with: brew services start ollama"; exit 1; }; \
	  echo "$$tags" | grep -q '"$(LLM_MODEL)"' || { echo "ERROR: model $(LLM_MODEL) is not pulled. Run: ollama pull $(LLM_MODEL)"; exit 1; }; }

demo: check-ollama
	@test -f $(DB) || $(MAKE) ingest
	@test -f $(INDEX)/meta.json || $(MAKE) index
	@echo "API on :8000, web on :3000 (Ctrl-C stops both)"
	trap "kill 0" EXIT; $(PY) -m labellens.api & (cd web && npm run dev) & wait

pages:   ## build the static GitHub Pages site into web/out (what CI deploys)
	cd web && STATIC_EXPORT=1 NEXT_PUBLIC_STATIC=1 npm run build
