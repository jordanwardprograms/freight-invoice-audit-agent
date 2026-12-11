PY ?= python

.PHONY: data test baseline dev-eval eval

data:
	PYTHONPATH=src $(PY) -c "from freight_audit.generate import main; main()"

test: data
	$(PY) -m pytest -q

baseline: data
	PYTHONPATH=src $(PY) -m freight_audit.run_eval --variants rules,rules_oracle

dev-eval:
	PYTHONPATH=src $(PY) -m freight_audit.run_eval --split dev --limit 40 --variants rules,llm_only,agent_v1,agent_v2

eval:
	PYTHONPATH=src $(PY) -m freight_audit.run_eval --split test --variants rules,rules_oracle,llm_only,agent_v1,agent_v2
