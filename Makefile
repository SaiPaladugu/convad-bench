PYTHON := .venv/Scripts/python.exe

.PHONY: test probe-catalog build-catalog build-dialogues audit-pack baselines \
        train-c2 train-qwen export-onnx eval-test bench-systems plots export-demo verify

test:
	$(PYTHON) -m pytest -v

probe-catalog:
	$(PYTHON) scripts/01_build_catalog.py --probe --max-mb-per-dept 20

build-catalog:
	$(PYTHON) scripts/01_build_catalog.py --full

build-dialogues:
	$(PYTHON) scripts/02a_mine_wildchat.py
	$(PYTHON) scripts/02b_build_esci_dialogues.py
	$(PYTHON) scripts/02c_augment_hard_stateful.py

audit-pack:
	$(PYTHON) scripts/03_human_audit_pack.py

baselines:
	$(PYTHON) scripts/04a_run_local_baselines.py
	$(PYTHON) scripts/04d_distill_mistral_teacher.py

train-c2:
	$(PYTHON) scripts/05a_train_gate_modernbert.py
	$(PYTHON) scripts/05b_train_c2_biencoder.py
	$(PYTHON) scripts/05c_train_esci_reranker.py

train-qwen:
	$(PYTHON) scripts/06a_train_qwen3_lora.py

export-onnx:
	$(PYTHON) scripts/06b_export_onnx_and_gguf.py

eval-test:
	$(PYTHON) scripts/07_calibrate_and_eval_test.py

bench-systems:
	$(PYTHON) scripts/08_bench_cuda_latency.py

plots:
	$(PYTHON) -m convad.eval.plotting

export-demo:
	$(PYTHON) scripts/09_export_demo_traces.py

publish-hf:
	$(PYTHON) scripts/10_publish_hf.py --namespace SaiPaladugu

verify: test
	$(PYTHON) -c "import json; d=json.load(open('artifacts/day6_locked_test_report.json')); print('Verified locked test_eval systems:', len(d['leaderboard']))"
