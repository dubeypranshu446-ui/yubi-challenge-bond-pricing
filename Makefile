.PHONY: run test local

run:
	docker build -t yubi-bond-pricer .
	docker run --rm yubi-bond-pricer

local:
	python -m pytest -v
	python -m src.main