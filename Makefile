.PHONY: install test test-all lint run-demo docker clean

install:
	python -m venv venv
	. venv/bin/activate && pip install -r requirements.txt

test:
	pytest tests/unit/ -v --tb=short

test-all:
	pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	flake8 src/ --max-line-length=100
	mypy src/ --ignore-missing-imports

run-demo:
	python -m src.main --simulate

docker:
	docker-compose -f docker/docker-compose.yml build

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache htmlcov .coverage
