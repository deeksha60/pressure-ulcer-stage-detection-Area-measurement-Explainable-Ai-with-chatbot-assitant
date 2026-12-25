SHELL := bash

.PHONY: dev backend frontend install

## Run both backend and frontend concurrently (Ctrl+C stops both)
dev:
	@echo "Starting backend (port 8000) and frontend (port 5173)..."
	@trap 'kill 0' EXIT; \
	uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000 & \
	cd frontend && npm run dev & \
	wait

## Run only the FastAPI backend
backend:
	uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

## Run only the React frontend
frontend:
	cd frontend && npm run dev

## Install Python and Node dependencies
install:
	pip install -r requirements.txt
	cd frontend && npm install
