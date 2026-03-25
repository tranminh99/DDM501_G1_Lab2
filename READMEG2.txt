
# DDM501 Lab 2 - ML Pipeline and Experiment Tracking

[cite_start]This repository contains an end-to-end MLOps workflow for movie rating prediction using Surprise, MLflow, and Airflow[cite: 4, 12, 19].

## Project Structure

* [cite_start]**pipeline/**: modular ML pipeline logic [cite: 78, 79]
    * [cite_start]**data_ingestion.py**: dataset loading and train/test splitting [cite: 79, 80]
    * [cite_start]**training.py**: model training and MLflow logging [cite: 79, 93]
    * [cite_start]**evaluation.py**: metric/plot generation and MLflow metric logging [cite: 79, 121]
    * [cite_start]**registry.py**: best-run selection and model registry transition [cite: 79, 186, 189]
* **experiments/**
    * [cite_start]**run_experiments.py**: standalone hyperparameter tuning script [cite: 143, 170]
* **dags/**
    * [cite_start]**ml_training_dag.py**: Airflow DAG for scheduled pipeline automation [cite: 230, 244]
* [cite_start]**docker-compose.yml**: Airflow + MLflow + Postgres + Redis orchestration [cite: 305]

## Prerequisites

* Docker Desktop
* Docker Compose
* Python 3.10+ (đối với môi trường local)

## Quick Start

### 1. Build and start services:
```bash
docker compose up --build -d
```

### 2. Access Services:
* [cite_start]**Airflow UI**: [http://localhost:8080](http://localhost:8080) (Username/Password: `admin` / `admin`) [cite: 228]
* [cite_start]**MLflow UI**: [http://localhost:5000](http://localhost:5000) [cite: 65]

### 3. Trigger DAG:
* [cite_start]**DAG ID**: `movie_rating_training` [cite: 246]
* [cite_start]**Schedule**: `@weekly` [cite: 249]

## Standalone Experiment Tuning

Run tuning outside Airflow to perform bulk hyperparameter optimization:
```bash
python -m experiments.run_experiments
```
This script logs all runs to the experiment name: `hyperparameter-tuning`.

## MLflow Tracking Details

The pipeline logs the following information for reproducibility:
* [cite_start]**Parameters**: model type, n_factors, n_epochs, learning rate, and regularization[cite: 107, 108, 109].
* [cite_start]**Metrics**: RMSE and MAE[cite: 134, 135].
* [cite_start]**Artifacts**: prediction distribution plot and serialized `model.pkl` artifact[cite: 118, 138].

## Final Results

Dựa trên báo cáo thí nghiệm thực tế:
* **Total Successful Experiments**: 9 runs.
* **Best Run ID**: `b90591906efd48a08293bc95cd4fba00`.
* **Selected Model**: **SVD**.
* **Hyperparameters**: `n_factors=50`, `n_epochs=20`, `lr_all=0.005`, `reg_all=0.02`.
* **RMSE**: **0.9333**.
* **MAE**: **0.7355**.
* **Registered Model**: `movie_rating_model`.
* [cite_start]**Model Stage**: `Production`[cite: 212].

## Model Registry Behavior

The registry step in `pipeline/registry.py` performs the following logic:
1.  [cite_start]Finds the best run by the lowest **RMSE** in the experiment[cite: 200].
2.  [cite_start]Registers the model artifact (`runs:/<run_id>/model`) as `movie_rating_model`[cite: 205, 206].
3.  [cite_start]Automatically transitions the registered version to the **Production** stage[cite: 212].

## Common Commands

* **Stop services**: `docker compose down`
* **Stop and remove volumes**: `docker compose down -v`
* **View service logs**: `docker compose logs -f airflow-scheduler`

## Deliverables Mapping to Rubric

* [cite_start]**Pipeline Quality**: modular structure and reproducible stages in `pipeline/` (35%)[cite: 318].
* [cite_start]**Experiment Tracking**: MLflow integration for parameters, metrics, and artifacts (25%)[cite: 318].
* [cite_start]**Airflow Automation**: Automated DAG with schedule and dependency management (20%)[cite: 318].
* [cite_start]**Documentation**: Detailed README and Experiment Report (20%)[cite: 318].