
"""Deployments Prefect du projet MLOps."""

from prefect import flow
from prefect.schedules import Cron

# Configuration
GITHUB_REPO = "https://github.com/RanaJaffel/Rana-Jaffel-mlops.git"
WORK_POOL = "mlops-pool"
TIMEZONE = "Africa/Tunis"


def deploy_flows():

    # 1. Pipeline complet : chaque nuit à 02h
    all_flow = flow.from_source(
        source=GITHUB_REPO,
        entrypoint="pipeline_prefect.py:all_flow",
    )

    all_flow.deploy(
        name="all-nightly",
        work_pool_name=WORK_POOL,
        schedule=Cron("0 2 * * *", timezone=TIMEZONE),
    )

    # 2. Réentraînement : chaque lundi à 03h
    train_flow = flow.from_source(
        source=GITHUB_REPO,
        entrypoint="pipeline_prefect.py:train_flow",
    )

    train_flow.deploy(
        name="train-weekly",
        work_pool_name=WORK_POOL,
        schedule=Cron("0 3 * * 1", timezone=TIMEZONE),
    )

    # 3. Vérification du code : lancement manuel
    code_flow = flow.from_source(
        source=GITHUB_REPO,
        entrypoint="pipeline_prefect.py:code_flow",
    )

    code_flow.deploy(
        name="code-manual",
        work_pool_name=WORK_POOL,
    )

    # 4. Évaluation : lancement manuel
    evaluate_flow = flow.from_source(
        source=GITHUB_REPO,
        entrypoint="pipeline_prefect.py:evaluate_flow",
    )

    evaluate_flow.deploy(
        name="evaluate-manual",
        work_pool_name=WORK_POOL,
    )

    print("Tous les deployments ont été enregistrés !")


if __name__ == "__main__":
    deploy_flows()
