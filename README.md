# Cryptojacking Detection Pipeline — Isolation Forest

Este repositorio contiene un pipeline para detectar cryptojacking usando Isolation Forest sobre ventanas de features extraídas de tráfico de red.

## Estructura
- `cryptojack_isolation_forest.py`: Script principal con funciones modulares para todo el flujo.
- `requirements.txt`: Dependencias necesarias.
- Carpeta `out_iso/`: Resultados exportados (predicciones, resumen por miner, metadatos).

## Uso rápido
1. Instala dependencias:
   ```bash
   pip install -r requirements.txt
   ```
2. Ejecuta el script:
   ```bash
   python cryptojack_isolation_forest.py
   ```
3. Revisa los resultados en la carpeta `out_iso/`.

## Integración MLOps
- Versiona el código con Git.
- Usa MLflow para registrar experimentos:
  - Agrega tracking de parámetros, métricas y artefactos.
  - Ejemplo de integración básica:
    ```python
    import mlflow
    mlflow.start_run()
    mlflow.log_param('n_estimators', N_ESTIMATORS)
    mlflow.log_metric('threshold', thr)
    mlflow.log_artifact(str(pred_path))
    mlflow.end_run()
    ```
- Puedes usar DVC para versionar datos y resultados.
- Despliega el modelo como API con FastAPI, Flask o MLflow Models.

## Personalización
- Cambia la ruta del CSV en la variable `CSV_PATH`.
- Ajusta los parámetros del modelo y persistencia según tu caso.

## Contacto
Para dudas o mejoras, abre un issue o contacta al autor.
