FROM python:3.12-slim

WORKDIR /app

# Dépendances d'abord : cette couche est mise en cache tant que requirements-api.txt ne change pas
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Code et modèle
COPY src/ src/
COPY api/ api/
COPY models/ models/

# Utilisateur non root, avec un dossier logs/ inscriptible pour le journal des prédictions
RUN useradd --create-home appuser && mkdir -p logs && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
