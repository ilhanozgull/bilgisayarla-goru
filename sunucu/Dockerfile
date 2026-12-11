# Hugging Face Spaces (Docker) için. Space 7860 portunu dinler.
FROM python:3.13-slim

RUN useradd -m -u 1000 kullanici
USER kullanici
ENV PATH="/home/kullanici/.local/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /home/kullanici/app

COPY --chown=kullanici requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=kullanici app.py .
COPY --chown=kullanici model/ model/

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
