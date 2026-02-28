# ---------- Base Image ----------
FROM python:3.11-slim

# ---------- Set working directory ----------
WORKDIR /app

# ---------- Set environment variables ----------
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# ---------- Install system dependencies ----------
RUN apt-get update && apt-get install -y \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1 \
 && rm -rf /var/lib/apt/lists/*

# ---------- Copy requirements first for caching ----------
COPY requirements.txt .

# ---------- Upgrade pip and install dependencies ----------
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# ---------- Copy application code ----------
COPY . .

# ---------- Expose port ----------
EXPOSE 8000

# ---------- Run FastAPI ----------
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
