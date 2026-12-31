FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    NEURAL_ODE_PLATFORM=oci \
    NEURAL_ODE_DEVICE=cpu \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NODE_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates build-essential curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 researcher
WORKDIR /opt/neural_ode_symbolic

COPY requirements/oci.txt /tmp/oci.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /tmp/oci.txt \
    && rm -f /tmp/oci.txt

COPY --chown=researcher:researcher . /opt/neural_ode_symbolic
RUN mkdir -p /opt/neural_ode_symbolic/oci_workspace/data \
             /opt/neural_ode_symbolic/oci_workspace/results \
             /opt/neural_ode_symbolic/oci_workspace/checkpoints \
             /opt/neural_ode_symbolic/oci_workspace/logs \
             /opt/neural_ode_symbolic/oci_workspace/figures_article \
             /opt/neural_ode_symbolic/oci_workspace/bundles \
    && chown -R researcher:researcher /opt/neural_ode_symbolic/oci_workspace

USER researcher

HEALTHCHECK --interval=60s --timeout=10s --retries=3 \
    CMD python scripts_cloud/check_env.py > /dev/null || exit 1

CMD ["python", "scripts_cloud/check_env.py"]
