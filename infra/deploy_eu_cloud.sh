#!/usr/bin/env bash
# ==============================================================================
# EU Sovereign Cloud Deployment Helper
# Target Environments: Hetzner Cloud (Falkenstein/Nuremberg), Scaleway (Paris), OVHcloud
# Regulatory Scope: EU AI Act (Art. 14 Human Oversight), GDPR / DSGVO (Art. 9)
#
# NOTE: This script coordinates local container builds and deployments.
# It does NOT perform external cloud billing, account provisioning, or card charges.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "======================================================================"
echo "  Deploying AI Clinical Triage Assistant to EU Sovereign Host"
echo "  Data Sovereignty: EU-hosted only (Zero US Cloud dependencies)"
echo "======================================================================"

# 1. Prerequisite checks
command -v docker >/dev/null 2>&1 || { echo "ERROR: docker is not installed on this host."; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "ERROR: docker compose is required."; exit 1; }

# 2. Environment configuration
export KEYCLOAK_DB_PASSWORD="${KEYCLOAK_DB_PASSWORD:-$(openssl rand -hex 16 2>/dev/null || echo 'clinical_triage_keycloak_pwd')}"
export KEYCLOAK_ADMIN_PASSWORD="${KEYCLOAK_ADMIN_PASSWORD:-$(openssl rand -hex 16 2>/dev/null || echo 'clinical_triage_admin_pwd')}"

echo "==> Building and launching EU sovereign stack via docker-compose.prod.yml..."
cd "${ROOT_DIR}"
docker compose -f docker-compose.prod.yml build --no-cache
docker compose -f docker-compose.prod.yml up -d

echo "==> Waiting for services to initialize..."
sleep 5

echo "======================================================================"
echo "  EU Sovereign Stack Status:"
echo "   - Clinical API (FastAPI + EBM): http://localhost:8000/api/v1/health"
echo "   - Keycloak 24 IAM (GDPR Auth):  http://localhost:8080"
echo "======================================================================"
