#!/usr/bin/env bash
# Runs the chatbot on a local minikube cluster named "chatbot".
#   ./k8s/local.sh up      build, deploy and wait until everything is ready
#   ./k8s/local.sh open    make it available at http://localhost:3000 (stop "npm run dev" first)
#   ./k8s/local.sh stop    pause the cluster and keep its data
#   ./k8s/local.sh delete  remove the cluster and its data
set -euo pipefail
cd "$(dirname "$0")/.."

# Always name the cluster, so this can never touch another one you have selected.
k() { kubectl --context chatbot --namespace chatbot "$@"; }

case "${1:-}" in
up)
  # When resuming, minikube selects its own cluster even with --keep-context. Undo that.
  selected=$(kubectl config current-context 2>/dev/null || true)
  # Calico makes network policies work: minikube ignores them by default.
  minikube start -p chatbot --driver=docker --cpus=4 --memory=4096 --cni=calico \
    --addons=metrics-server --keep-context
  if [ -n "$selected" ]; then kubectl config use-context "$selected" >/dev/null; fi
  kubectl --context chatbot wait --for=condition=Ready node --all --timeout=180s

  # A new tag for every build. Reusing one tag makes it unclear which code is running.
  tag="local-$(date +%Y%m%d%H%M%S)"
  docker build -q -t "chatbot-api:$tag" .
  docker build -q -t "chatbot-frontend:$tag" frontend
  minikube -p chatbot image load "chatbot-api:$tag" "chatbot-frontend:$tag"

  # Secrets are sent straight from your .env files and never written to another file.
  k apply -f k8s/base/namespace.yaml
  k create secret generic api-secrets --dry-run=client -o yaml \
    --from-env-file=<(grep -E '^[A-Z]' .env | grep -vE '^(DATABASE_URL|QDRANT_)';
      echo 'DATABASE_URL=postgresql://langgraph:local-development-only@postgres:5432/langgraph') |
    k apply -f - >/dev/null
  k create secret generic frontend-secrets --dry-run=client -o yaml \
    --from-env-file=<(grep -E '^AUTH0_' frontend/.env.local) | k apply -f - >/dev/null

  k delete job setup --ignore-not-found
  kubectl kustomize k8s/local | sed -E "s/(image: chatbot-(api|frontend)):local$/\1:$tag/" | k apply -f -
  k rollout status statefulset/postgres --timeout=180s
  k rollout status statefulset/qdrant --timeout=180s
  k wait --for=condition=complete job/setup --timeout=180s
  k rollout status deployment/api --timeout=240s
  k rollout status deployment/frontend --timeout=120s
  k get pods
  ;;
open) k port-forward service/frontend "${PORT:-3000}:80" ;;
stop) minikube stop -p chatbot ;;
delete) minikube delete -p chatbot ;;
*) sed -n '2,6p' "$0"; exit 1 ;;
esac
