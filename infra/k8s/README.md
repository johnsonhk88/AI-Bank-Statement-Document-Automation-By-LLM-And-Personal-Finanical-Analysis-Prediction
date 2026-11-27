# MicroK8s stub

Not production: no TLS, no HA Postgres, no NetworkPolicy.

```bash
microk8s enable dns storage
# optional: microk8s enable gpu
docker build -t bankai/backend:local -f infra/backend.Dockerfile .
docker build -t bankai/frontend:local frontend/
microk8s ctr image import <(docker save bankai/backend:local bankai/frontend:local)  # or use a registry

cp infra/k8s/secret.yaml.example infra/k8s/secret.yaml
# edit secret.yaml
microk8s kubectl apply -k infra/k8s
```

Services inside the cluster: Postgres, Redis, Qdrant, RustFS, backend, worker, frontend.

Images default to `bankai/backend:local` and `bankai/frontend:local`. PDFs go to RustFS; ledger rows go to Postgres.
