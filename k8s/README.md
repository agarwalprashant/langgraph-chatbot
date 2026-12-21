# Running the chatbot on Kubernetes

```
Browser → load balancer → frontend Service → frontend pods
                                                  ↓
                              api Service → api pods → PostgreSQL, Qdrant, internet
```

| Folder | What it holds |
|---|---|
| `base/` | Everything that is the same everywhere |
| `local/` | Adds PostgreSQL and Qdrant pods, for minikube |
| `gke/` | Adds HTTPS, Secret Manager and managed databases, for Google Cloud |

`kubectl kustomize k8s/local` prints the final YAML without applying it.

## Run it locally

You need Docker, minikube, `.env` and `frontend/.env.local`.

```bash
./k8s/local.sh up      # build and deploy
./k8s/local.sh open    # http://localhost:3000 (stop "npm run dev" first)
./k8s/local.sh stop    # pause, keeping the data
./k8s/local.sh delete  # remove everything, including the data
```

Run `up` again after a code change, or to resume after `stop`. On the very first start, one `setup` pod may show `Error` and an API pod may restart once, because the databases are still starting. Kubernetes retries until it works.

## Try it yourself

Set this first, so every command goes to the right cluster:

```bash
alias k='kubectl --context chatbot -n chatbot'
```

| Try | Command | What to look for |
|---|---|---|
| Self-healing | `k delete pod -l app=api --wait=false; k get pods -w` | The Deployment replaces the pods by itself |
| Readiness | `k scale statefulset qdrant --replicas=0`, then `k get pods` | API pods become `0/1` but do **not** restart. Scale back to 1 |
| Lasting data | `k delete pod postgres-0` | It returns with the same name and data |
| Rolling update | `k rollout restart deployment/api; k rollout status deployment/api` | New pods are ready before old ones stop |
| Rollback | `k rollout undo deployment/api` | The previous version returns |
| Network policy | `k exec deploy/frontend -- node -e "fetch('http://qdrant:6333',{signal:AbortSignal.timeout(4000)}).then(()=>console.log('open'),()=>console.log('blocked'))"` | `blocked`: only the API may reach the databases |
| Autoscaling | Start the load below, then `k get hpa -w` in another terminal | CPU passes the 70% target and pods go from 2 to 4. They return to 2 about 5 minutes after the load ends |

```bash
# 90 seconds of load on /health. It never calls OpenAI, so it is free.
k exec deploy/frontend -- node -e "const end=Date.now()+90000;const run=async()=>{while(Date.now()<end)await fetch('http://api:8000/health').then(r=>r.text())};Promise.all(Array.from({length:12},run)).then(()=>console.log('done'))"
```

`<unknown>` in `k get hpa` is normal for the first minutes: CPU measured while a new pod was still starting is ignored.

When something is wrong, work through these in order: `k get pods`, `k describe pod NAME` (read the events at the bottom), `k logs NAME`, `k logs NAME --previous`.

| Status | Usual cause |
|---|---|
| `ImagePullBackOff` | Wrong image name or tag, or no permission to pull it |
| `CreateContainerConfigError` | A ConfigMap or Secret is missing |
| `CrashLoopBackOff` | The app starts and exits; read `logs --previous` |
| `Pending` | No node has the requested CPU or memory |
| `OOMKilled` | The memory limit is too low, or there is a leak |
| Running but `0/1` | The readiness probe is failing |

## Interview questions, answered from this project

**Why have both a liveness and a readiness probe?**
Liveness restarts a pod; readiness only stops its traffic. If liveness checked PostgreSQL, a database outage would restart every API pod over and over and make recovery slower. So liveness uses `/live` and readiness uses `/health`.

**What is the downside of checking a database in readiness?**
All pods become unready together, so the whole API is unavailable while Qdrant is down. That is acceptable here because loading a conversation needs both stores. If chat could work without Qdrant, readiness should check only PostgreSQL.

**Deployment or StatefulSet?**
API and frontend pods are interchangeable, because chats live in PostgreSQL: Deployment. A database needs a fixed name and its own disk: StatefulSet. In production we use managed databases, so backups, upgrades and failover are not our job.

**How do you release without downtime?**
`maxUnavailable: 0` with a readiness probe means an old pod leaves only after a new one is ready. `preStop` waits for traffic to move away, and `terminationGracePeriodSeconds: 60` lets streaming replies finish.

**What is the difference between requests and limits?**
Requests reserve capacity: they decide where a pod is placed, and the autoscaler measures against them. Limits are a ceiling. Going over the memory limit kills the container; going over a CPU limit only slows it. We set no CPU limit, so pods can use spare CPU.

**Does autoscaling the API have a hidden limit?**
Yes, the database. Each pod opens up to 5 connections, so 4 pods use 20. During a release there are briefly more pods. Beyond PostgreSQL's limit you need a pooler such as PgBouncer.

**Is CPU the right thing to scale on here?**
Only partly. Pods mostly wait for OpenAI, so many slow replies may barely raise CPU. The number of active replies per pod would be a better signal, but needs a custom metric.

**Is a Kubernetes Secret encrypted?**
It is base64, which is encoding, not encryption. GKE encrypts stored data by default, but anyone allowed to read Secrets can see the values. That is why the originals are in Secret Manager and access is limited.

**What is Workload Identity?**
It lets a Kubernetes ServiceAccount act as a Google Cloud identity, so no key file exists to leak. Here only `secret-reader` can read the secrets.

**What do network policies add?**
By default any pod can call any other. We deny everything, then allow only frontend → API → databases and the internet. The policies need a network plugin that enforces them: GKE Autopilot does, plain minikube silently ignores them.

**Why a Job for database setup, and not the API's startup?**
Several API pods start together and would all run it at once. A Job runs once per release, and its failure is visible.

**Ingress or Gateway API?**
Ingress is simpler and still very common, so it is used here. Gateway API is the newer standard, with separate roles for the platform team and app teams.

**Why Kustomize and not Helm?**
Kustomize adjusts plain YAML and is built into `kubectl`. Helm adds templates and packaging, which helps when others install your app with their own settings.

## Deploy to GKE

**Not tested yet: `gke/` has been rendered, but never applied to a real cluster.** These steps create resources that cost money.

1. Create a project, then set the values used below:

   ```bash
   export PROJECT_ID=... REGION=...
   gcloud config set project $PROJECT_ID
   gcloud services enable container.googleapis.com artifactregistry.googleapis.com \
     sqladmin.googleapis.com secretmanager.googleapis.com servicenetworking.googleapis.com
   ```

2. Create the cluster, image registry and public IP:

   ```bash
   gcloud container clusters create-auto chatbot --location=$REGION --enable-secret-sync
   gcloud artifacts repositories create chatbot --repository-format=docker --location=$REGION
   gcloud compute addresses create chatbot-ip --global
   ```

3. Create a Cloud SQL PostgreSQL 16 instance with a **private IP** and backups on, and a Qdrant Cloud cluster.

4. Point your domain's DNS A record at the public IP. In the production Auth0 tenant, add `https://APP_DOMAIN/auth/callback` as a callback URL and `https://APP_DOMAIN` as a logout URL.

5. Create the six secrets listed in `gke/secrets.yaml`, and let the `secret-reader` ServiceAccount read each one:

   ```bash
   gcloud secrets create openai-api-key --data-file=-   # paste the value, then Ctrl-D
   gcloud secrets add-iam-policy-binding openai-api-key \
     --role=roles/secretmanager.secretAccessor \
     --member="principal://iam.googleapis.com/projects/PROJECT_NUMBER/locations/global/workloadIdentityPools/$PROJECT_ID.svc.id.goog/subject/ns/chatbot/sa/secret-reader"
   ```

   A pasted value must not end in a new line. End `database-url` with `?sslmode=require`.

6. Build for Google's processors. **An Apple Silicon Mac builds ARM images by default, which fail there with `exec format error`:**

   ```bash
   TAG=$(git rev-parse --short HEAD); REPO=$REGION-docker.pkg.dev/$PROJECT_ID/chatbot
   gcloud auth configure-docker $REGION-docker.pkg.dev
   docker build --platform linux/amd64 -t $REPO/api:$TAG --push .
   docker build --platform linux/amd64 -t $REPO/frontend:$TAG --push frontend
   ```

7. Replace the `CAPITALS` in `k8s/gke/`, then check and apply:

   ```bash
   gcloud container clusters get-credentials chatbot --location=$REGION
   kubectl config current-context        # make sure this is the GKE cluster
   kubectl diff -k k8s/gke
   kubectl -n chatbot delete job setup --ignore-not-found
   kubectl apply -k k8s/gke
   kubectl -n chatbot get managedcertificate,ingress   # the certificate can take up to an hour
   ```
