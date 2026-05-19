# FinSight AI — MLOps & Infrastructure Layer

Production infrastructure on AWS via Terraform. CI/CD via GitHub Actions.
Kubernetes deployments via Helm. ML lifecycle via MLflow + GitHub Actions.

## Architecture

```
                    FinSight AI — AWS Production Infrastructure
┌─────────────────────────────────────────────────────────────────────────┐
│  NETWORK                                                                │
│  VPC (10.0.0.0/16) · 3 AZs · Public + Private subnets · 3 NAT gateways│
└─────────────────────────────────────────────────────────────────────────┘
┌──────────────────────────┐  ┌─────────────────────────────────────────┐
│  COMPUTE (EKS)           │  │  DATA                                   │
│  system:  t3.medium ×2   │  │  MSK (Kafka):  m5.large × 3 brokers    │
│  api:     c5.large ×2–10 │  │  RDS (PG):     t3.small, Multi-AZ      │
│  ml:      c5.2xlarge ×1–6│  │  ElastiCache:  r6g.large ×2 (HA)      │
│  spark:   r5.2xlarge ×0–8│  │  S3:           5 buckets (Delta + MLflow│
└──────────────────────────┘  └─────────────────────────────────────────┘
┌─────────────────────────────────────────────────────────────────────────┐
│  CI/CD (GitHub Actions)                                                 │
│  PR → lint + test + tf plan                                            │
│  main push → build images + deploy staging + smoke tests               │
│  tag v*.*.* → deploy production (manual approval gate)                 │
│  Sunday 2 AM → drift detection → retraining if PSI > 0.10             │
└─────────────────────────────────────────────────────────────────────────┘
```

## Repository structure

```
mlops/
├── terraform/
│   ├── modules/
│   │   ├── vpc/main.tf          VPC, subnets, NAT gateways
│   │   ├── eks/main.tf          EKS cluster, 4 node groups
│   │   ├── rds/main.tf          MSK (Kafka), RDS (PG), ElastiCache (Redis)
│   │   └── s3/main.tf           S3 buckets, IAM IRSA roles
│   └── environments/prod/main.tf  Wires all modules + ECR + ACM
├── github_actions/workflows/
│   ├── ci_cd.yml               Full CI/CD (lint → test → build → deploy)
│   └── ml_retrain.yml          Weekly/drift-triggered model retraining
├── docker/
│   ├── api/Dockerfile           Multi-stage, non-root, < 400 MB
│   └── ingestion/Dockerfile     Kafka producers container
├── helm/finsight/
│   ├── Chart.yaml
│   ├── values.yaml              Default values (overridden per env)
│   └── templates/
│       ├── api-deployment.yaml  Deployment + HPA + PDB + Service
│       ├── spark-job.yaml       SparkApplication CRD
│       └── _helpers.tpl         Helm template helpers
├── monitoring/
│   └── drift_detection_dag.py   PSI-based drift → GitHub Actions trigger
├── scripts/
│   └── smoke_test.py            11 post-deploy HTTP smoke tests
└── tests/
    └── test_infrastructure.py   boto3-based AWS resource verification
```

## Quick start (local development, no AWS needed)

```bash
# The full stack runs on Docker — AWS is only for production.
# See the root setup.sh for local development.
cd /path/to/finsight-ai && ./setup.sh
```

## Provisioning AWS infrastructure

```bash
# Prerequisites: AWS CLI configured, Terraform 1.8+

# 1. Create the Terraform state bucket (one-time, manual)
aws s3 mb s3://finsight-terraform-state-prod --region us-east-1
aws s3api put-bucket-versioning \
  --bucket finsight-terraform-state-prod \
  --versioning-configuration Status=Enabled
aws dynamodb create-table \
  --table-name finsight-terraform-locks \
  --attribute-definitions AttributeName=LockID,AttributeType=S \
  --key-schema AttributeName=LockID,KeyType=HASH \
  --billing-mode PAY_PER_REQUEST

# 2. Create prod.tfvars
cat > mlops/terraform/environments/prod/prod.tfvars <<EOF
account_id = "123456789012"
EOF

# 3. Apply
cd mlops/terraform/environments/prod
terraform init
terraform plan -var-file="prod.tfvars"
terraform apply -var-file="prod.tfvars"

# 4. Configure kubectl
aws eks update-kubeconfig --name finsight-prod-eks --region us-east-1
kubectl get nodes   # Should show 4 node groups
```

## Deploying to EKS

```bash
# Install the Helm chart
helm upgrade --install finsight-prod mlops/helm/finsight \
  --namespace finsight \
  --create-namespace \
  --set global.environment=prod \
  --set global.imageTag=v1.0.0 \
  --set global.ecrRegistry=123456789012.dkr.ecr.us-east-1.amazonaws.com \
  --values mlops/helm/finsight/values-prod.yaml \
  --wait

# Verify
kubectl get pods -n finsight
kubectl get hpa  -n finsight

# Check smoke tests
python mlops/scripts/smoke_test.py --base-url https://api.finsight.ai
```

## CI/CD secrets required

Set in GitHub repository → Settings → Secrets and Variables → Actions:

| Secret | Description |
|---|---|
| `AWS_ACCOUNT_ID` | AWS account number |
| `SLACK_WEBHOOK_URL` | Slack webhook for deploy notifications |
| `SLACK_BOT_TOKEN` | Slack bot token |
| `SLACK_DEPLOY_CHANNEL` | Channel for deploy alerts |
| `SLACK_ML_CHANNEL` | Channel for ML training alerts |
| `GITHUB_TOKEN` | Auto-provided by GitHub Actions |
| `MLFLOW_TRACKING_URI` | MLflow server URL (set as Actions env) |

## Key design decisions

**Why 4 separate node groups (not one big group)?**
Each workload has a different resource profile. API pods need CPU bursts for async I/O. Spark needs sustained high memory for shuffle. ML inference needs CPU + memory for model loading. Separate node groups allow: (1) right-sizing each instance type, (2) independent scaling policies, (3) Spot instances on non-critical workloads (Spark, ML) with On-Demand for API. Estimated cost savings: ~40% vs. one over-provisioned On-Demand group.

**Why IRSA over node IAM roles?**
Least-privilege per pod. Node IAM roles give all pods on the node the same AWS permissions. IRSA (IAM Roles for Service Accounts) maps each K8s ServiceAccount to a specific IAM role via OIDC. Compromise of the Spark pod = S3 read access only, not RDS credentials or ECR push rights.

**Why Helm --atomic for deploys?**
`--atomic` means: if any pod fails to become Ready within the timeout, Helm automatically rolls back to the previous release. This gives us zero-effort rollback on bad deploys — the pipeline fails, the old version stays running, and we get a Slack notification. Without --atomic, a bad deploy could leave a cluster in a partially-updated state.

**Why PSI over KS test for drift detection?**
PSI is the financial industry standard for model validation (used by bank model risk teams for scorecard monitoring since the 1990s). KS test is better for detecting any distribution difference, but PSI gives a business-interpretable number with established thresholds (0.1/0.2). When I'm talking to a risk manager or compliance officer about model monitoring, PSI 0.18 is immediately interpretable; KS p-value 0.003 is not.

**Why drift detection triggers GitHub Actions via API dispatch?**
Decouples the detection (Airflow) from the retraining (GitHub Actions). The GitHub Actions workflow has the model training logic, Docker build, ECR push, and Helm deploy all wired up correctly. Re-using that workflow for drift-triggered retraining ensures parity between scheduled and drift-triggered runs. Calling it via repository_dispatch means we get the full CI/CD pipeline (tests, quality gates, staged deployment) even for automated retraining — not just a raw Python script.

## Running tests

```bash
# Infrastructure tests (requires AWS credentials)
AWS_PROFILE=finsight-staging pytest mlops/tests/test_infrastructure.py -v

# Smoke tests (requires deployed API)
python mlops/scripts/smoke_test.py --base-url https://api-staging.finsight.ai

# Terraform validate (no AWS needed)
cd mlops/terraform/environments/prod
terraform init && terraform validate
```
