# terraform/modules/s3/main.tf  +  modules/iam/main.tf
# S3 buckets for Delta Lake + MLflow artifacts + Feast staging.
# IAM roles using IRSA (IAM Roles for Service Accounts) — pod-level permissions.
#
# IRSA design:
#   Each K8s ServiceAccount maps to an IAM role via OIDC.
#   Pods assume their role via projected volume token — no static credentials.
#   This is the AWS-recommended way to give pods AWS access.
#
# Interview talking point:
#   "I used IRSA instead of node IAM roles because IRSA gives least-privilege
#    per pod. If someone compromises the Spark pod, they get S3 read access
#    to the Delta tables — not the RDS admin credentials or ECR push access.
#    Node IAM roles would give all pods on the node the same permissions."

variable "project"           {}
variable "environment"       {}
variable "eks_oidc_issuer"   {}
variable "account_id"        {}

locals {
  name = "${var.project}-${var.environment}"
  tags = { Project = var.project, Environment = var.environment, ManagedBy = "terraform" }
}

# ── S3 Buckets ────────────────────────────────────────────────────────────────

resource "aws_s3_bucket" "delta_bronze" {
  bucket        = "${local.name}-delta-bronze"
  force_destroy = false          # Never accidentally delete Bronze (immutable audit log)
  tags          = merge(local.tags, { Layer = "bronze", Tier = "raw" })
}

resource "aws_s3_bucket" "delta_silver" {
  bucket        = "${local.name}-delta-silver"
  force_destroy = false
  tags          = merge(local.tags, { Layer = "silver", Tier = "trusted" })
}

resource "aws_s3_bucket" "delta_gold" {
  bucket        = "${local.name}-delta-gold"
  force_destroy = false
  tags          = merge(local.tags, { Layer = "gold", Tier = "curated" })
}

resource "aws_s3_bucket" "mlflow_artifacts" {
  bucket        = "${local.name}-mlflow-artifacts"
  force_destroy = false
  tags          = merge(local.tags, { Service = "mlflow" })
}

resource "aws_s3_bucket" "checkpoints" {
  bucket        = "${local.name}-spark-checkpoints"
  force_destroy = true           # Checkpoints are ephemeral — OK to wipe
  tags          = merge(local.tags, { Service = "spark" })
}

# Lifecycle rules — auto-expire old Bronze data (7-day retention in Kafka; keep 90 in S3)
resource "aws_s3_bucket_lifecycle_configuration" "bronze" {
  bucket = aws_s3_bucket.delta_bronze.id
  rule {
    id     = "expire-bronze-raw"
    status = "Enabled"
    expiration { days = 90 }
    noncurrent_version_expiration { noncurrent_days = 30 }
  }
}

# Versioning on Gold (source of truth for AI agents)
resource "aws_s3_bucket_versioning" "gold" {
  bucket = aws_s3_bucket.delta_gold.id
  versioning_configuration { status = "Enabled" }
}

resource "aws_s3_bucket_versioning" "mlflow" {
  bucket = aws_s3_bucket.mlflow_artifacts.id
  versioning_configuration { status = "Enabled" }
}

# Block all public access on every bucket
resource "aws_s3_bucket_public_access_block" "all" {
  for_each = toset([
    aws_s3_bucket.delta_bronze.id,
    aws_s3_bucket.delta_silver.id,
    aws_s3_bucket.delta_gold.id,
    aws_s3_bucket.mlflow_artifacts.id,
    aws_s3_bucket.checkpoints.id,
  ])
  bucket                  = each.value
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# ── IRSA IAM Roles ────────────────────────────────────────────────────────────

data "aws_iam_openid_connect_provider" "eks" {
  url = var.eks_oidc_issuer
}

# Helper: build the OIDC trust policy for a given K8s namespace + service account
locals {
  oidc_subject_prefix = "system:serviceaccount"
}

resource "aws_iam_role" "spark" {
  name = "${local.name}-spark-irsa"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Federated = data.aws_iam_openid_connect_provider.eks.arn }
      Action    = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        StringEquals = {
          "${replace(data.aws_iam_openid_connect_provider.eks.url, "https://", "")}:sub" =
            "${local.oidc_subject_prefix}:finsight:spark-sa"
          "${replace(data.aws_iam_openid_connect_provider.eks.url, "https://", "")}:aud" =
            "sts.amazonaws.com"
        }
      }
    }]
  })
  tags = local.tags
}

resource "aws_iam_role_policy" "spark_s3" {
  name = "${local.name}-spark-s3-policy"
  role = aws_iam_role.spark.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:ListBucket"]
        Resource = [
          aws_s3_bucket.delta_bronze.arn, "${aws_s3_bucket.delta_bronze.arn}/*",
          aws_s3_bucket.delta_silver.arn, "${aws_s3_bucket.delta_silver.arn}/*",
          aws_s3_bucket.delta_gold.arn,   "${aws_s3_bucket.delta_gold.arn}/*",
          aws_s3_bucket.checkpoints.arn,  "${aws_s3_bucket.checkpoints.arn}/*",
        ]
      }
    ]
  })
}

resource "aws_iam_role" "mlflow" {
  name = "${local.name}-mlflow-irsa"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Federated = data.aws_iam_openid_connect_provider.eks.arn }
      Action    = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        StringEquals = {
          "${replace(data.aws_iam_openid_connect_provider.eks.url, "https://", "")}:sub" =
            "${local.oidc_subject_prefix}:finsight:mlflow-sa"
        }
      }
    }]
  })
  tags = local.tags
}

resource "aws_iam_role_policy" "mlflow_s3" {
  name = "${local.name}-mlflow-s3-policy"
  role = aws_iam_role.mlflow.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:ListBucket"]
      Resource = [
        aws_s3_bucket.mlflow_artifacts.arn,
        "${aws_s3_bucket.mlflow_artifacts.arn}/*",
      ]
    }]
  })
}

# ── Outputs ───────────────────────────────────────────────────────────────────
output "bucket_bronze"         { value = aws_s3_bucket.delta_bronze.bucket }
output "bucket_silver"         { value = aws_s3_bucket.delta_silver.bucket }
output "bucket_gold"           { value = aws_s3_bucket.delta_gold.bucket }
output "bucket_mlflow"         { value = aws_s3_bucket.mlflow_artifacts.bucket }
output "spark_role_arn"        { value = aws_iam_role.spark.arn }
output "mlflow_role_arn"       { value = aws_iam_role.mlflow.arn }
