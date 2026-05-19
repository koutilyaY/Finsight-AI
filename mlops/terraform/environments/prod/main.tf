# terraform/environments/prod/main.tf
#
# Production environment: wires all modules together.
# Applies against AWS account via:
#   cd terraform/environments/prod
#   terraform init
#   terraform plan -var-file="prod.tfvars"
#   terraform apply -var-file="prod.tfvars"
#
# Remote state: S3 + DynamoDB locking.
# State bucket must be created manually BEFORE first apply (chicken-and-egg).

terraform {
  required_version = ">= 1.8.0"

  required_providers {
    aws    = { source = "hashicorp/aws",    version = "~> 5.0"  }
    random = { source = "hashicorp/random", version = "~> 3.6"  }
    helm   = { source = "hashicorp/helm",   version = "~> 2.13" }
  }

  backend "s3" {
    bucket         = "finsight-terraform-state-prod"
    key            = "prod/terraform.tfstate"
    region         = "us-east-1"
    dynamodb_table = "finsight-terraform-locks"
    encrypt        = true
  }
}

provider "aws" {
  region = var.aws_region
  default_tags { tags = { Project = "finsight", Environment = "prod", ManagedBy = "terraform" } }
}

# ── Variables ─────────────────────────────────────────────────────────────────
variable "aws_region"    { default = "us-east-1" }
variable "project"       { default = "finsight" }
variable "environment"   { default = "prod" }
variable "account_id"    {}

data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

# ── Module: VPC ───────────────────────────────────────────────────────────────
module "vpc" {
  source      = "../../modules/vpc"
  project     = var.project
  environment = var.environment
  vpc_cidr    = "10.0.0.0/16"
  azs         = ["us-east-1a", "us-east-1b", "us-east-1c"]
}

# ── Module: EKS ───────────────────────────────────────────────────────────────
module "eks" {
  source          = "../../modules/eks"
  project         = var.project
  environment     = var.environment
  vpc_id          = module.vpc.vpc_id
  private_subnets = module.vpc.private_subnets
}

# ── Module: MSK (Kafka) ───────────────────────────────────────────────────────
module "msk" {
  source          = "../../modules/rds"   # rds.tf contains MSK too
  project         = var.project
  environment     = var.environment
  vpc_id          = module.vpc.vpc_id
  private_subnets = module.vpc.private_subnets
}

# ── Module: S3 + IAM ──────────────────────────────────────────────────────────
module "storage" {
  source           = "../../modules/s3"
  project          = var.project
  environment      = var.environment
  eks_oidc_issuer  = module.eks.cluster_endpoint   # Used for IRSA trust policies
  account_id       = data.aws_caller_identity.current.account_id
}

# ── ECR Repositories ──────────────────────────────────────────────────────────
# One repo per service — enables independent image tagging and lifecycle policies.

resource "aws_ecr_repository" "services" {
  for_each = toset(["api", "ingestion", "processing", "feature-store", "streamlit", "mlflow"])

  name                 = "finsight/${each.value}"
  image_tag_mutability = "IMMUTABLE"   # Immutable tags: once pushed, a sha256 tag never changes

  image_scanning_configuration { scan_on_push = true }
  encryption_configuration { encryption_type = "AES256" }

  tags = { Service = each.value }
}

resource "aws_ecr_lifecycle_policy" "services" {
  for_each   = aws_ecr_repository.services
  repository = each.value.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep last 20 images"
      selection     = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 20 }
      action        = { type = "expire" }
    }]
  })
}

# ── ACM Certificate (TLS) ─────────────────────────────────────────────────────
resource "aws_acm_certificate" "main" {
  domain_name               = "finsight.ai"
  subject_alternative_names = ["*.finsight.ai", "api.finsight.ai", "grafana.finsight.ai"]
  validation_method         = "DNS"
  lifecycle { create_before_destroy = true }
}

# ── Outputs ───────────────────────────────────────────────────────────────────
output "eks_cluster_name"     { value = module.eks.cluster_name }
output "eks_cluster_endpoint" { value = module.eks.cluster_endpoint }
output "vpc_id"               { value = module.vpc.vpc_id }
output "rds_endpoint"         { value = module.msk.rds_endpoint }
output "redis_endpoint"       { value = module.msk.redis_endpoint }
output "bucket_gold"          { value = module.storage.bucket_gold }
output "bucket_mlflow"        { value = module.storage.bucket_mlflow }
output "ecr_repositories" {
  value = { for k, v in aws_ecr_repository.services : k => v.repository_url }
}
