# terraform/modules/eks/main.tf
#
# EKS cluster for FinSight AI workloads.
#
# Node groups:
#   system   — kube-system, monitoring, cert-manager (t3.medium, 2–4 nodes)
#   api      — FastAPI, Feature Server, Streamlit (c5.large, 2–6 nodes, auto-scale)
#   ml       — LangGraph workflow, XGBoost inference (c5.2xlarge, 1–4 nodes)
#   spark    — PySpark jobs via Spark Operator (r5.2xlarge, 0–6 nodes, scale to 0)
#
# Interview talking point:
#   "I separated ML inference and Spark onto different node groups because
#    their resource profiles are opposite — inference needs CPU bursts and fast
#    memory access, Spark needs sustained high memory with sequential I/O.
#    Separate node groups let me use c5 (compute-optimised) for inference and
#    r5 (memory-optimised) for Spark without over-provisioning either."

variable "project"         {}
variable "environment"     {}
variable "cluster_version" { default = "1.30" }
variable "vpc_id"          {}
variable "private_subnets" { type = list(string) }

locals {
  name = "${var.project}-${var.environment}"
  tags = {
    Project     = var.project
    Environment = var.environment
    ManagedBy   = "terraform"
  }
}

# ── IAM role for EKS control plane ───────────────────────────────────────────
resource "aws_iam_role" "eks_cluster" {
  name = "${local.name}-eks-cluster-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "eks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
  tags = local.tags
}

resource "aws_iam_role_policy_attachment" "eks_cluster_policy" {
  role       = aws_iam_role.eks_cluster.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKSClusterPolicy"
}

# ── EKS Cluster ───────────────────────────────────────────────────────────────
resource "aws_eks_cluster" "main" {
  name     = "${local.name}-eks"
  role_arn = aws_iam_role.eks_cluster.arn
  version  = var.cluster_version

  vpc_config {
    subnet_ids              = var.private_subnets
    endpoint_private_access = true
    endpoint_public_access  = true    # Lock down in prod (VPN access only)
  }

  enabled_cluster_log_types = ["api", "audit", "authenticator", "controllerManager", "scheduler"]

  tags       = local.tags
  depends_on = [aws_iam_role_policy_attachment.eks_cluster_policy]
}

# ── IAM role for EKS worker nodes ────────────────────────────────────────────
resource "aws_iam_role" "eks_node" {
  name = "${local.name}-eks-node-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
  tags = local.tags
}

resource "aws_iam_role_policy_attachment" "eks_worker_node" {
  for_each = toset([
    "arn:aws:iam::aws:policy/AmazonEKSWorkerNodePolicy",
    "arn:aws:iam::aws:policy/AmazonEKS_CNI_Policy",
    "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly",
    "arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess",        # Read Gold Delta tables
    "arn:aws:iam::aws:policy/CloudWatchAgentServerPolicy",   # Metrics/logs to CloudWatch
  ])
  role       = aws_iam_role.eks_node.name
  policy_arn = each.value
}

# ── Node groups ───────────────────────────────────────────────────────────────

# System node group — always running, small, for platform services
resource "aws_eks_node_group" "system" {
  cluster_name    = aws_eks_cluster.main.name
  node_group_name = "system"
  node_role_arn   = aws_iam_role.eks_node.arn
  subnet_ids      = var.private_subnets
  instance_types  = ["t3.medium"]
  capacity_type   = "ON_DEMAND"

  scaling_config {
    desired_size = 2
    min_size     = 2
    max_size     = 4
  }

  labels = { role = "system" }
  taint  { key = "role", value = "system", effect = "NO_SCHEDULE" }
  tags   = merge(local.tags, { "k8s.io/cluster-autoscaler/enabled" = "true" })
  depends_on = [aws_iam_role_policy_attachment.eks_worker_node]
}

# API node group — FastAPI, Feature Server, Streamlit
resource "aws_eks_node_group" "api" {
  cluster_name    = aws_eks_cluster.main.name
  node_group_name = "api"
  node_role_arn   = aws_iam_role.eks_node.arn
  subnet_ids      = var.private_subnets
  instance_types  = ["c5.large"]       # 2 vCPU, 4 GB — good for async I/O
  capacity_type   = "ON_DEMAND"

  scaling_config {
    desired_size = 2
    min_size     = 2
    max_size     = 10                  # Scale out during market hours
  }

  labels = { role = "api" }
  tags   = merge(local.tags, { "k8s.io/cluster-autoscaler/enabled" = "true" })
  depends_on = [aws_iam_role_policy_attachment.eks_worker_node]
}

# ML node group — LangGraph workflow, XGBoost inference
resource "aws_eks_node_group" "ml" {
  cluster_name    = aws_eks_cluster.main.name
  node_group_name = "ml"
  node_role_arn   = aws_iam_role.eks_node.arn
  subnet_ids      = var.private_subnets
  instance_types  = ["c5.2xlarge"]    # 8 vCPU, 16 GB — burst CPU for FinBERT/XGBoost
  capacity_type   = "SPOT"            # Cost savings: ML jobs tolerate interruption

  scaling_config {
    desired_size = 1
    min_size     = 1
    max_size     = 6
  }

  labels = { role = "ml" }
  tags   = merge(local.tags, { "k8s.io/cluster-autoscaler/enabled" = "true" })
  depends_on = [aws_iam_role_policy_attachment.eks_worker_node]
}

# Spark node group — PySpark Bronze/Silver jobs
resource "aws_eks_node_group" "spark" {
  cluster_name    = aws_eks_cluster.main.name
  node_group_name = "spark"
  node_role_arn   = aws_iam_role.eks_node.arn
  subnet_ids      = var.private_subnets
  instance_types  = ["r5.2xlarge"]    # 8 vCPU, 64 GB — memory-optimised for Spark
  capacity_type   = "SPOT"

  scaling_config {
    desired_size = 0                  # Scale to zero when no Spark jobs running
    min_size     = 0
    max_size     = 8
  }

  labels = { role = "spark" }
  tags   = merge(local.tags, { "k8s.io/cluster-autoscaler/enabled" = "true" })
  depends_on = [aws_iam_role_policy_attachment.eks_worker_node]
}

# ── Outputs ───────────────────────────────────────────────────────────────────
output "cluster_name"      { value = aws_eks_cluster.main.name }
output "cluster_endpoint"  { value = aws_eks_cluster.main.endpoint }
output "cluster_ca"        { value = aws_eks_cluster.main.certificate_authority[0].data }
output "node_role_arn"     { value = aws_iam_role.eks_node.arn }
