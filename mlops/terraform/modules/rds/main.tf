# terraform/modules/msk/main.tf  — Amazon MSK (managed Kafka)
# terraform/modules/rds/main.tf  — RDS PostgreSQL (MLflow + Feast registries)
# terraform/modules/elasticache/main.tf — ElastiCache Redis (online features)
# Combined into one file for the portfolio; split per module in production.

# ╔══════════════════════════════════════════════════════════════╗
# ║  MSK — Amazon Managed Streaming for Kafka                   ║
# ║  3 brokers, MSK Serverless considered but rejected:         ║
# ║  Serverless has no Schema Registry support, which is        ║
# ║  critical for our Avro contracts.                           ║
# ╚══════════════════════════════════════════════════════════════╝

variable "project"         {}
variable "environment"     {}
variable "vpc_id"          {}
variable "private_subnets" { type = list(string) }

locals {
  name = "${var.project}-${var.environment}"
  tags = { Project = var.project, Environment = var.environment, ManagedBy = "terraform" }
}

# MSK security group
resource "aws_security_group" "msk" {
  name        = "${local.name}-msk-sg"
  vpc_id      = var.vpc_id
  description = "MSK broker access — EKS nodes only"

  ingress {
    from_port       = 9092
    to_port         = 9092
    protocol        = "tcp"
    cidr_blocks     = ["10.0.0.0/8"]   # VPC-internal only
    description     = "Kafka plaintext (internal)"
  }
  ingress {
    from_port       = 9094
    to_port         = 9094
    protocol        = "tcp"
    cidr_blocks     = ["10.0.0.0/8"]
    description     = "Kafka TLS"
  }
  ingress {
    from_port       = 2181
    to_port         = 2181
    protocol        = "tcp"
    cidr_blocks     = ["10.0.0.0/8"]
    description     = "Zookeeper"
  }
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
  tags = local.tags
}

resource "aws_msk_configuration" "main" {
  name              = "${local.name}-msk-config"
  kafka_versions    = ["3.6.0"]
  server_properties = <<-PROPS
    auto.create.topics.enable=false
    default.replication.factor=3
    min.insync.replicas=2
    num.partitions=12
    log.retention.hours=168
    log.segment.bytes=1073741824
    compression.type=snappy
    delete.topic.enable=true
  PROPS
}

resource "aws_msk_cluster" "main" {
  cluster_name           = "${local.name}-kafka"
  kafka_version          = "3.6.0"
  number_of_broker_nodes = 3           # One per AZ

  broker_node_group_info {
    instance_type   = "kafka.m5.large" # 2 vCPU, 8 GB — baseline; scale to xlarge if throughput > 50 MB/s
    client_subnets  = var.private_subnets
    storage_info {
      ebs_storage_info { volume_size = 1000 }  # 1 TB per broker
    }
    security_groups = [aws_security_group.msk.id]
  }

  configuration_info {
    arn      = aws_msk_configuration.main.arn
    revision = aws_msk_configuration.main.latest_revision
  }

  encryption_info {
    encryption_in_transit { client_broker = "TLS", in_cluster = true }
  }

  enhanced_monitoring = "PER_TOPIC_PER_BROKER"

  broker_logs {
    cloudwatch_logs {
      enabled   = true
      log_group = "/aws/msk/${local.name}"
    }
  }

  tags = local.tags
}

output "msk_bootstrap_brokers_tls" { value = aws_msk_cluster.main.bootstrap_brokers_tls }
output "msk_zookeeper_connect"     { value = aws_msk_cluster.main.zookeeper_connect_string }


# ╔══════════════════════════════════════════════════════════════╗
# ║  RDS PostgreSQL — MLflow registry + Feast registry         ║
# ║  Two databases on one instance (cost savings for portfolio) ║
# ║  Production: separate instances per concern                 ║
# ╚══════════════════════════════════════════════════════════════╝

resource "aws_security_group" "rds" {
  name   = "${local.name}-rds-sg"
  vpc_id = var.vpc_id
  ingress {
    from_port   = 5432
    to_port     = 5432
    protocol    = "tcp"
    cidr_blocks = ["10.0.0.0/8"]
    description = "PostgreSQL — EKS nodes only"
  }
  egress {
    from_port = 0; to_port = 0; protocol = "-1"; cidr_blocks = ["0.0.0.0/0"]
  }
  tags = local.tags
}

resource "aws_db_subnet_group" "main" {
  name       = "${local.name}-rds-subnet-group"
  subnet_ids = var.private_subnets
  tags       = local.tags
}

resource "random_password" "rds" {
  length  = 24
  special = false
}

resource "aws_secretsmanager_secret" "rds_password" {
  name = "${local.name}/rds/master-password"
  tags = local.tags
}

resource "aws_secretsmanager_secret_version" "rds_password" {
  secret_id     = aws_secretsmanager_secret.rds_password.id
  secret_string = random_password.rds.result
}

resource "aws_db_instance" "main" {
  identifier        = "${local.name}-postgres"
  engine            = "postgres"
  engine_version    = "16.2"
  instance_class    = "db.t3.small"    # dev: t3.micro; prod: db.r7g.large
  allocated_storage = 100
  storage_type      = "gp3"
  storage_encrypted = true

  db_name  = "finsight"
  username = "finsight_admin"
  password = random_password.rds.result

  db_subnet_group_name   = aws_db_subnet_group.main.name
  vpc_security_group_ids = [aws_security_group.rds.id]

  multi_az               = true          # HA: standby in second AZ
  backup_retention_period = 7
  backup_window           = "03:00-04:00"
  maintenance_window      = "Mon:04:00-Mon:05:00"
  deletion_protection     = true
  skip_final_snapshot     = false
  final_snapshot_identifier = "${local.name}-postgres-final"

  performance_insights_enabled = true
  monitoring_interval          = 60

  tags = local.tags
}

output "rds_endpoint" { value = aws_db_instance.main.endpoint }
output "rds_password_secret_arn" { value = aws_secretsmanager_secret.rds_password.arn }


# ╔══════════════════════════════════════════════════════════════╗
# ║  ElastiCache Redis — Online feature store                   ║
# ║  Cluster mode disabled (single shard) — sufficient for      ║
# ║  our 200 MB feature dataset with 2 GB node memory.          ║
# ║  Enable cluster mode when: dataset > 15 GB                  ║
# ╚══════════════════════════════════════════════════════════════╝

resource "aws_security_group" "redis" {
  name   = "${local.name}-redis-sg"
  vpc_id = var.vpc_id
  ingress {
    from_port   = 6379
    to_port     = 6379
    protocol    = "tcp"
    cidr_blocks = ["10.0.0.0/8"]
    description = "Redis — EKS nodes only"
  }
  egress {
    from_port = 0; to_port = 0; protocol = "-1"; cidr_blocks = ["0.0.0.0/0"]
  }
  tags = local.tags
}

resource "aws_elasticache_subnet_group" "main" {
  name       = "${local.name}-redis-subnet-group"
  subnet_ids = var.private_subnets
  tags       = local.tags
}

resource "aws_elasticache_replication_group" "main" {
  replication_group_id = "${local.name}-redis"
  description          = "FinSight AI online feature store"

  node_type               = "cache.r6g.large"   # 2 vCPU, 13 GB — fits our feature dataset
  num_cache_clusters      = 2                    # Primary + 1 read replica
  parameter_group_name    = "default.redis7"
  port                    = 6379
  subnet_group_name       = aws_elasticache_subnet_group.main.name
  security_group_ids      = [aws_security_group.redis.id]

  at_rest_encryption_enabled  = true
  transit_encryption_enabled  = true
  automatic_failover_enabled  = true            # Auto-promote replica on primary failure
  multi_az_enabled            = true

  snapshot_retention_limit = 5
  snapshot_window          = "03:30-04:30"

  log_delivery_configuration {
    destination      = "/aws/elasticache/${local.name}/redis"
    destination_type = "cloudwatch-logs"
    log_format       = "json"
    log_type         = "slow-log"
  }

  tags = local.tags
}

output "redis_endpoint"         { value = aws_elasticache_replication_group.main.primary_endpoint_address }
output "redis_reader_endpoint"  { value = aws_elasticache_replication_group.main.reader_endpoint_address }
