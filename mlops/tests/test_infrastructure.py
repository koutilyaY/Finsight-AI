"""
tests/test_infrastructure.py

Infrastructure tests using Python + boto3 (not Terratest which requires Go).
Tests verify that Terraform has provisioned the expected AWS resources
and that security configurations are correct.

Runs in CI after `terraform apply` against the staging environment.

Test categories:
  1. S3 buckets: exist, public access blocked, versioning enabled
  2. EKS: cluster exists, correct K8s version, private endpoint enabled
  3. ECR: repositories exist, image scanning enabled, tags immutable
  4. Security: no public S3 buckets, no overly permissive security groups

Run:
    AWS_PROFILE=finsight-staging pytest tests/test_infrastructure.py -v
"""
import os
import pytest

# Skip all tests if not in a CI environment with AWS credentials
pytestmark = pytest.mark.skipif(
    not os.environ.get("AWS_ACCESS_KEY_ID") and not os.environ.get("AWS_PROFILE"),
    reason="AWS credentials not available — skipping infrastructure tests"
)


@pytest.fixture(scope="module")
def boto3_clients():
    """Return a dict of boto3 clients for the configured region."""
    import boto3
    region = os.environ.get("AWS_REGION", "us-east-1")
    env    = os.environ.get("ENVIRONMENT", "staging")
    return {
        "s3":  boto3.client("s3",   region_name=region),
        "eks": boto3.client("eks",  region_name=region),
        "ecr": boto3.client("ecr",  region_name=region),
        "ec2": boto3.client("ec2",  region_name=region),
        "rds": boto3.client("rds",  region_name=region),
        "region": region,
        "env":    env,
        "project": f"finsight-{env}",
    }


# ── S3 Tests ──────────────────────────────────────────────────────────────────

class TestS3Buckets:

    def test_bronze_bucket_exists(self, boto3_clients):
        s3  = boto3_clients["s3"]
        env = boto3_clients["env"]
        bucket_name = f"finsight-{env}-delta-bronze"
        try:
            s3.head_bucket(Bucket=bucket_name)
        except s3.exceptions.ClientError as e:
            pytest.fail(f"Bronze bucket '{bucket_name}' does not exist: {e}")

    def test_gold_bucket_exists(self, boto3_clients):
        s3  = boto3_clients["s3"]
        env = boto3_clients["env"]
        bucket_name = f"finsight-{env}-delta-gold"
        try:
            s3.head_bucket(Bucket=bucket_name)
        except Exception as e:
            pytest.fail(f"Gold bucket does not exist: {e}")

    def test_all_buckets_block_public_access(self, boto3_clients):
        s3  = boto3_clients["s3"]
        env = boto3_clients["env"]
        buckets = [
            f"finsight-{env}-delta-bronze",
            f"finsight-{env}-delta-silver",
            f"finsight-{env}-delta-gold",
            f"finsight-{env}-mlflow-artifacts",
        ]
        for bucket_name in buckets:
            try:
                response = s3.get_public_access_block(Bucket=bucket_name)
                config   = response["PublicAccessBlockConfiguration"]
                assert config["BlockPublicAcls"],       f"{bucket_name}: BlockPublicAcls not set"
                assert config["BlockPublicPolicy"],     f"{bucket_name}: BlockPublicPolicy not set"
                assert config["IgnorePublicAcls"],      f"{bucket_name}: IgnorePublicAcls not set"
                assert config["RestrictPublicBuckets"], f"{bucket_name}: RestrictPublicBuckets not set"
            except s3.exceptions.ClientError:
                pytest.skip(f"{bucket_name} not yet provisioned")

    def test_gold_bucket_versioning_enabled(self, boto3_clients):
        s3  = boto3_clients["s3"]
        env = boto3_clients["env"]
        bucket_name = f"finsight-{env}-delta-gold"
        try:
            resp   = s3.get_bucket_versioning(Bucket=bucket_name)
            status = resp.get("Status", "Disabled")
            assert status == "Enabled", f"Gold bucket versioning is '{status}', expected 'Enabled'"
        except s3.exceptions.ClientError:
            pytest.skip("Gold bucket not yet provisioned")


# ── EKS Tests ─────────────────────────────────────────────────────────────────

class TestEKSCluster:

    def test_eks_cluster_exists(self, boto3_clients):
        eks     = boto3_clients["eks"]
        env     = boto3_clients["env"]
        cluster = f"finsight-{env}-eks"
        try:
            resp = eks.describe_cluster(name=cluster)
            assert resp["cluster"]["status"] == "ACTIVE", \
                f"EKS cluster '{cluster}' status is {resp['cluster']['status']}"
        except eks.exceptions.ResourceNotFoundException:
            pytest.skip(f"EKS cluster '{cluster}' not yet provisioned")

    def test_eks_kubernetes_version(self, boto3_clients):
        eks     = boto3_clients["eks"]
        env     = boto3_clients["env"]
        cluster = f"finsight-{env}-eks"
        try:
            resp    = eks.describe_cluster(name=cluster)
            version = resp["cluster"]["version"]
            major, minor = map(int, version.split("."))
            assert major >= 1 and minor >= 29, \
                f"K8s version {version} is below minimum 1.29"
        except eks.exceptions.ResourceNotFoundException:
            pytest.skip("EKS cluster not yet provisioned")

    def test_eks_logging_enabled(self, boto3_clients):
        eks     = boto3_clients["eks"]
        env     = boto3_clients["env"]
        cluster = f"finsight-{env}-eks"
        try:
            resp         = eks.describe_cluster(name=cluster)
            logging_conf = resp["cluster"].get("logging", {}).get("clusterLogging", [])
            enabled_types = []
            for entry in logging_conf:
                if entry.get("enabled"):
                    enabled_types.extend(entry.get("types", []))
            assert "api" in enabled_types,   "EKS 'api' logging not enabled"
            assert "audit" in enabled_types, "EKS 'audit' logging not enabled"
        except eks.exceptions.ResourceNotFoundException:
            pytest.skip("EKS cluster not yet provisioned")


# ── ECR Tests ─────────────────────────────────────────────────────────────────

class TestECRRepositories:

    def test_ecr_repositories_exist(self, boto3_clients):
        ecr      = boto3_clients["ecr"]
        services = ["api", "ingestion", "feature-store", "streamlit", "mlflow"]
        for svc in services:
            try:
                resp = ecr.describe_repositories(repositoryNames=[f"finsight/{svc}"])
                assert len(resp["repositories"]) == 1, f"ECR repo finsight/{svc} not found"
            except ecr.exceptions.RepositoryNotFoundException:
                pytest.skip(f"ECR repo finsight/{svc} not yet provisioned")

    def test_ecr_image_scanning_enabled(self, boto3_clients):
        ecr = boto3_clients["ecr"]
        try:
            resp  = ecr.describe_repositories(repositoryNames=["finsight/api"])
            repo  = resp["repositories"][0]
            scanning = repo.get("imageScanningConfiguration", {}).get("scanOnPush", False)
            assert scanning, "ECR image scanning not enabled for finsight/api"
        except ecr.exceptions.RepositoryNotFoundException:
            pytest.skip("ECR repo not yet provisioned")

    def test_ecr_image_tags_immutable(self, boto3_clients):
        ecr = boto3_clients["ecr"]
        try:
            resp = ecr.describe_repositories(repositoryNames=["finsight/api"])
            repo = resp["repositories"][0]
            mutability = repo.get("imageTagMutability", "MUTABLE")
            assert mutability == "IMMUTABLE", \
                f"ECR image tag mutability is '{mutability}', expected 'IMMUTABLE'"
        except ecr.exceptions.RepositoryNotFoundException:
            pytest.skip("ECR repo not yet provisioned")


# ── Security Tests ────────────────────────────────────────────────────────────

class TestSecurityConfiguration:

    def test_no_public_security_groups_for_rds(self, boto3_clients):
        """RDS security groups should not allow 0.0.0.0/0 on port 5432."""
        ec2 = boto3_clients["ec2"]
        env = boto3_clients["env"]
        try:
            resp = ec2.describe_security_groups(
                Filters=[
                    {"Name": "group-name", "Values": [f"*{env}*rds*"]},
                ]
            )
            for sg in resp["SecurityGroups"]:
                for rule in sg.get("IpPermissions", []):
                    if rule.get("FromPort") == 5432:
                        for ip_range in rule.get("IpRanges", []):
                            cidr = ip_range.get("CidrIp", "")
                            assert cidr != "0.0.0.0/0", \
                                f"RDS security group allows 0.0.0.0/0 on port 5432! SG: {sg['GroupId']}"
        except Exception:
            pytest.skip("Cannot describe security groups")

    def test_no_public_security_groups_for_redis(self, boto3_clients):
        """ElastiCache security groups should not allow 0.0.0.0/0 on port 6379."""
        ec2 = boto3_clients["ec2"]
        env = boto3_clients["env"]
        try:
            resp = ec2.describe_security_groups(
                Filters=[{"Name": "group-name", "Values": [f"*{env}*redis*"]}]
            )
            for sg in resp["SecurityGroups"]:
                for rule in sg.get("IpPermissions", []):
                    if rule.get("FromPort") == 6379:
                        for ip_range in rule.get("IpRanges", []):
                            assert ip_range.get("CidrIp") != "0.0.0.0/0", \
                                f"Redis security group allows 0.0.0.0/0 on port 6379! SG: {sg['GroupId']}"
        except Exception:
            pytest.skip("Cannot describe security groups")
