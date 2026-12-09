"""Reproducible offline support-ticket & incident-triage benchmark dataset (360 docs, 60 eval queries)."""

from __future__ import annotations

import random
from typing import Literal

from pydantic import BaseModel, Field

QueryType = Literal["routing", "synthesis"]

CATEGORIES: tuple[str, ...] = (
    "billing_payments",
    "auth_security",
    "database_storage",
    "network_edge",
    "ci_deployments",
    "api_performance",
)


class CorpusDocument(BaseModel):
    """Labeled support-ticket / incident runbook document."""

    doc_id: str
    category: str
    subtopic: str
    service: str
    severity: str
    title: str
    content: str
    resolution: str
    tags: list[str] = Field(default_factory=list)


class EvalQuery(BaseModel):
    """Labeled evaluation query with ground-truth category, evidence IDs, and reference answer."""

    query_id: str
    query: str
    query_type: QueryType
    expected_category: str
    expected_doc_ids: list[str]
    reference_answer: str


class BenchmarkDataset(BaseModel):
    """Full deterministic benchmark corpus and evaluation split."""

    seed: int
    categories: list[str]
    documents: list[CorpusDocument]
    eval_queries: list[EvalQuery]


# 6 categories x 10 subtopics = 60 distinct incident patterns.
# Generating 6 corpus variants per pattern yields 360 labeled documents + 60 unseen eval queries.
_TOPIC_SPECS: dict[str, list[tuple[str, str, str, str, str, str]]] = {
    "billing_payments": [
        (
            "stripe_webhook_retry",
            "billing-webhooks",
            "Stripe invoice.payment_failed webhook retries exhausted",
            "Stripe webhook deliveries returned HTTP 500 due to expired signing secret rotation on billing-webhooks.",
            "Rotate STRIPE_WEBHOOK_SECRET in Vault, replay failed events from the Stripe dashboard, and verify idempotency keys.",
            "Customers are reporting paid invoices still marked unpaid after Stripe webhook signing errors.",
        ),
        (
            "duplicate_charge_idempotency",
            "checkout-api",
            "Duplicate credit card charge during checkout retry",
            "Double billing occurred when mobile clients retried checkout requests without a stable idempotency header.",
            "Issue an immediate partial refund for the duplicate payment intent and enforce Idempotency-Key TTL of 24 hours.",
            "A customer was charged twice on checkout when their connection dropped; how should we remediate?",
        ),
        (
            "vat_tax_calculation",
            "tax-engine",
            "EU VAT reverse-charge omitted on enterprise invoice",
            "Invoices for EU business accounts included VAT because the VIES VAT validation service timed out.",
            "Revalidate the customer VAT ID, issue a credit note for the tax delta, and regenerate the PDF invoice.",
            "Enterprise EU account received an invoice with VAT applied despite submitting a valid VAT ID.",
        ),
        (
            "proration_upgrade_mismatch",
            "subscription-core",
            "Mid-cycle seat upgrade proration calculated incorrectly",
            "Seat upgrade mid-cycle billed a full month because the billing anchor timestamp used local timezone instead of UTC.",
            "Recalculate prorated line items in UTC, apply an account balance credit, and pin subscription anchors to UTC.",
            "Why did adding five seats mid-month charge the full monthly rate instead of a prorated invoice?",
        ),
        (
            "ach_settlement_delay",
            "payout-ledger",
            "ACH bank transfer stuck in pending settlement",
            "ACH direct debit invoices remained pending for 5 business days awaiting NACHA clearing confirmation.",
            "Keep the subscription in grace status during ACH clearing and notify accounting once settlement settles.",
            "Bank transfer payment has been stuck in pending for four days and the workspace shows past due.",
        ),
        (
            "coupon_promo_stacking",
            "promo-service",
            "Annual discount coupon failed to apply at renewal",
            "Promotional discount code did not carry over to annual renewal because coupon duration was set to once.",
            "Attach a repeating coupon override on the subscription schedule and refund the overcharged renewal amount.",
            "Our annual renewal invoice ignored the 20 percent promotional discount coupon we redeemed.",
        ),
        (
            "chargeback_dispute_evidence",
            "fraud-billing",
            "Cardholder chargeback dispute opened on enterprise plan",
            "An unrecognized charge dispute was opened via Visa even though audit logs show active workspace logins.",
            "Compile invoice receipts, IP login logs, and signed terms of service to submit chargeback evidence before deadline.",
            "We received a Visa chargeback dispute notification for an active enterprise subscription.",
        ),
        (
            "usage_metering_overage",
            "metering-pipeline",
            "Metered API overage billing spike from duplicate events",
            "Hourly usage aggregation double-counted Kafka billing events after consumer group rebalance.",
            "Deduplicate usage records by event_id, recompute monthly overage totals, and issue an invoice credit.",
            "Usage overage charges doubled overnight after a billing pipeline consumer rebalance.",
        ),
        (
            "refund_card_expired",
            "refund-worker",
            "Refund failed because original credit card expired",
            "Automated refund API call rejected with card_expired when refunding a cancelled annual contract.",
            "Verify issuer routing for expired card refunds or issue an alternative wire transfer credit memo.",
            "How do we process a refund for a cancelled annual plan when the original card is expired?",
        ),
        (
            "dunning_email_suspension",
            "dunning-scheduler",
            "Workspace suspended prematurely during dunning grace window",
            "Accounts entered read-only lock after 2 failed card attempts instead of the configured 14-day dunning window.",
            "Restore workspace active state, reset dunning retry schedule to 14 days, and send payment update link.",
            "Account was locked after only two declined payment retries instead of the two-week dunning period.",
        ),
    ],
    "auth_security": [
        (
            "saml_sso_assertion",
            "sso-gateway",
            "Okta SAML SSO login fails with invalid assertion signature",
            "Enterprise SSO logins rejected with SAML_INVALID_SIGNATURE after Okta rotated its X.509 signing certificate.",
            "Import the new IdP X.509 certificate metadata into sso-gateway and verify clock skew stays under 60 seconds.",
            "Users cannot sign in through Okta SAML SSO because the assertion signature validation fails.",
        ),
        (
            "oauth_refresh_revoked",
            "oauth-server",
            "OAuth2 refresh token rotation triggers invalid_grant error",
            "Concurrent mobile requests reused an already rotated refresh token, tripping reuse detection and revoking the session.",
            "Serialize refresh token calls behind a client mutex and prompt the user to re-authenticate cleanly.",
            "API clients keep getting OAuth2 invalid_grant errors whenever two background requests refresh simultaneously.",
        ),
        (
            "mfa_totp_lockout",
            "identity-core",
            "Admin locked out after TOTP MFA authenticator device reset",
            "Organization owner lost hardware authenticator and exhausted all single-use MFA recovery codes.",
            "Verify identity via secondary support verification workflow, reset TOTP seed, and enforce new recovery codes.",
            "An org admin replaced their phone and is locked out of MFA TOTP login with no recovery codes.",
        ),
        (
            "rbac_role_escalation",
            "rbac-policy",
            "Read-only viewer receives 403 on permitted audit export",
            "RBAC permission cache served stale role bindings after custom role policy update in identity-core.",
            "Invalidate the Redis RBAC role cache for the tenant and verify policy evaluation includes audit:export.",
            "Users assigned to the custom auditor role still get 403 Forbidden when exporting compliance logs.",
        ),
        (
            "jwt_jwks_kid_miss",
            "api-auth",
            "JWT bearer validation fails with unknown kid header",
            "Edge authorizer failed to verify newly signed JWT tokens because JWKS key cache refresh was pinned for 24 hours.",
            "Trigger immediate JWKS endpoint refresh on unknown kid cache miss with exponential backoff.",
            "Service-to-service JWT tokens fail verification right after signing key rotation due to unknown kid.",
        ),
        (
            "api_key_leak_revocation",
            "secret-scanner",
            "Production API key exposed in public GitHub repository",
            "Automated secret scanning detected a live production API token committed to a public repo.",
            "Immediately revoke the exposed API key, audit access logs for anomalous requests, and issue a scoped replacement.",
            "Secret scanning alerted that a production API key was pushed to a public GitHub commit.",
        ),
        (
            "scim_deprovision_sync",
            "scim-bridge",
            "SCIM user deprovisioning failed to revoke active sessions",
            "Deactivating an employee in Azure AD disabled login via SCIM but left active session cookies valid.",
            "Hook SCIM PATCH active=false directly into session store revocation to terminate active tokens immediately.",
            "Terminated employees deactivated via Azure AD SCIM still have active dashboard sessions.",
        ),
        (
            "cors_preflight_credentials",
            "edge-auth",
            "Browser blocks authenticated SPA requests on CORS preflight",
            "Access-Control-Allow-Origin returned wildcard '*' alongside Access-Control-Allow-Credentials true.",
            "Echo the validated allowlisted origin header instead of wildcard when credentials mode is enabled.",
            "Frontend login requests fail in Chrome with CORS credentials wildcard policy errors.",
        ),
        (
            "password_reset_token_expiry",
            "auth-mailer",
            "Password reset link expires immediately due to email link scanner",
            "Corporate email security scanners pre-fetched the GET reset link and consumed the single-use token.",
            "Require an explicit POST form confirmation before consuming password reset tokens.",
            "Enterprise users say password reset links are already expired before they even click them.",
        ),
        (
            "mtls_client_cert_revoked",
            "zero-trust-proxy",
            "mTLS internal service handshake rejected with revoked certificate",
            "Internal worker pods presented an expired SPIFFE client certificate after cert-manager failed to renew.",
            "Restart cert-manager issuer reconciliation, verify CRL distribution, and reload mTLS trust bundles.",
            "Internal microservice calls are failing mTLS handshakes with expired client certificate errors.",
        ),
    ],
    "database_storage": [
        (
            "pg_connection_pool_exhausted",
            "postgres-primary",
            "PostgreSQL connection pool exhausted with too many clients",
            "Application pods opened direct PostgreSQL sessions without PgBouncer transaction pooling, hitting max_connections.",
            "Route application traffic through PgBouncer in transaction pooling mode and terminate idle-in-transaction sessions.",
            "Production API is throwing PostgreSQL FATAL too many clients already errors under load.",
        ),
        (
            "replica_replication_lag",
            "postgres-replica",
            "Read replica WAL replication lag exceeds 45 seconds",
            "Bulk backfill migration generated heavy WAL volume that saturated read replica disk IOPS.",
            "Throttle backfill batch size, monitor pg_stat_replication lag, and temporarily route stale-sensitive reads to primary.",
            "Users see stale dashboard data because PostgreSQL read replica WAL lag spiked above 45 seconds.",
        ),
        (
            "postgres_deadlock_retry",
            "orders-db",
            "Concurrent inventory updates trigger PostgreSQL deadlock detected",
            "Two transactions acquired row locks on orders and inventory tables in opposite primary key order.",
            "Enforce deterministic ascending primary key lock ordering and add bounded retry on SQLSTATE 40P01.",
            "High-concurrency checkout workers are aborting with PostgreSQL deadlock detected errors.",
        ),
        (
            "s3_bucket_kms_denied",
            "artifact-storage",
            "S3 PutObject returns AccessDenied with KMS encryption key",
            "Worker IAM role had s3:PutObject permission but lacked kms:GenerateDataKey on the bucket CMK.",
            "Grant kms:GenerateDataKey and kms:Decrypt to the worker IAM role in the KMS key policy.",
            "File uploads to our encrypted S3 bucket fail with AccessDenied even though S3 PutObject is allowed.",
        ),
        (
            "index_bloat_seq_scan",
            "analytics-db",
            "PostgreSQL query planner switched to sequential scan due to index bloat",
            "High churn table accumulated dead tuples and bloated B-tree indexes because autovacuum scale factor was too high.",
            "Run REINDEX CONCURRENTLY, lower autovacuum_vacuum_scale_factor to 0.05, and refresh ANALYZE statistics.",
            "A previously fast indexed SQL query suddenly degraded into a full sequential table scan.",
        ),
        (
            "sqlite_database_locked",
            "edge-cache-db",
            "SQLite OperationalError database is locked under concurrent writers",
            "Local SQLite metadata store used rollback journal mode with default busy timeout causing write contention.",
            "Enable PRAGMA journal_mode=WAL, set busy_timeout=15000, and serialize write transactions.",
            "Edge agent processes keep throwing SQLite OperationalError database is locked during parallel writes.",
        ),
        (
            "disk_wal_archive_full",
            "postgres-primary",
            "Primary database pg_wal volume reached 95 percent capacity",
            "Failed WAL archive command prevented PostgreSQL from recycling completed WAL segments.",
            "Fix S3 archive destination credentials, verify archive_command exit code 0, and confirm pg_wal drains.",
            "PostgreSQL primary disk usage is climbing rapidly because pg_wal segments are not archiving.",
        ),
        (
            "backup_pitr_restore",
            "backup-orchestrator",
            "Point-in-time recovery drill failed missing base backup manifest",
            "Automated PITR restore script pointed to an expired snapshot retention prefix in object storage.",
            "Update restore automation to query latest verified base backup manifest and re-run PITR validation.",
            "Our monthly PostgreSQL point-in-time recovery restore drill failed with a missing backup manifest.",
        ),
        (
            "schema_migration_lock_timeout",
            "migrations-runner",
            "ALTER TABLE migration blocked production queries with AccessExclusiveLock",
            "Adding a column with a volatile default acquired a long table lock queuing all incoming reads.",
            "Set lock_timeout='3s', split schema migrations into expand-and-contract phases, and backfill asynchronously.",
            "A database schema migration queued all production traffic due to an AccessExclusiveLock.",
        ),
        (
            "clickhouse_part_merge_backlog",
            "telemetry-store",
            "ClickHouse too many parts error rejecting telemetry inserts",
            "Micro-batching tiny 1-row inserts overwhelmed ClickHouse background part merges.",
            "Buffer telemetry writes into batches of 5,000 rows or enable async_insert before writing to ClickHouse.",
            "Telemetry ingestion is failing with ClickHouse Too many parts errors on insert.",
        ),
    ],
    "network_edge": [
        (
            "tls_cert_acme_expired",
            "ingress-edge",
            "HTTPS requests fail with ERR_CERT_DATE_INVALID after ACME renewal failure",
            "Let's Encrypt HTTP-01 challenge failed because WAF rules blocked /.well-known/acme-challenge/.",
            "Allowlist /.well-known/acme-challenge/ in WAF rules, trigger cert-manager renewal, and verify TLS chain.",
            "Customers see expired TLS certificate browser warnings because automated ACME renewal failed.",
        ),
        (
            "cdn_stale_cache_purge",
            "cdn-edge",
            "Cloudflare CDN serving stale JavaScript bundles after release",
            "Edge cache honored long max-age header on index.html causing browsers to fetch deleted chunk hashes.",
            "Purge CDN cache for index.html, set Cache-Control no-cache on HTML, and keep immutable caching on hashed assets.",
            "After deploying frontend v2, users still receive old JavaScript assets and 404 chunk errors from CDN.",
        ),
        (
            "alb_502_bad_gateway",
            "edge-alb",
            "Intermittent HTTP 502 Bad Gateway between ALB and Gunicorn",
            "Upstream keepalive timeout was shorter than the load balancer idle timeout causing race-condition connection resets.",
            "Set backend HTTP keepalive timeout higher than ALB idle timeout (e.g. 65s vs 60s) to eliminate 502 resets.",
            "Users hit intermittent 502 Bad Gateway errors on the load balancer even though backend pods are healthy.",
        ),
        (
            "dns_cname_propagation",
            "dns-routing",
            "Custom vanity domain NXDOMAIN after CNAME migration",
            "Apex domain attempted a CNAME record conflicting with SOA/NS records at the DNS zone root.",
            "Replace apex CNAME with ALIAS/ANAME flattening record and lower TTL to 300 seconds during cutover.",
            "A customer's custom apex domain returns NXDOMAIN after pointing DNS records to our edge.",
        ),
        (
            "rate_limit_429_burst",
            "api-gateway",
            "Legitimate enterprise webhook burst throttled with HTTP 429",
            "Fixed-window per-IP rate limiter throttled corporate NAT egress sharing a single outbound IPv4 address.",
            "Switch rate limiting key from source IP to authenticated tenant API key with token-bucket burst allowance.",
            "Enterprise customers behind a shared office NAT IP are hitting HTTP 429 Too Many Requests.",
        ),
        (
            "vpc_nat_port_exhaustion",
            "egress-nat",
            "Outbound HTTPS calls failing with SNAT port exhaustion",
            "High-volume webhook workers opened short-lived TCP connections without HTTP connection pooling.",
            "Enable persistent HTTP keep-alive connection pools and attach a secondary elastic IP to the NAT gateway.",
            "Outbound webhook deliveries are timing out with SNAT ephemeral port exhaustion on the NAT gateway.",
        ),
        (
            "websocket_idle_disconnect",
            "realtime-proxy",
            "Live dashboard WebSocket drops every 60 seconds",
            "Reverse proxy proxy_read_timeout terminated idle WebSocket connections lacking periodic ping frames.",
            "Implement 25-second WebSocket heartbeat ping/pong frames and raise proxy_read_timeout to 300s.",
            "Real-time audit stream WebSocket disconnects every 60 seconds behind Nginx reverse proxy.",
        ),
        (
            "http2_header_too_large",
            "ingress-nginx",
            "HTTP 431 Request Header Fields Too Large for SSO users",
            "Accumulated legacy tracking cookies exceeded the default 8KB header buffer on ingress-nginx.",
            "Prune obsolete cookies on login and raise large_client_header_buffers to 4 16k on ingress.",
            "Users with many browser cookies get HTTP 431 Request Header Fields Too Large errors.",
        ),
        (
            "bgp_regional_packet_loss",
            "global-anycast",
            "Elevated TCP retransmits from eu-central edge PoP",
            "Upstream transit provider experienced route flap causing 6 percent packet loss for Frankfurt PoP.",
            "Drain traffic away from the degraded edge PoP via anycast health checks until transit stabilizes.",
            "European users report severe packet loss and TCP timeouts routed through our Frankfurt edge PoP.",
        ),
        (
            "grpc_http1_downgrade",
            "mesh-ingress",
            "gRPC client fails with PROTOCOL_ERROR through load balancer",
            "Target group protocol was configured for HTTP/1.1 instead of HTTP/2 required by gRPC trailers.",
            "Switch load balancer target group protocol version to HTTP2 and verify end-to-end TLS ALPN h2.",
            "External gRPC clients receive PROTOCOL_ERROR when connecting through the cloud load balancer.",
        ),
    ],
    "ci_deployments": [
        (
            "k8s_crashloopbackoff_oom",
            "k8s-workloads",
            "Kubernetes pods stuck in CrashLoopBackOff with OOMKilled exit 137",
            "Container memory limit of 512Mi was exceeded during cold-start model loading, triggering kernel OOM killer.",
            "Increase container memory request/limit to 1Gi, profile startup heap usage, and enable readiness probes.",
            "Newly deployed Kubernetes pods keep restarting in CrashLoopBackOff with exit code 137 OOMKilled.",
        ),
        (
            "docker_imagepullbackoff",
            "container-registry",
            "Deployment stalled with ImagePullBackOff 401 Unauthorized",
            "Cluster imagePullSecret expired after short-lived ECR registry token rotated without refresh.",
            "Configure workload identity / IRSA for registry pulls or refresh the Kubernetes docker-registry secret.",
            "Kubernetes rollout cannot pull the latest container image and reports ImagePullBackOff 401.",
        ),
        (
            "terraform_state_lock",
            "infra-ci",
            "Terraform apply blocked by stale DynamoDB state lock",
            "A cancelled GitHub Actions runner left an orphaned lock record in the remote Terraform state table.",
            "Confirm no active terraform process is running, then run terraform force-unlock with the lock ID.",
            "Infrastructure CI pipeline is stuck because Terraform reports the remote state is locked.",
        ),
        (
            "canary_error_rollback",
            "argo-rollouts",
            "Canary rollout aborted automatically on 5xx error budget breach",
            "10 percent canary slice hit 4.2 percent 500 error rate due to a missing environment variable.",
            "Keep automatic rollback active, add the missing ConfigMap key to Helm values, and re-run canary.",
            "Argo Rollouts aborted our canary release after 5xx error rates spiked on the 10 percent slice.",
        ),
        (
            "github_actions_cache_miss",
            "ci-pipelines",
            "GitHub Actions build time tripled due to pip cache invalidation",
            "Lockfile hash changed dynamically because a build step mutated requirements.txt during CI.",
            "Pin immutable requirements.txt, key actions/setup-python cache on hashFiles, and keep CI read-only.",
            "Our GitHub Actions CI build time jumped from 2 minutes to 7 minutes because pip cache misses every run.",
        ),
        (
            "helm_release_pending_upgrade",
            "helm-deployer",
            "Helm upgrade fails with another operation is in progress",
            "Interrupted CI deployment left the Helm release secret stuck in pending-upgrade status.",
            "Inspect helm history, run helm rollback to the last deployed revision, and re-run helm upgrade --atomic.",
            "Helm deployment pipeline fails saying another upgrade operation is already in progress.",
        ),
        (
            "k8s_pdb_node_drain",
            "cluster-ops",
            "Kubernetes node upgrade drain blocked by PodDisruptionBudget",
            "Single-replica deployment had a PDB requiring minAvailable=1, blocking voluntary eviction during node drain.",
            "Scale deployment to at least 2 replicas or set maxUnavailable=1 so cluster upgrades can drain safely.",
            "Cluster autoscaler cannot drain nodes during Kubernetes upgrade due to PodDisruptionBudget violation.",
        ),
        (
            "blue_green_migration_skew",
            "release-eng",
            "Old blue pods crashed after green deployment dropped DB column",
            "Destructive column drop ran before blue instances finished draining active traffic.",
            "Use backward-compatible two-step migrations: stop reading column in release N, drop column in release N+1.",
            "Rolling out a schema change broke old pods still serving traffic during blue-green cutover.",
        ),
        (
            "python_wheel_abi_mismatch",
            "build-system",
            "Docker build fails compiling native C extension wheel on Alpine",
            "musl libc on Alpine Linux lacked manylinux prebuilt wheels for scientific packages.",
            "Switch base image to python:3.12-slim (glibc) so prebuilt manylinux wheels install cleanly in seconds.",
            "Docker image builds fail compiling native Python wheels when using python:3.12-alpine.",
        ),
        (
            "secret_env_drift_staging",
            "config-sync",
            "Staging deployment booted with stale feature flags",
            "ConfigMap update did not restart pods because deployment pod template lacked a checksum annotation.",
            "Add sha256sum checksum/config annotation to the pod spec so ConfigMap changes trigger rolling restarts.",
            "Updating a Kubernetes ConfigMap did not take effect until we manually deleted the pods.",
        ),
    ],
    "api_performance": [
        (
            "graphql_n_plus_one",
            "graphql-federation",
            "GraphQL list query p99 latency spiked to 4.5s from N+1 queries",
            "Nested author resolver executed one SQL query per item instead of batching by foreign key.",
            "Introduce a request-scoped DataLoader to batch child lookups into a single IN (...) query.",
            "GraphQL endpoint p99 latency jumped to 4 seconds because nested resolvers trigger N+1 database calls.",
        ),
        (
            "redis_cache_stampede",
            "cache-layer",
            "Redis hot-key expiration caused thundering herd database spike",
            "Thousands of concurrent requests missed the same expired pricing key and hammered PostgreSQL simultaneously.",
            "Implement singleflight request coalescing, jittered TTLs, and probabilistic early cache refresh.",
            "Every 10 minutes when our Redis pricing key expires, API latency spikes from a cache stampede.",
        ),
        (
            "celery_queue_backpressure",
            "async-workers",
            "Background task queue latency exceeded 20 minutes under burst",
            "Slow report-export tasks shared the same default worker queue as urgent real-time notifications.",
            "Isolate slow batch jobs into a dedicated low-priority queue and autoscale worker concurrency on queue depth.",
            "Real-time alert emails are delayed by 20 minutes whenever large CSV exports run in the worker queue.",
        ),
        (
            "grpc_deadline_exceeded",
            "scoring-service",
            "Downstream gRPC scoring calls failing with DEADLINE_EXCEEDED",
            "Synchronous blocking I/O inside an async Python event loop stalled concurrent gRPC handlers.",
            "Offload CPU/blocking calls to a bounded ThreadPoolExecutor and propagate realistic per-hop gRPC deadlines.",
            "Scoring microservice is returning gRPC DEADLINE_EXCEEDED errors under moderate concurrency.",
        ),
        (
            "json_payload_serialization_cpu",
            "search-api",
            "High API CPU utilization serializing 15MB unfiltered JSON responses",
            "List endpoint returned unbounded records with full raw blobs without pagination or gzip compression.",
            "Enforce cursor pagination (max 100 items), project only required fields, and enable brotli/gzip compression.",
            "Search API CPU pegged at 95 percent while serializing huge multi-megabyte JSON responses.",
        ),
        (
            "llm_ttft_latency_budget",
            "ai-gateway",
            "LLM inference p95 latency exceeded 3.2s SLA for ticket routing",
            "Routing simple support tickets through a hosted LLM incurred high TTFT and token generation overhead.",
            "Replace LLM classification with a local TF-IDF + LightGBM model for sub-millisecond routing and reserve RAG for synthesis.",
            "Ticket routing API is missing its 200ms latency SLA because every classification calls a hosted LLM.",
        ),
        (
            "python_gil_cpu_contention",
            "pdf-worker",
            "FastAPI event loop blocked during synchronous PDF parsing",
            "CPU-bound PDF extraction ran inside an async def route, starving health checks and concurrent requests.",
            "Move CPU-heavy extraction to a separate ProcessPoolExecutor worker pool or background job queue.",
            "FastAPI health checks time out whenever a user uploads a large PDF for parsing.",
        ),
        (
            "elastic_shard_oversharding",
            "search-cluster",
            "Full-text search p95 degraded from 90ms to 1.8s after index growth",
            "Daily indices created 1,200 tiny shards consuming excessive JVM heap and scatter-gather overhead.",
            "Consolidate indices with ILM rollover at 30GB per shard and force-merge read-only segments.",
            "Full-text search latency degraded severely because our cluster accumulated over a thousand tiny shards.",
        ),
        (
            "connection_leak_httpx",
            "outbound-proxy",
            "Service latency climbs over 6 hours due to unclosed HTTP clients",
            "Code instantiated a new httpx.AsyncClient per request instead of sharing a pooled client across lifespan.",
            "Create a single shared httpx.AsyncClient in FastAPI lifespan with explicit connection pool limits.",
            "API memory and latency grow steadily over hours because each request creates a new HTTP client.",
        ),
        (
            "cold_start_embedding_load",
            "retrieval-api",
            "First request after scale-out takes 14 seconds loading embeddings",
            "Large neural embedding weights were loaded lazily on the first HTTP request instead of at container startup.",
            "Pre-warm model weights during startup lifespan and block Kubernetes readinessProbe until warm.",
            "Newly scaled API pods cause 14-second latency spikes on their first few requests.",
        ),
    ],
}

_ENVIRONMENTS = ("prod-us-east", "prod-eu-west", "prod-ap-south", "staging-core", "enterprise-dedicated", "edge-global")
_SEVERITIES = ("SEV-1", "SEV-2", "SEV-2", "SEV-3", "SEV-3", "SEV-2")
_CONTEXT_PREFIXES = (
    "Incident postmortem:",
    "Production runbook:",
    "Escalated support ticket:",
    "SRE triage report:",
    "Engineering RCA note:",
    "On-call resolution log:",
)


def build_benchmark_dataset(seed: int = 42) -> BenchmarkDataset:
    """Build a 100% deterministic offline corpus (360 docs) and eval split (60 queries)."""
    rng = random.Random(seed)
    documents: list[CorpusDocument] = []
    eval_queries: list[EvalQuery] = []

    doc_counter = 1
    query_counter = 1

    for category in CATEGORIES:
        specs = _TOPIC_SPECS[category]
        for topic_idx, (subtopic, service, title, root_cause, resolution, eval_prompt) in enumerate(specs):
            subtopic_doc_ids: list[str] = []
            for variant_idx in range(6):
                doc_id = f"DOC-{doc_counter:03d}"
                doc_counter += 1
                env = _ENVIRONMENTS[(variant_idx + topic_idx) % len(_ENVIRONMENTS)]
                severity = _SEVERITIES[(variant_idx + topic_idx) % len(_SEVERITIES)]
                prefix = _CONTEXT_PREFIXES[variant_idx]
                ticket_ref = f"INC-{1000 + rng.randint(100, 8999)}"

                content = (
                    f"{prefix} [{ticket_ref}] Service '{service}' in {env} ({severity}) — {title}. "
                    f"Root cause: {root_cause} "
                    f"Verified remediation: {resolution}"
                )
                documents.append(
                    CorpusDocument(
                        doc_id=doc_id,
                        category=category,
                        subtopic=subtopic,
                        service=service,
                        severity=severity,
                        title=f"{title} ({env})",
                        content=content,
                        resolution=resolution,
                        tags=[category, subtopic, service, env, severity.lower()],
                    )
                )
                subtopic_doc_ids.append(doc_id)

            query_id = f"Q-{query_counter:03d}"
            query_type: QueryType = "routing" if topic_idx < 6 else "synthesis"
            query_counter += 1
            eval_queries.append(
                EvalQuery(
                    query_id=query_id,
                    query=eval_prompt,
                    query_type=query_type,
                    expected_category=category,
                    expected_doc_ids=subtopic_doc_ids,
                    reference_answer=f"{root_cause} Recommended fix: {resolution}",
                )
            )

    return BenchmarkDataset(
        seed=seed,
        categories=list(CATEGORIES),
        documents=documents,
        eval_queries=eval_queries,
    )
