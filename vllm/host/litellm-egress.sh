#!/bin/bash
# /usr/local/sbin/litellm-egress.sh
# Egress allowlist for the LiteLLM proxy container (incident 2026-12-28).
# The proxy may only reach its own docker network (postgres, redis, local vLLM)
# and the DGX Spark model servers. Everything else is logged and dropped.
# Idempotent: safe to re-run. Applied at boot by litellm-egress.service.
set -euo pipefail

LITELLM_V4=172.18.0.5
LITELLM_V6=fd01::5
NET_V4=172.18.0.0/16
NET_V6=fd01::/80
SPARKS_V4=23.134.235.224/29
SPARK_PORTS=8000,8001
# LoomAI hub (Langfuse/Langsmith tracing): beta-2 and alpha-2.fabric-testbed.net, HTTPS only.
LOOMAI_V4="152.54.15.19 152.54.15.13"
# Known-bad hosts from the incident (C2 and callback probe host); blocked for the whole host.
BAD_V4="178.17.240.162 153.75.95.6"

apply() { # $1 = iptables|ip6tables, $2 = container addr, $3 = network
  local T=$1 SRC=$2 NET=$3
  $T -N LITELLM-EGRESS 2>/dev/null || $T -F LITELLM-EGRESS
  $T -A LITELLM-EGRESS -m conntrack --ctstate ESTABLISHED,RELATED -j RETURN
  $T -A LITELLM-EGRESS -d "$NET" -j RETURN
  if [ "$T" = iptables ]; then
    $T -A LITELLM-EGRESS -d "$SPARKS_V4" -p tcp -m multiport --dports "$SPARK_PORTS" -j RETURN
    for ip in $LOOMAI_V4; do $T -A LITELLM-EGRESS -d "$ip" -p tcp --dport 443 -j RETURN; done
  fi
  $T -A LITELLM-EGRESS -m limit --limit 6/min --limit-burst 10 -j LOG --log-prefix "LITELLM-EGRESS-DROP "
  $T -A LITELLM-EGRESS -j DROP
  $T -N DOCKER-USER 2>/dev/null || true
  $T -C DOCKER-USER -s "$SRC" -j LITELLM-EGRESS 2>/dev/null || $T -I DOCKER-USER 1 -s "$SRC" -j LITELLM-EGRESS
}

apply iptables  "$LITELLM_V4/32"  "$NET_V4"
apply ip6tables "$LITELLM_V6/128" "$NET_V6"

for ip in $BAD_V4; do
  for ch in DOCKER-USER OUTPUT; do
    iptables -C "$ch" -d "$ip" -j DROP 2>/dev/null || iptables -I "$ch" 1 -d "$ip" -j DROP
  done
done
echo "litellm egress rules applied"
