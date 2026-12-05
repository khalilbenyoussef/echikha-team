#!/bin/sh
# Builds the Mosquitto password file from environment variables, then starts the broker.
#   MQTT_BACKEND_USER / MQTT_BACKEND_PASSWORD   cloud backend account
#   MQTT_DRONES="drone-01:pass1,drone-02:pass2"  one account per drone (username = drone id)
set -eu

AUTH=/mosquitto/auth
CONFD=/mosquitto/conf.d
mkdir -p "$AUTH" "$CONFD" /mosquitto/data

: "${MQTT_BACKEND_USER:=backend}"
: "${MQTT_BACKEND_PASSWORD:?MQTT_BACKEND_PASSWORD is required}"
: "${MQTT_DRONES:?MQTT_DRONES is required (drone-01:password,...)}"

rm -f "$AUTH/passwd"
mosquitto_passwd -c -b "$AUTH/passwd" "$MQTT_BACKEND_USER" "$MQTT_BACKEND_PASSWORD"
OLDIFS=$IFS; IFS=','
for pair in $MQTT_DRONES; do
  user=${pair%%:*}; pass=${pair#*:}
  [ -n "$user" ] && [ "$user" != "$pair" ] || { echo "bad MQTT_DRONES entry: $pair" >&2; exit 1; }
  mosquitto_passwd -b "$AUTH/passwd" "$user" "$pass"
  echo "registered drone account: $user"
done
IFS=$OLDIFS

cp /mosquitto/config/acl "$AUTH/acl"

# Dynamic security (fleet drones): created empty the first time, then kept up to date by the plugin itself.
# No admin inside the plugin: only the backend (password file + ACL file) may use the $CONTROL topic.
DYNSEC=/mosquitto/data/dynamic-security.json
if [ ! -f "$DYNSEC" ]; then
  printf '%s\n' '{"defaultACLAccess":{"publishClientSend":false,"publishClientReceive":true,"subscribe":false,"unsubscribe":true},"clients":[],"groups":[],"roles":[]}' > "$DYNSEC"
  echo "dynamic security initialised (no fleet drone yet)"
fi

# TLS on 8883 only if certificates were provided (broker/certs mounted on /mosquitto/certs)
if [ -f /mosquitto/certs/server.crt ] && [ -f /mosquitto/certs/server.key ] && [ -f /mosquitto/certs/ca.crt ]; then
  cat > "$CONFD/tls.conf" <<EOF
listener 8883 0.0.0.0
protocol mqtt
cafile /mosquitto/certs/ca.crt
certfile /mosquitto/certs/server.crt
keyfile /mosquitto/certs/server.key
tls_version tlsv1.2
require_certificate false
EOF
  echo "TLS listener enabled on 8883"
else
  : > "$CONFD/tls.conf"
  echo "TLS disabled (no certificates in broker/certs), plain listener 1883 only"
fi

chown -R mosquitto:mosquitto "$AUTH" /mosquitto/data
chmod 0700 "$AUTH/passwd" "$AUTH/acl" "$DYNSEC"

exec mosquitto -c /mosquitto/config/mosquitto.conf
