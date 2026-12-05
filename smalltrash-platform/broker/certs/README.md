# TLS for the MQTT broker (port 8883)

The broker always opens the plain listener **1883**. In `docker-compose.yml` it is published on
`127.0.0.1` only, so only processes on the server itself can use it (dev setup, containers).
A real drone connects over a network you don't control (4G/LTE), so it must use **TLS on 8883**.

When `ca.crt`, `server.crt` and `server.key` are in this folder, `broker/entrypoint.sh` adds a TLS
listener on 8883 at start-up. When they are missing, nothing changes.

## 1. Generate a dev CA and a server certificate

Run this once from this folder. It needs `openssl`, which ships with Git Bash on Windows.
Replace `SERVER_HOST` with the DNS name or IP the drone will connect to.

```bash
SERVER_HOST=192.168.1.50
openssl req -x509 -newkey rsa:4096 -days 3650 -nodes -keyout ca.key -out ca.crt -subj "/CN=SmallTrash dev CA"
openssl req -newkey rsa:2048 -nodes -keyout server.key -out server.csr -subj "/CN=$SERVER_HOST"
printf "subjectAltName=IP:$SERVER_HOST,DNS:localhost,DNS:broker\n" > san.ext
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial -days 825 -out server.crt -extfile san.ext
rm server.csr san.ext
```

Use `DNS:<name>` instead of `IP:<addr>` if the server has a DNS name.

## 2. Restart the broker

```bash
docker compose up -d --force-recreate broker
docker compose logs broker | grep TLS     # -> "TLS listener enabled on 8883"
```

## 3. Point the drone agent at 8883

```bash
MQTT_HOST=192.168.1.50 MQTT_PORT=8883 MQTT_TLS=true MQTT_CA_CERT=/path/to/ca.crt python -m agent
```

Copy only `ca.crt` to the Jetson. Never commit `*.key`: `.gitignore` excludes this folder's keys and certs.

For production, use certificates from your PKI or Let's Encrypt. You can also require client
certificates per drone: set `require_certificate true` and `use_identity_as_username true`,
then give each drone its own certificate with `CN=drone-01`.
