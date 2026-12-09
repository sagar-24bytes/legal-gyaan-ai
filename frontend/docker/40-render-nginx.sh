#!/bin/sh
set -eu

NGINX_BACKEND_URL=${BACKEND_BASE_URL:-http://host.docker.internal:8000}
NGINX_BACKEND_URL=${NGINX_BACKEND_URL%/}
if ! printf '%s\n' "$NGINX_BACKEND_URL" | LC_ALL=C awk '
    !/^https?:\/\/([A-Za-z0-9.-]+|\[[0-9A-Fa-f:]+\])(:[0-9]{1,5})?$/ { exit 1 }
    END { if (NR != 1) exit 1 }
'; then
    printf '%s\n' 'BACKEND_BASE_URL must be an HTTP(S) origin without credentials or a path.' >&2
    exit 1
fi

# Escape Nginx syntax without sending the token to process arguments or logs.
if ! NGINX_BACKEND_TOKEN=$(LC_ALL=C awk 'BEGIN {
    token = ENVIRON["BACKEND_ACCESS_TOKEN"]
    if (token !~ /^[!-~]([ -~]*[!-~])?$/) exit 1
    for (i = 1; i <= length(token); i++) {
        character = substr(token, i, 1)
        if (character == "$") printf "%s", "${literal_dollar}"
        else {
            if (character == "\"" || character == "\\") printf "%s", "\\"
            printf "%s", character
        }
    }
}'); then
    printf '%s\n' 'BACKEND_ACCESS_TOKEN must contain printable ASCII with no leading or trailing whitespace.' >&2
    exit 1
fi

export NGINX_BACKEND_URL NGINX_BACKEND_TOKEN
umask 077
envsubst '${NGINX_BACKEND_URL} ${NGINX_BACKEND_TOKEN}' \
    < /etc/nginx/legal-gyaan.conf.template > /etc/nginx/conf.d/default.conf
