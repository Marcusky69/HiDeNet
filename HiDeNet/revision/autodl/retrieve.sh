#!/usr/bin/env bash
set -euo pipefail
: "${AUTODL_SSH_TARGET:?set AUTODL_SSH_TARGET=user@host}"
: "${BACKUP_DIR:?set the remote external BACKUP_DIR}"
: "${RUN_ID:?set RUN_ID (for example lol-controlled)}"
: "${LOCAL_DEST:?set LOCAL_DEST on this workstation}"
SSH_PORT=${SSH_PORT:-22}
REMOTE_PATH="${AUTODL_SSH_TARGET}:${BACKUP_DIR%/}/${RUN_ID}/"
TARGET="${LOCAL_DEST%/}/${RUN_ID}"
mkdir -p "$TARGET"
rsync -aP -e "ssh -p $SSH_PORT" "$REMOTE_PATH" "$TARGET/"
(cd "$TARGET" && sha256sum -c SHA256SUMS.txt)
