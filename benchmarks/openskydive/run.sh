#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Run a single task or a driver check in a fresh, private X11 session.
set -euo pipefail
cd "$(dirname "$0")"
: "${CHROME_PATH:?Set CHROME_PATH to the Chrome for Testing executable}"
: "${OPENSKYDIVE_ROOT:?Set OPENSKYDIVE_ROOT to an openSkydive checkout}"
export PYTHONPATH="$PWD/fixtures/qa/live:$OPENSKYDIVE_ROOT/bridge:$OPENSKYDIVE_ROOT/qa/live${PYTHONPATH:+:$PYTHONPATH}"
export ABASE="$PWD" CUDA_VISIBLE_DEVICES=""
mkdir -p desktop
DENV=$(mktemp -d "$ABASE/desktop/run-XXXXXXXX")
XDG_RUNTIME_DIR=$(mktemp -d /tmp/skydive-sockets.XXXXXXXX)
export DENV XDG_RUNTIME_DIR HOME="$DENV" XAUTHORITY="$DENV/xauth" XDG_SESSION_TYPE=x11
export ACCESSIBILITY_ENABLED=1 GTK_USE_PORTAL=0 NO_AT_BRIDGE=0 GTK_MODULES=gail:atk-bridge
unset WAYLAND_DISPLAY DBUS_SESSION_BUS_ADDRESS AT_SPI_BUS_ADDRESS DISPLAY
trap 'rm -r -- "$XDG_RUNTIME_DIR" "$DENV"' EXIT
mkdir -p "$HOME/.config" "$HOME/.local/share"
source_file="${DROOT:-}/usr/share/gdict-1.0/sources/default.desktop"
if [[ -f "$source_file" ]]; then
    for dir in "$HOME/.config/org.gnome.Dictionary/sources" "$HOME/.local/share/gdict-1.0/sources" "$HOME/.config/org.gnome.Dictionary"; do
        mkdir -p "$dir"
        sed 's/^Hostname=.*/Hostname=127.0.0.1/' "$source_file" >"$dir/default.desktop"
    done
fi
touch "$XAUTHORITY"
export DISPLAY=":$((1000 + RANDOM))"
xauth -f "$XAUTHORITY" add "$DISPLAY" . "$(mcookie)"
server=(Xvfb)
if [[ -n "${DROOT:-}" && ! -x /usr/bin/xkbcomp ]]; then
    server=(proot -b "$DROOT/usr/bin/xkbcomp:/usr/bin/xkbcomp" "$DROOT/usr/bin/Xvfb")
fi
"${server[@]}" "$DISPLAY" -screen 0 1280x900x24 +extension Composite -nolisten tcp -auth "$XAUTHORITY" >"$DENV/xvfb.log" 2>&1 &
xpid=$!
stop_display() {
    if [[ ${server[0]} == proot ]]; then
        pkill -TERM -P "$xpid" -x Xvfb 2>/dev/null || true
    else
        kill -TERM "$xpid" 2>/dev/null || true
    fi
    wait "$xpid" 2>/dev/null || true
    rm -r -- "$XDG_RUNTIME_DIR" "$DENV"
}
trap stop_display EXIT
for _ in {1..100}; do
    if xdpyinfo >/dev/null 2>&1; then break; fi
    kill -0 "$xpid" 2>/dev/null || break
    sleep .1
done
xdpyinfo >/dev/null || { cat "$DENV/xvfb.log"; exit 1; }
# Expand variables only in the private D-Bus session.
# shellcheck disable=SC2016
dbus-run-session -- bash -ec '
        openbox --config-file "${DROOT:-}/etc/xdg/openbox/rc.xml" > "$DENV/openbox.log" 2>&1 &
        wm=$!
        trap "kill $wm 2>/dev/null || true" EXIT
        sleep .3
        "$@"
    ' sh "$@"
