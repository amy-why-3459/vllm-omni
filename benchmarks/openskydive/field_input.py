# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One field edit in a private Xvfb session. No reads of the host clipboard."""

from select import select
from time import monotonic

from Xlib import XK, X, Xatom, protocol
from Xlib.ext import xtest


def paste(d, root, text, check_focus, confirmed):
    clipboard = d.intern_atom("CLIPBOARD")
    targets = d.intern_atom("TARGETS")
    utf8 = d.intern_atom("UTF8_STRING")
    if d.get_selection_owner(clipboard):
        raise RuntimeError("The private clipboard is in use")
    owner = root.create_window(0, 0, 1, 1, 0, X.CopyFromParent)
    try:
        owner.set_selection_owner(clipboard, X.CurrentTime)
        if d.get_selection_owner(clipboard) != owner:
            raise RuntimeError("Could not acquire the private clipboard")
        ctrl = d.keysym_to_keycode(XK.XK_Control_L)
        key = d.keysym_to_keycode(ord("v"))
        check_focus()
        for event, code in ((X.KeyPress, ctrl), (X.KeyPress, key), (X.KeyRelease, key), (X.KeyRelease, ctrl)):
            xtest.fake_input(d, event, code)
        d.flush()
        deadline = monotonic() + 0.65
        while (remaining := deadline - monotonic()) > 0:
            if confirmed():
                return
            if not d.pending_events() and not select([d.fileno()], [], [], min(remaining, 0.012))[0]:
                continue
            e = d.next_event()
            if e.type != X.SelectionRequest or e.selection != clipboard or e.owner != owner:
                continue
            prop = e.property or e.target
            if e.target == targets:
                e.requestor.change_property(prop, Xatom.ATOM, 32, [targets, utf8])
            elif e.target == utf8:
                check_focus()
                e.requestor.change_property(prop, utf8, 8, text.encode("utf-8"))
            else:
                prop = X.NONE
            e.requestor.send_event(
                protocol.event.SelectionNotify(
                    time=e.time, requestor=e.requestor, selection=e.selection, target=e.target, property=prop
                )
            )
            d.flush()

        raise RuntimeError("No verified paste request received")
    finally:
        owner.destroy()
        d.sync()
