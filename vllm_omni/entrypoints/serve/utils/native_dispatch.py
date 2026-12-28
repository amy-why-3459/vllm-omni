# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Dispatch the deployment's HTTP and WebSocket routes through the Rust route table."""

from fastapi.routing import APIRoute, APIWebSocketRoute
from starlette.convertors import FloatConvertor, IntegerConvertor, PathConvertor, StringConvertor, UUIDConvertor
from starlette.datastructures import URL
from starlette.responses import RedirectResponse
from starlette.routing import Match, Route, WebSocketRoute, get_route_path

from vllm_omni.native_control import control


def _pattern(route):
    # Mounts, host routers, and plugins can implement arbitrary matching.
    if type(route) not in (Route, APIRoute, WebSocketRoute, APIWebSocketRoute):
        return (None, None, [])
    websocket = isinstance(route, WebSocketRoute)
    if any(
        type(c) not in (StringConvertor, IntegerConvertor, FloatConvertor, UUIDConvertor, PathConvertor)
        for c in route.param_convertors.values()
    ):
        return (None, websocket, [])
    pattern = route.path_regex.pattern
    if pattern.endswith("$"):
        pattern = pattern[:-1] + r"\n?\z"
    return (pattern, websocket, list(getattr(route, "methods", None) or ()))


class _Dispatch:
    def __init__(self, router, route_table):
        self.router = router
        self.original = router.app
        self.routes = tuple(router.routes)
        self.route_table = route_table
        self.table = route_table([_pattern(route) for route in self.routes])

    def _resolve(self, scope):
        candidates = self.table.resolve(scope["type"] == "websocket", scope.get("method", ""), get_route_path(scope))
        partial = None
        for index, full, params in candidates:
            route = self.routes[index]
            if full is None:
                match, child_scope = route.matches(scope)
                if match is Match.NONE:
                    continue
                full = match is Match.FULL
            else:
                path_params = dict(scope.get("path_params", {}))
                for name, value in params:
                    path_params[name] = route.param_convertors[name].convert(value)
                child_scope = {"endpoint": route.endpoint, "path_params": path_params}
            if full:
                return route, child_scope
            if partial is None:
                partial = route, child_scope
        return partial

    async def __call__(self, scope, receive, send):
        protocol = scope["type"]
        if protocol not in ("http", "websocket"):
            await self.original(scope, receive, send)
            return

        # Endpoint policies and plugins may replace routes or reorder two routes
        # with the same path. Only rebuild after registration actually changes.
        current = tuple(self.router.routes)
        if current != self.routes:
            self.table = self.route_table([_pattern(route) for route in current])
            self.routes = current
        scope.setdefault("router", self.router)
        selected = self._resolve(scope)
        if selected is None:
            path = get_route_path(scope)
            if protocol == "http" and self.router.redirect_slashes and path != "/":
                alternate = dict(scope)
                alternate["path"] = scope["path"].rstrip("/") if path.endswith("/") else scope["path"] + "/"
                if self._resolve(alternate) is not None:
                    await RedirectResponse(str(URL(scope=alternate)))(scope, receive, send)
                    return
            await self.router.default(scope, receive, send)
            return
        route, child_scope = selected
        scope["route"] = route
        scope.update(child_scope)
        await route.handle(scope, receive, send)


def install_native_dispatch(router):
    """Replace only the routing callable underneath the configured middleware."""
    if control is None:
        return
    parent, attribute = router, "middleware_stack"
    layer = getattr(parent, attribute)
    while layer != router.app:
        if isinstance(layer, _Dispatch) or not hasattr(layer, "app"):
            return
        parent, attribute = layer, "app"
        layer = layer.app
    setattr(parent, attribute, _Dispatch(router, control.RouteTable))
