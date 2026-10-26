"""MLflow integration: evaluation runs and per-search traces.

Two things get tracked, and they answer different questions:

* **Evaluation runs** — one MLflow run per evaluation, carrying the
  strategy and fusion settings as *params* and the retrieval metrics as
  *metrics*. A weight sweep therefore becomes a set of directly comparable
  runs, and the MLflow UI is where you see which fusion configuration won
  and by how much. The numbers logged here are the same numbers the CLI
  prints; nothing is re-derived.

* **Search traces** — one trace per search request, so the Traces tab shows
  what was asked, which strategy served it, and how long it took.

Design rules that matter more than they look:

* **Tracking must never break search.** MLflow is observability, not a
  dependency. Every entry point here swallows MLflow errors and degrades to
  a no-op. A search that succeeds but is not traced is fine; a search that
  fails because the tracking server is down is not.
* **MLflow's HTTP calls must be short.** Left at its defaults, MLflow
  retries a request against an unreachable tracking server for long enough
  to hang the request that triggered it — measured here as a search that
  never returned. ``configure()`` therefore pins the request timeout and
  the retry count *before* any MLflow client is created, and probes the
  server once so an unreachable server disables tracing instead of slowing
  every query down.
* **No global mutable state in the request path.** Evaluation runs are
  written with ``MlflowClient`` rather than the fluent ``start_run`` API,
  because the fluent API keeps a process-global "active run" that does not
  survive concurrent requests in a threaded server.
"""

from __future__ import annotations

import functools
import logging
import os
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any

log = logging.getLogger(__name__)

try:  # pragma: no cover - exercised by the absence of the dependency
    import mlflow
    from mlflow.entities import RunStatus

    _MLFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover
    mlflow = None  # type: ignore[assignment]
    RunStatus = None  # type: ignore[assignment]
    _MLFLOW_AVAILABLE = False


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

# MLflow reads these from the environment on every request, so they must be
# set before a client is constructed. The defaults are far too patient: the
# server being down must not become the search's latency.
_HTTP_TIMEOUT = "5"
_HTTP_MAX_RETRIES = "1"
_HTTP_BACKOFF = "0"

# How long a failed reachability probe is trusted before the next attempt.
# Long enough that a down server does not add its timeout to every search,
# short enough that a server started after us is picked up without a restart.
_RETRY_AFTER = 30.0

_state_lock = threading.Lock()
_state: dict[str, Any] = {
    "configured": False,
    "enabled": False,
    "trace_enabled": True,
    "reachable": False,
    "tracking_uri": None,
    "experiment": None,
    "experiment_id": None,
    "warned": False,
    "retry_at": 0.0,
}


def _apply_http_guards() -> None:
    """Pin MLflow's HTTP behaviour so an unreachable server cannot hang us."""
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", _HTTP_TIMEOUT)
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", _HTTP_MAX_RETRIES)
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR", _HTTP_BACKOFF)


def configure(
    tracking_uri: str | None = None,
    experiment: str = "multimodal-search",
    enabled: bool = True,
    timeout: float = 3.0,
) -> bool:
    """Point MLflow at a tracking server and resolve the experiment.

    Returns True when tracking is live, False when it is switched off or the
    server could not be reached. Never raises.
    """
    with _state_lock:
        if _state["configured"]:
            return bool(_state["enabled"])
        # A failed probe used to be cached forever, so MLflow being down at
        # boot disabled tracing until the process restarted. Retry -- but not
        # on every call, or a down server becomes the search's latency.
        if time.monotonic() < _state["retry_at"]:
            return False

        _state["configured"] = True
        _state["experiment"] = experiment

        if not _MLFLOW_AVAILABLE:
            log.info("mlflow is not installed - tracking disabled")
            return False
        if not enabled or not tracking_uri:
            log.info("mlflow tracking disabled by configuration")
            return False

        _apply_http_guards()
        try:
            mlflow.set_tracking_uri(tracking_uri)
            client = mlflow.MlflowClient(tracking_uri=tracking_uri)
            _probe(client, timeout)
            exp = client.get_experiment_by_name(experiment)
            if exp is None:
                # create_experiment returns the experiment ID as a string, not
                # an Experiment object.
                exp_id = client.create_experiment(experiment)
                exp = client.get_experiment(exp_id)
            _state["experiment_id"] = exp.experiment_id
            _state["tracking_uri"] = tracking_uri
            _state["reachable"] = True
            # ``mlflow.trace`` attaches each trace to the *active* experiment,
            # which MLflow resolves separately from a client-side experiment
            # lookup. Without this call every search trace lands in "Default"
            # (experiment 0) and the configured experiment's Traces tab stays
            # empty.
            mlflow.set_experiment(experiment_id=exp.experiment_id)
            _state["enabled"] = True
            log.info("mlflow tracking enabled -> %s (experiment %r)", tracking_uri, experiment)
        except Exception as exc:  # noqa: BLE001 - tracking must not raise
            _state["enabled"] = False
            _state["reachable"] = False
            # Un-arm ``configured`` so a later call re-probes once the retry
            # window has passed, instead of staying dark until restart.
            _state["configured"] = False
            _state["retry_at"] = time.monotonic() + _RETRY_AFTER
            log.warning("mlflow tracking unavailable (%s) - continuing without it", exc)
        return bool(_state["enabled"])


def _probe(client, timeout: float) -> None:
    """Check the server answers before enabling tracking.

    Uses the REST health endpoint rather than MLflow client internals,
    so it works across mlflow 3.x versions.
    """
    import urllib.request
    base = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    with urllib.request.urlopen(f"{base}/health", timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"tracking server returned HTTP {resp.status}")


def enabled() -> bool:
    """True when tracking is live and runs may be logged."""
    return bool(_state["enabled"] and _state["reachable"])


def tracing_enabled() -> bool:
    """True when individual searches should be traced.

    Separate from :func:`enabled` because bulk evaluation logs one run per
    strategy, and tracing every one of its 1500 queries would bury the
    Traces tab in noise.
    """
    return enabled() and bool(_state["trace_enabled"])


@contextmanager
def tracing_disabled():
    """Suppress per-search traces for the duration of the block.

    Used by bulk evaluation: the *run* is what matters there, not 1500
    individual query traces.
    """
    previous = _state["trace_enabled"]
    _state["trace_enabled"] = False
    try:
        yield
    finally:
        _state["trace_enabled"] = previous


def experiment_id() -> str | None:
    return _state["experiment_id"]


def status() -> dict[str, Any]:
    """A snapshot of the tracking configuration, for the API and CLI."""
    return {
        "mlflow_installed": _MLFLOW_AVAILABLE,
        "enabled": enabled(),
        "tracking_uri": _state["tracking_uri"],
        "experiment": _state["experiment"],
        "experiment_id": _state["experiment_id"],
        "reachable": _state["reachable"],
    }


# --------------------------------------------------------------------------
# Evaluation runs
# --------------------------------------------------------------------------


def _scalar(value: Any) -> Any:
    """Coerce a value into something MLflow accepts as a param or metric."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float, str)):
        return value
    return str(value)


def start_eval_run(
    run_name: str,
    params: dict[str, Any],
    tags: dict[str, Any] | None = None,
    dataset: str | None = None,
) -> str | None:
    """Create an evaluation run and return its id, or None when tracking is off.

    The run is created *before* the queries run, not after: per-query traces
    are associated with the run they belong to while they are produced, which
    is what fills the run's Evaluations tab. Metrics are added later by
    :func:`finish_eval_run`.

    Uses ``MlflowClient`` rather than the fluent API so nothing touches a
    process-global active run - safe to call from concurrent workers.
    """
    if not enabled():
        return None

    try:
        client = mlflow.MlflowClient(tracking_uri=_state["tracking_uri"])
        run = client.create_run(
            _state["experiment_id"],
            run_name=run_name,
            tags={k: _scalar(v) for k, v in (tags or {}).items()},
        )
        run_id = run.info.run_id
        for key, value in params.items():
            client.log_param(run_id, key, _scalar(value))
        if dataset:
            _link_dataset(client, run_id, dataset)
        return run_id
    except Exception as exc:  # noqa: BLE001 - tracking must not raise
        log.warning("failed to start mlflow run %r: %s", run_name, exc)
        return None


def finish_eval_run(
    run_id: str | None,
    metrics: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> None:
    """Log the run's metrics (and any late params) and mark it finished."""
    if not enabled() or not run_id:
        return

    try:
        client = mlflow.MlflowClient(tracking_uri=_state["tracking_uri"])
        for key, value in (params or {}).items():
            client.log_param(run_id, key, _scalar(value))
        for key, value in (metrics or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                client.log_metric(run_id, key, float(value))
        client.set_terminated(run_id, RunStatus.to_string(RunStatus.FINISHED))
        log.info("logged mlflow run %s", run_id)
    except Exception as exc:  # noqa: BLE001 - tracking must not raise
        log.warning("failed to finish mlflow run %s: %s", run_id, exc)


def log_eval_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    tags: dict[str, Any] | None = None,
    dataset: str | None = None,
) -> str | None:
    """Log one complete evaluation as an MLflow run. Returns the run id, or None.

    ``dataset`` names a managed evaluation dataset; when given, the run is
    linked to it as an input, which is what populates the Datasets tab.
    """
    run_id = start_eval_run(run_name, params, tags=tags, dataset=dataset)
    if run_id:
        finish_eval_run(run_id, metrics=metrics)
    return run_id


# --------------------------------------------------------------------------
# Golden-set datasets
# --------------------------------------------------------------------------


def ensure_golden_dataset(
    name: str,
    records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Create or update the experiment's managed golden-set dataset.

    Records are the ``{"inputs": ..., "expectations": ...}`` dicts MLflow's
    evaluation datasets expect. Re-running an evaluation is idempotent:
    ``merge_records`` dedupes by record digest, and an existing dataset with
    the same record count is left untouched so a seven-config weight sweep
    does not re-upload the same 4000 queries seven times.

    Returns ``{"name", "dataset_id", "records"}``, or None when tracking is
    off. Never raises: a dataset is observability metadata, not a result.
    """
    if not enabled() or not records:
        return None

    try:
        from mlflow.genai.datasets import create_dataset, search_datasets

        experiment_id = _state["experiment_id"]
        existing = search_datasets(
            experiment_ids=experiment_id, filter_string=f"name = '{name}'"
        )
        if existing:
            dataset = existing[0]
            if len(dataset.to_df()) != len(records):
                dataset.merge_records(records)
        else:
            dataset = create_dataset(name=name, experiment_id=experiment_id)
            dataset.merge_records(records)
        log.info("golden dataset %r ready (%d records)", name, len(records))
        return {
            "name": dataset.name,
            "dataset_id": dataset.dataset_id,
            "records": len(records),
        }
    except Exception as exc:  # noqa: BLE001 - tracking must not raise
        log.warning("could not record golden dataset %r: %s", name, exc)
        return None


def _link_dataset(client, run_id: str, name: str) -> None:
    """Attach the named managed dataset to a run as an input."""
    from mlflow.entities import DatasetInput
    from mlflow.genai.datasets import search_datasets

    found = search_datasets(
        experiment_ids=_state["experiment_id"], filter_string=f"name = '{name}'"
    )
    if not found:
        return
    client.log_inputs(
        run_id,
        datasets=[DatasetInput(dataset=found[0]._to_mlflow_entity())],
    )


def list_golden_datasets() -> list[dict[str, Any]]:
    """List the experiment's managed datasets.

    Returns an empty list when tracking is off or the server cannot be
    reached, so a CLI listing never fails the command that asked for it.
    """
    if not enabled():
        return []

    try:
        from mlflow.genai.datasets import search_datasets

        out: list[dict[str, Any]] = []
        for dataset in search_datasets(experiment_ids=_state["experiment_id"]):
            out.append(
                {
                    "name": dataset.name,
                    "dataset_id": dataset.dataset_id,
                    "digest": dataset.digest,
                    "records": len(dataset.to_df()),
                }
            )
        return sorted(out, key=lambda d: d["name"])
    except Exception as exc:  # noqa: BLE001 - tracking must not raise
        log.warning("could not list golden datasets: %s", exc)
        return []


def dataset_records(name: str) -> list[dict[str, Any]] | None:
    """Read one managed dataset's ``inputs``/``expectations`` records.

    Returns None when the dataset does not exist or tracking is off. An empty
    list means the dataset exists but has no records.
    """
    if not enabled():
        return None

    try:
        from mlflow.genai.datasets import search_datasets

        found = search_datasets(
            experiment_ids=_state["experiment_id"], filter_string=f"name = '{name}'"
        )
        if not found:
            return None
        df = found[0].to_df()
        if df.empty:
            return []
        columns = [c for c in ("inputs", "expectations") if c in df.columns]
        return df[columns].to_dict("records")
    except Exception as exc:  # noqa: BLE001 - tracking must not raise
        log.warning("could not read golden dataset %r: %s", name, exc)
        return None


def log_artifact_text(run_id: str, name: str, text: str) -> None:
    """Attach a text artifact (e.g. the full metric table) to a run."""
    if not enabled() or not run_id:
        return
    try:
        client = mlflow.MlflowClient(tracking_uri=_state["tracking_uri"])
        client.log_text(run_id, text, name)
    except Exception as exc:  # noqa: BLE001
        log.warning("failed to log artifact %r: %s", name, exc)


# --------------------------------------------------------------------------
# Search traces
# --------------------------------------------------------------------------

# The traced callable is built once, lazily, so that importing this module
# does not import MLflow or touch the network.
_traced_call = None
_traced_lock = threading.Lock()


def _get_traced_call():
    global _traced_call
    if _traced_call is None:
        with _traced_lock:
            if _traced_call is None:
                _traced_call = _build_traced()
    return _traced_call


def _build_traced():
    """Wrap a search callable so each invocation becomes an MLflow trace."""

    def _traced(fn, *args, **kwargs):
        global _last_active_trace_id
        resp = fn(*args, **kwargs)
        # Attach attributes to the active span; return the ORIGINAL response
        # so callers get a SearchResponse, not a dict.
        if hasattr(resp, "strategy"):
            set_span_attributes(
                {
                    "search.strategy": resp.strategy,
                    "search.latency_ms": round(float(resp.latency_ms), 3),
                    "search.hits": len(resp.hits),
                    "search.candidates": resp.candidates_considered,
                }
            )
        # Remember the trace this search produced, so a caller that needs the
        # id can read it back instead of racing the next request for it.
        trace_id = current_trace_id()
        if trace_id:
            _last_active_trace_id = trace_id
        return resp

    return mlflow.trace(name="search", span_type="RETRIEVER")(_traced)


def trace_call(fn, *args, **kwargs):
    """Call ``fn`` inside an MLflow trace, if tracing is enabled.

    Falls back to a plain call when tracking is off or when the trace fails
    for any reason. A failed trace must never fail the search.
    """
    if not enabled():
        return fn(*args, **kwargs)

    global _traced_call
    if _traced_call is None:
        with _traced_lock:
            if _traced_call is None:
                try:
                    _traced_call = _build_traced()
                except Exception as exc:  # noqa: BLE001
                    log.warning("could not build mlflow tracer: %s", exc)
                    _state["enabled"] = False
                    return fn(*args, **kwargs)

    try:
        return _get_traced_call()(fn, *args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        log.warning("mlflow trace failed (%s) - returning untraced result", exc)
        return fn(*args, **kwargs)


def _span_best_effort(span, method: str, *args, **kwargs) -> None:
    """Set a span input/output/attribute without ever failing the query."""
    try:
        getattr(span, method)(*args, **kwargs)
    except Exception:  # noqa: BLE001 - span decoration is cosmetic
        pass


def trace_query(run_id: str | None, *, query: str, strategy: str, fn):
    """Run one evaluation query as a span associated with ``run_id``.

    This is the per-query half of an evaluation run: the span's inputs are the
    held-out query, its outputs the retrieved asset ids, and the span's trace
    is stamped with ``mlflow.sourceRun = run_id`` so the run's Evaluations tab
    can find it. ``start_span(run_id=...)`` also routes the trace to the run's
    experiment, so it is visible even when the process has another experiment
    active.

    Returns ``(response, trace_id, span_id)``. The ids are None when tracing
    is off; a tracing failure degrades to an untraced query, but an exception
    raised by ``fn`` always propagates (a failed search is not a failed trace).
    """
    if not enabled() or not run_id:
        return fn(), None, None

    try:
        span_cm = mlflow.start_span(
            name="search", span_type="RETRIEVER", run_id=run_id
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("could not start eval trace (%s) - running untraced", exc)
        return fn(), None, None

    response = None
    trace_id = span_id = None
    try:
        with span_cm as span:
            _span_best_effort(span, "set_inputs", {"query": query, "strategy": strategy})
            response = fn()  # a search error propagates from here
            # The metrics read the top 10; storing the whole requested depth
            # (up to 200 ids) would make each trace 20x larger without changing
            # a single number.
            _span_best_effort(
                span,
                "set_outputs",
                {
                    "asset_ids": [
                        h.asset_id for h in getattr(response, "hits", [])[:10] if h.asset_id
                    ]
                },
            )
            _span_best_effort(span, "set_attribute", "search.strategy", strategy)
            _span_best_effort(span, "set_attribute", "search.latency_ms", round(float(response.latency_ms), 3))
            _span_best_effort(span, "set_attribute", "search.hits", len(response.hits))
            trace_id, span_id = span.trace_id, span.span_id
    except Exception as exc:  # noqa: BLE001
        if response is None:
            raise
        log.warning("eval trace failed (%s) - query was untraced", exc)
    return response, trace_id, span_id


def log_query_scores(
    records: list[tuple[str | None, str | None, dict[str, float]]],
    *,
    run_id: str | None,
) -> None:
    """Attach per-query retrieval metrics to the traces they were computed on.

    ``records`` holds ``(trace_id, span_id, scores)`` from
    :func:`trace_query`. Each score becomes an MLflow assessment, and each
    assessment is stamped with the run id it belongs to
    (``mlflow.assessment.sourceRunId``) — the run's Evaluations tab filters on
    that key, so without it the traces are visible but the scores are not.

    Traces are exported asynchronously, so the queue is flushed once before the
    assessments are written. Logging feedback for a trace the server has not
    seen yet fails with ``RESOURCE_DOES_NOT_EXIST``.
    """
    if not enabled() or not run_id:
        return
    pending = [(t, s, v) for t, s, v in records if t]
    if not pending:
        return

    from mlflow.entities.assessment import AssessmentSource
    from mlflow.tracing.constant import AssessmentMetadataKey

    flush_trace()
    source = AssessmentSource(source_type="CODE", source_id="mmsearch-eval")
    for trace_id, span_id, scores in pending:
        for name, value in scores.items():
            try:
                mlflow.log_feedback(
                    trace_id=trace_id,
                    span_id=span_id,
                    name=name,
                    value=float(value),
                    source=source,
                    metadata={AssessmentMetadataKey.SOURCE_RUN_ID: run_id},
                )
            except Exception as exc:  # noqa: BLE001 - assessments are cosmetic
                log.warning("could not log %s for trace %s: %s", name, trace_id, exc)
                return


def flush_trace():
    """Flush async trace logging so the trace becomes visible to search.

    Call this after you know a trace was created (e.g., after a request) and
    before you try to read it back.
    """
    if mlflow:
        try:
            mlflow.flush_trace_async_logging()
        except Exception:
            # ``flush_trace_async_logging`` is not available in older MLflow
            # versions. Ignore the error and continue; traces will appear
            # later when the logging is done synchronously.
            pass


def get_last_active_trace_id():
    """Retrieve the trace ID from the most recently completed trace, if any.

    This is useful after a call to ``trace_call`` when you need to save the ID
    before the next request masks it away again.
    """
    if _last_active_trace_id:
        return _last_active_trace_id
    # Fallback: search the last trace for the current experiment (no span filter).
    try:
        traces = mlflow.search_traces(
            locations=[experiment_id()],
            max_results=1,
            include_spans=False,
            # Default is "pandas" in MLflow 3.x; a DataFrame would make
            # traces[0] a column name rather than the newest trace.
            return_type="list",
        )
        if traces:
            return traces[0].info.trace_id
    except Exception:
        pass
    return None


def verify_trace_created(run_start_ms: int, run_end_ms: int):
    """Verify that a trace created in the given time range exists.

    Returns the trace ID if verification succeeds, None otherwise. This is the
    verification recipe from the instrumenting-with-mlflow-tracing template.
    """
    # Flush first so the trace is persisted.
    flush_trace()

    # Try to read back using the saved ID first, then fall back to a search.
    trace_id = get_last_active_trace_id()
    if trace_id:
        try:
            trace = mlflow.get_trace(trace_id)
            if trace:
                return trace_id
        except Exception:
            pass

    # Fallback search for traces in the current experiment within the window.
    try:
        traces = mlflow.search_traces(
            locations=[experiment_id()],
            filter_string=(
                f"trace.timestamp_ms >= {run_start_ms} "
                f"AND trace.timestamp_ms <= {run_end_ms}"
            ),
            max_results=1,
            include_spans=True,
            return_type="list",
        )
        if traces and traces[0].data.spans:
            return traces[0].info.trace_id
    except Exception:
        pass

    return None


# --------------------------------------------------------------------------
# Module globals (safe for concurrent request processing)
# --------------------------------------------------------------------------

_last_active_trace_id: str | None = None
_last_trace_flush_ts: float = 0.0



def set_span_attributes(attributes: dict[str, Any]) -> None:
    """Attach attributes to the currently active span, if there is one.

    ``mlflow.get_current_active_span()`` is the API that actually works.
    ``mlflow.tracing.provider.get_current_context()`` returns an
    OpenTelemetry context with no ``span`` attribute (verified on 3.17.2), so
    the previous implementation silently did nothing and live search spans
    carried only MLflow's own keys. A missing attribute is a cosmetic loss; it
    must never break the traced call.
    """
    if not attributes or not _MLFLOW_AVAILABLE:
        return
    try:
        span = mlflow.get_current_active_span()
        if span is None:
            return
        setter = getattr(span, "set_attribute", None)
        if setter is None:
            return
        for key, value in attributes.items():
            setter(key, value)
    except Exception:  # noqa: BLE001 - attributes are best-effort
        return


def _start_child_span(name: str, span_type: str, attributes: dict[str, Any] | None):
    """Open a child span under the active trace, or return ``(None, None)``.

    Refusing to open a span when no trace is active is deliberate: ``start_span``
    would otherwise create a *new root trace* for calls made outside
    ``trace_call`` (a CLI query, a background job), littering the Traces tab.
    """
    if not _MLFLOW_AVAILABLE:
        return None, None
    try:
        if mlflow.get_current_active_span() is None:
            return None, None
        span_cm = mlflow.start_span(name=name, span_type=span_type)
        span = span_cm.__enter__()
        for key, value in (attributes or {}).items():
            if value is not None:
                span.set_attribute(key, value)
    except Exception:  # noqa: BLE001 - a child span is cosmetic
        return None, None
    return span, span_cm


@contextmanager
def child_span(
    name: str, *, span_type: str = "CHAIN", attributes: dict[str, Any] | None = None
):
    """Run a block as a child span of the active trace.

    Yields the span, or ``None`` when tracing is off. Exceptions from the
    block propagate unchanged: a failed stage must still fail the search.
    """
    span, span_cm = _start_child_span(name, span_type, attributes)
    try:
        yield span
    finally:
        if span_cm is not None:
            try:
                # Captures the in-flight exception (if any) so MLflow marks
                # the span failed rather than silently completing it.
                span_cm.__exit__(*sys.exc_info())
            except Exception:  # noqa: BLE001
                pass


def current_trace_id() -> str | None:
    """The id of the trace in flight, for correlating logs with the UI.

    Read off the active span rather than the OpenTelemetry context, which does
    not expose the trace (same 3.17.2 API change as ``set_span_attributes``).
    """
    if not _MLFLOW_AVAILABLE:
        return None
    try:
        span = mlflow.get_current_active_span()
        return getattr(span, "trace_id", None) if span is not None else None
    except Exception:  # noqa: BLE001
        return None


def instrument(func):
    """Decorator form of :func:`trace_call` for functions that return a
    :class:`~mmsearch.strategies.SearchResponse`."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return trace_call(func, *args, **kwargs)

    return wrapper
