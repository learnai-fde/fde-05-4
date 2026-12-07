"""Send a real OTLP/gRPC span through the pinned Collector integration."""
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

resource = Resource.create(
    {
        "service.name": "northwind-collector-check",
        "deployment.environment.name": "ci",
    }
)
provider = TracerProvider(resource=resource)
exporter = OTLPSpanExporter(endpoint="http://127.0.0.1:4317", insecure=True)
provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=100))
trace.set_tracer_provider(provider)
tracer = trace.get_tracer("learnai.fde.05.4.integration", "1.0.0")
with tracer.start_as_current_span("northwind.collector.integration") as span:
    span.set_attribute("gen_ai.operation.name", "chat")
    span.set_attribute("gen_ai.request.model", "fixture-provider/model-a")
    span.set_attribute("app.retry_count", 1)
    span.set_attribute("app.fallback_used", False)

if not provider.force_flush(timeout_millis=10_000):
    raise SystemExit("OpenTelemetry SDK failed to flush spans to the Collector")
provider.shutdown()
print("OTLP span export completed")
