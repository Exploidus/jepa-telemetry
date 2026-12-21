# Build:  docker build -f deploy/Dockerfile -t jepa-telemetry .
# Run:    docker run --rm -p 127.0.0.1:8080:8080 -v $PWD/artifacts:/models:ro \
#           -e JEPA_TOKEN="$(cat token)" jepa-telemetry
# Example only: not built in CI. `-march=native` is replaced by a portable target (MARCH) because the
# image usually runs on a different CPU than it was built on. On arm64 use --build-arg MARCH=armv8-a.
FROM debian:bookworm-slim AS build
ARG MARCH=x86-64-v2
RUN apt-get update && apt-get install -y --no-install-recommends clang make && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY c_runtime c_runtime
COPY Makefile .
RUN make CC=clang MARCH=${MARCH} c_runtime/jepa_runtime

FROM debian:bookworm-slim
RUN useradd --system --uid 10001 --no-create-home jepa
COPY --from=build /src/c_runtime/jepa_runtime /usr/local/bin/jepa_runtime
USER 10001
EXPOSE 8080
# No shell tools in the image: probe /ready (readiness) and /health (liveness) from the orchestrator.
ENTRYPOINT ["/usr/local/bin/jepa_runtime"]
CMD ["--model", "/models/telemetry.jepa", "--serve", "0.0.0.0:8080", "--drain-delay-ms", "3000"]
