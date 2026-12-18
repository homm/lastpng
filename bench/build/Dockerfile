# -------------------------------- base ---------------------------------------------
FROM public.ecr.aws/s3j7r9v6/building-ground:22.04-3 AS base
SHELL ["/bin/bash", "-e", "-o", "pipefail", "-c"]
ENV BUILD=/opt/bench/.build
WORKDIR /tmp/src
COPY build/common.sh build/

# -------------------------------- png ---------------------------------------------
FROM base AS png
COPY build/build-png.sh build/
COPY native/png.cpp native/spng.cpp native/image.hpp native/
RUN --mount=type=cache,id=build-lock,target=/tmp/build-lock,sharing=locked \
    bash build/build-png.sh "$BUILD"

# -------------------------------- optipng ---------------------------------------------
FROM base AS optipng
COPY build/build-optipng.sh build/
COPY native/optipng.c native/
COPY --from=png /opt/bench/.build/png-zlib/ /opt/bench/.build/png-zlib/
COPY --from=png /opt/bench/.build/zlib/ /opt/bench/.build/zlib/
RUN --mount=type=cache,id=build-lock,target=/tmp/build-lock,sharing=locked \
    bash build/build-optipng.sh "$BUILD"

# -------------------------------- ect ---------------------------------------------
FROM base AS ect
COPY build/build-ect.sh build/
COPY build/ect/ build/ect/
COPY native/ect.cpp native/
RUN --mount=type=cache,id=build-lock,target=/tmp/build-lock,sharing=locked \
    bash build/build-ect.sh "$BUILD"

# -------------------------------- zopfli ---------------------------------------------
FROM base AS zopfli
COPY build/build-zopfli.sh build/
COPY native/zopfli.cpp native/image.hpp native/
RUN --mount=type=cache,id=build-lock,target=/tmp/build-lock,sharing=locked \
    bash build/build-zopfli.sh "$BUILD"

# -------------------------------- imagezero ---------------------------------------------
FROM base AS imagezero
COPY build/build-imagezero.sh build/
COPY native/imagezero.cpp native/image.hpp native/
RUN --mount=type=cache,id=build-lock,target=/tmp/build-lock,sharing=locked \
    bash build/build-imagezero.sh "$BUILD"

# -------------------------------- fnbli ---------------------------------------------
FROM base AS fnbli
COPY build/build-fnbli.sh build/
COPY native/fnbli.cpp native/image.hpp native/
RUN --mount=type=cache,id=build-lock,target=/tmp/build-lock,sharing=locked \
    bash build/build-fnbli.sh "$BUILD"

# -------------------------------- jxl ---------------------------------------------
FROM base AS jxl
RUN apt-get update && apt-get install -y --no-install-recommends liblcms2-dev && rm -rf /var/lib/apt/lists/*
COPY build/build-jxl.sh build/
COPY native/jxl.cpp native/image.hpp native/
RUN --mount=type=cache,id=build-lock,target=/tmp/build-lock,sharing=locked \
    bash build/build-jxl.sh "$BUILD"

# -------------------------------- fpnge ---------------------------------------------
FROM base AS fpnge
COPY build/build-fpnge.sh build/
COPY native/fpnge.cpp native/image.hpp native/
RUN bash build/build-fpnge.sh "$BUILD"

# -------------------------------- bench ---------------------------------------------
FROM base AS bench
WORKDIR /opt/bench
COPY build/common.sh build/build-webp.sh build/build-wll.sh build/build-libheif.sh build/build-qoi.sh build/
COPY native/webp.cpp native/wll.cpp native/libheif.cpp native/qoi.cpp native/image.hpp native/
RUN apt-get update && apt-get install -y --no-install-recommends liblcms2-2 && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir uv==0.13.3
COPY pyproject.toml uv.lock ./
ENV UV_LINK_MODE=copy
RUN uv sync --locked --python /usr/bin/python3
RUN --mount=type=cache,id=build-lock,target=/tmp/build-lock,sharing=locked \
    bash build/build-webp.sh "$BUILD" && \
    bash build/build-wll.sh "$BUILD" && \
    bash build/build-libheif.sh "$BUILD" && \
    bash build/build-qoi.sh "$BUILD"
COPY --from=jxl /opt/bench/.build/jxl/ .build/jxl/
COPY --from=jxl /opt/bench/.build/bin/ .build/bin/
COPY --from=png /opt/bench/.build/bin/ .build/bin/
COPY --from=png /opt/bench/.build/ng/lib/ .build/ng/lib/
COPY --from=png /opt/bench/.build/zlib/lib/ .build/zlib/lib/
COPY --from=optipng /opt/bench/.build/bin/ .build/bin/
COPY --from=ect /opt/bench/.build/bin/ .build/bin/
COPY --from=zopfli /opt/bench/.build/bin/ .build/bin/
COPY --from=imagezero /opt/bench/.build/bin/ .build/bin/
COPY --from=fnbli /opt/bench/.build/bin/ .build/bin/
COPY --from=fpnge /opt/bench/.build/bin/ .build/bin/

ENV LASTPNG_BENCH_BIN=/opt/bench/.build/bin \
    UV_PROJECT_ENVIRONMENT=/opt/bench/.venv \
    CARGO_TARGET_DIR=/opt/bench/target \
    PATH="/opt/bench/.venv/bin:${PATH}"
WORKDIR /work/bench
