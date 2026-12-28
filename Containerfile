FROM docker.io/nvidia/cuda:13.3.1-devel-ubuntu24.04@sha256:03c372fd9c65fe7739279f8c65473b315dc61efaaffab03e1e65bc7be7aee61e AS build
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake libavcodec-dev libavformat-dev libavutil-dev libcurl4-openssl-dev \
    libhwloc-dev libjpeg-dev libswscale-dev liburing-dev libzstd-dev ninja-build \
    pkg-config zlib1g-dev && rm -rf /var/lib/apt/lists/*
RUN ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/libcuda.so.1
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs
ARG ENGINE_COMMIT=9ab66715883a70bb1ae78b8ed87506c9bfac027b
ARG BUILD_JOBS=4
ENV INFERNIX_BUILD_ID=${ENGINE_COMMIT}-sm120-wave10
COPY CMakeLists.txt /src/
COPY apps /src/apps
COPY cmake /src/cmake
COPY include /src/include
COPY src /src/src
COPY third_party /src/third_party
COPY tests/offline /src/tests/offline
RUN --network=none bash /src/tests/offline/configure.sh -DINFERNIX_RTX_OFFLINE_TESTS=OFF \
    && cmake --build /build --parallel "$BUILD_JOBS" --target infernix-serve infernix-perplexity \
    && bash /src/tests/offline/cubins.sh \
    && install -D -t /out /build/apps/infernix-serve /build/apps/infernix-perplexity

FROM docker.io/nvidia/cuda:13.3.1-runtime-ubuntu24.04@sha256:6155abf10c038d0daf166932f2b83865341ee1e9c92b452a6fae01c6ce31a5ac
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl libavcodec60 libavformat60 libavutil58 libcurl4t64 \
    libhwloc15 libjpeg-turbo8 libswscale7 liburing2 libzstd1 zlib1g \
    && rm -rf /var/lib/apt/lists/*
ARG ENGINE_COMMIT=9ab66715883a70bb1ae78b8ed87506c9bfac027b
LABEL org.opencontainers.image.revision=${ENGINE_COMMIT} \
      org.opencontainers.image.title="infernix-qwen4-sm120-wave10" \
      org.opencontainers.image.description="Wave 10 SM120a-optimized Infernix engine for Qwen4 35B A3B on RTX PRO 4000 Blackwell SFF"
ENV INFERNIX_EXPERTS_ON_GPU=1 \
    INFERNIX_SSD_ONLY_WEIGHTS=1 \
    INFERNIX_DRAFT_EXPERT_PRUNE=0 \
    INFERNIX_VISION_HEADROOM_MIB=64 \
    INFERNIX_TMP_NO_UNIVER_TREES=1
COPY --from=build /out/ /usr/local/bin/
ENTRYPOINT ["/usr/local/bin/infernix-serve"]
