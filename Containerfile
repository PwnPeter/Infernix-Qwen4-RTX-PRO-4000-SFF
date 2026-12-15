FROM docker.io/nvidia/cuda:13.3.1-devel-ubuntu24.04@sha256:03c372fd9c65fe7739279f8c65473b315dc61efaaffab03e1e65bc7be7aee61e AS build
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake libavcodec-dev libavformat-dev libavutil-dev libcurl4-openssl-dev \
    libhwloc-dev libjpeg-dev libswscale-dev liburing-dev libzstd-dev ninja-build \
    pkg-config zlib1g-dev && rm -rf /var/lib/apt/lists/*
RUN ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/libcuda.so.1
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs
ARG ENGINE_COMMIT
ARG BUILD_JOBS=3
ENV INFERNIX_BUILD_ID=${ENGINE_COMMIT}-sm120-ssd-pfx
COPY source/ /src/
RUN --network=none cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=120a-real -DINFERNIX_CUDA_LINEINFO=OFF \
    -DINFERNIX_SPLIT_CUDA_MODULES=ON -DINFERNIX_BUILD_APPS=ON \
    -DBUILD_TESTING=OFF -DINFERNIX_BUILD_BENCHMARKS=OFF -DINFERNIX_LINK_JOBS=2 \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64 \
    && cmake --build /build --parallel "$BUILD_JOBS" --target infernix-serve \
    && cuobjdump --list-elf /build/apps/infernix-serve | grep -q 'sm_120a'

FROM docker.io/nvidia/cuda:13.3.1-runtime-ubuntu24.04@sha256:6155abf10c038d0daf166932f2b83865341ee1e9c92b452a6fae01c6ce31a5ac
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl libavcodec60 libavformat60 libavutil58 libcurl4t64 \
    libhwloc15 libjpeg-turbo8 libswscale7 liburing2 libzstd1 zlib1g \
    && rm -rf /var/lib/apt/lists/*
ARG ENGINE_COMMIT
LABEL org.opencontainers.image.revision=${ENGINE_COMMIT}
COPY --from=build /build/apps/infernix-serve /usr/local/bin/infernix-serve
ENTRYPOINT ["/usr/local/bin/infernix-serve"]
